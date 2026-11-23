# Neural Task Programming: technical notes

This document explains the from-scratch NTP implementation in `ntp/`: what the paper does, how every
module maps to code, how training data is derived from expert traces, how inference runs, where we
deviate from the paper, and where EvoMem memory will plug in later.

- Paper: Xu, Nair, Zhu, Gao, Garg, Fei-Fei, Savarese. *Neural Task Programming: Learning to
  Generalize Across Hierarchical Tasks*, ICRA 2018. [arXiv:1710.01813](https://arxiv.org/abs/1710.01813)
- Authors' network diagram: [StanfordVL/ntp/implementation.pdf](https://github.com/StanfordVL/ntp/blob/master/implementation.pdf)
  (the original code was never released; only this diagram was).
- Our proposal: `pdfs/CSC2626_Project_Proposal_Extending_NTP_with_EvoMemVLA_for_Counting_Tasks.pdf`

**Scope of this PR.** Only the core NTP algorithm. There is no simulator: the MuJoCo environment comes
later and only has to implement the small `RobotAPI` interface ([Section 6](#6-inference-algorithm-1)).
EvoMem memory is not implemented, but the hook for it is ([Section 8](#8-extension-point-evomem-memory)).

---

## 1. NTP in one page

NTP is a **meta-policy**. Given a *task specification* ψ (here, a demonstration: a time series of
states) it instantiates a hierarchical policy that performs that task in a new scene. The policy is a
**neural program**: a call stack of programs, where

- **non-primitive programs** (`block_stacking`, `pick_and_place`, `pick`, `place`) call other programs, and
- **primitive programs** are robot **API** calls (`move_to(obj, mode)`, `grip()`, `release()`)
  executed by a hand-written controller.

At every step, one shared network looks at *(current program, its slice of the demo, current state)* and outputs:

| Output | Meaning |
| --- | --- |
| next program | which sub-program or API to call next |
| API arguments | if the next program is an API, its arguments (e.g. which object, which mode) |
| sub-task spec | if the next program is not an API, which **contiguous sub-window** of the current demo slice to hand it |
| EOP | end-of-program probability: return to the caller after this call |

The sub-window mechanism (**scoping**) is NTP's key idea. A child only ever sees the part of the
demonstration that is about its own sub-task. `pick` sees only the frames where one block gets picked
up, so it can't learn spurious dependencies on the rest of the task. This is what lets NTP generalize to
longer tasks, new orderings (topology) and new goal configurations (semantics). The paper's "no scope"
ablation is noticeably worse.

The core is **reactive**: no recurrent state. All "where am I in the task" information must come from
the current state plus the scoped demo. The paper shows this recovers from disturbances better than a
GRU core (Table II: 0.663 vs 0.422 success under an adversary). It's also exactly why plain NTP cannot
count (see [Section 9](#9-reactive-ambiguity)), which motivates the project.

### Example execution (paper Fig. 3)

```
block_stacking(ψ = whole demo)
├─ pick_and_place(ψ[0:16])                 scope chosen by block_stacking
│  ├─ pick(ψ[0:9])                         scope chosen by pick_and_place
│  │  ├─ move_to(cube_2, safe)             API, args chosen by pick
│  │  ├─ move_to(cube_2, above)
│  │  ├─ move_to(cube_2, at)
│  │  ├─ grip()
│  │  └─ move_to(cube_2, safe)   EOP=1     returns to pick_and_place
│  └─ place(ψ[9:16])            EOP=1
│     └─ ...
└─ pick_and_place(ψ[16:32])     EOP=1      returns: task done
```

EOP is predicted *together with* the call it accompanies. "Call `place`, and after it returns, I am
done too." This is the NPI convention and matches paper Fig. 3 and Algorithm 1 (the `while r < α` loop
runs the chosen program before testing `r`).

---

## 2. Code map

| File | Contents |
| --- | --- |
| `ntp/programs.py` | `ProgramSet`: program names ↔ ids, which are primitive, API argument specs, args (de)serialisation. `block_stacking_programs()` builds the hierarchy above. |
| `ntp/model.py` | The network: observation encoders, TSI, TSE, Task Spec Selection, Core Network, program key-value memory, scope labelling and decoding. |
| `ntp/data.py` | Loading `datasets/collect.py` HDF5 traces, turning traces into supervised samples, the reactive-ambiguity checker, the torch `Dataset` and `collate`. |
| `ntp/train.py` | Losses, adaptive curriculum, training loop, teacher-forced evaluation, checkpoints, CLI. |
| `ntp/executor.py` | Algorithm 1: the recursive call-stack interpreter, plus the `RobotAPI` protocol the simulator must implement. |
| `ntp/memory.py` | `Memory` protocol (EvoMem hook), `NullMemory` (plain NTP), `ApiCallCounter` (example). |
| `tests/` | Unit tests, an HDF5 round-trip in the teammates' format, and an end-to-end learning test on a kinematic toy block world (`tests/toy_world.py`; test fixture only, **not** a simulator). |

---

## 3. Network architecture

Everything follows the authors' implementation diagram. All hidden sizes are 128 (`NTPConfig.hidden`).

```
                 ┌──────────── shared Observation Encoder ────────────┐
state  s ───────►│ enc(s)                                               │
demo   ψ[a:b] ──►│ enc(ψ_t) for each t                                  │
                 └──────────────────────────────────────────────────────┘
program id i ──► M_prog[i] = p        (learned embedding, random init)

Task Spec Interpreter (TSI), per frame t:
    h_t = ReLU(FC128([enc(ψ_t) ; enc(s)]))
    u_t = ReLU(FC128([h_t ; p]))                              → u ∈ R^{T×128}

Task Spec Encoder (TSE):
    α = softmax_t( v·tanh(W u_t) )      (masked over padding)
    c = Σ_t α_t u_t                                           → task-spec embedding ∈ R^128

Task Spec Selection:
    z = ReLU(Conv1d_k=3(u))  →  ReLU(FC128)  →  FC4           → per-frame {Start, End, Inside, Outside}

Core Network:
    g = ReLU(FC128([enc(s) ; c ; ctx]))     ctx = memory projection (empty in plain NTP)
    g = ReLU(FC128([g ; p]))
    key   = FC_key_dim(g)  → next-program logits = key · M_keyᵀ   (content-based addressing)
    EOP   = FC1(g)
    args  = one FC head per API argument (categorical → logits, continuous → regression)
```

`NTP.forward` (`ntp/model.py`) is a **pure batched function** of
`(program, spec, spec_mask, state[, context])`. The recursion lives entirely in the executor, so training
is ordinary supervised learning on independent steps.

### Observation encoders

All encoders map a flat **frame** vector `(…, frame_dim) → (…, 128)` and expose `out_dim`. The same
instance encodes both the state and every demo frame (diagram footnote 1: shared weights). Inputs are
normalised per dimension with statistics fitted on the training frames (`NTP.set_normalization`, stored
as buffers in the checkpoint).

- **`ObjectStateEncoder`** (paper's full-state model). Frame =
  `[obj_0 − eef, …, obj_{N−1} − eef, eef_xyz, grip]`, i.e. object positions relative to the gripper (as in
  the paper) plus robot state. Each object goes through its own FC(128); the outputs are concatenated
  with the robot features and fused with FC(128). `shared_object_fc=True` shares the per-object weights.
- **`FeatureEncoder`**: MLP over precomputed features. This is the slot for the proposal's frozen
  DINOv3 ViT-B + "Obs. projection (pool 4×4, linear)". Pooling and DINOv3 run upstream when building
  frames; only the projection is trained.

### Program memory

`prog_key ∈ R^{P×key_dim}` and `prog_emb ∈ R^{P×128}`, both randomly initialised and learned (diagram
footnote 3). The core emits a key, and the next program is `argmax_j M_key[j]·key`. Training uses cross-entropy
on those dot products. The root program is masked out at inference: it is only entered from outside.

---

## 4. From expert traces to training samples

### Input format

`ntp/data.py:load_h5_episodes` reads exactly what `datasets/collect.py` (branch `origin/datasets`) writes:

```
ep_00000/
  attrs: success, obj_keys="cube_0,…", task_id, spec, seed, n_steps, …
  obj_pos (T, N, 3)   eef_pos (T, 3)   grip (T,)   [image (T, H, W, 3)]   action, prog_id
  events/ name (E,)  args (E,) json  parent (E,)  depth (E,)  start (E,)  end (E,)
```

`start` is the step index when a call began. `end` is the step index right after it returned, so
`frames[end]` is the state the call left behind. Failed episodes are skipped.

`Episode` and `Event` are the in-memory form. Anything that produces them works (another simulator,
images instead of object states, etc.). `frame_fn` controls how per-step logs become frames.

### Sample construction (`build_samples`)

Every non-primitive call **E** with children **C₁…C_k** produces *k* samples:

| Field | Value |
| --- | --- |
| input program | E |
| input spec | E's window of the demo (the whole demo for the root) |
| input state | `frames[C_j.start]` (the state when E decided to call C_j) |
| target program | C_j |
| target EOP | `j == k` |
| target scope | C_j's demo window, relative to E's window (non-primitive C_j only) |
| target args | `C_j.args` (primitive C_j only; absent args masked) |

So every program call in the trace except the root is a target exactly once.

**Demo vs. executed episode.** `pair="self"` uses an episode as its own demonstration. `pair="task"` uses
a *different* episode of the same task with the same call structure (`Episode.signature()`), so the
scene in the state differs from the scene in the demo, which is exactly the test-time situation. Call
*k* of the spec episode is aligned with call *k* of the executed episode.

**Subsampling.** Raw demos are long (about 1000 sim steps per episode with `collect.py`), so the spec is
subsampled with `spec_stride` (CLI default 10, last frame always kept). Raw windows map to the smallest
covering subsampled window (`to_spec_window`). The executor must receive the demo subsampled with the
same stride (stored in checkpoint `extra["spec_stride"]` by the CLI).

### Scoping labels

For a child window `[a, b]` inside a spec of length `T`: frame `a` → Start, frame `b` → End,
`a<t<b` → Inside, the rest → Outside (a 1-frame window is just Start). Decoding follows the paper:
`start = argmax P(Start)`, then `end = argmax P(End)` over frames `≥ start`.

---

## 5. Training

`ntp/train.py:compute_losses`, summed per sample:

- **program**: cross-entropy over program keys
- **EOP**: binary cross-entropy
- **scope**: per-frame cross-entropy over the four labels, averaged over the valid frames; only for steps whose target is non-primitive
- **args**: cross-entropy (categorical) or MSE (continuous) per argument head, masked by presence; only for API targets

This is the paper's objective, maximum likelihood of the next trace step `Σ log Pr[ξ_{t+1} | ξ_t]`, with rich supervision from full execution traces.

**Adaptive curriculum** (from NPI, used by NTP): each epoch, samples are drawn with probability
proportional to the running loss of their *input program*, normalised by how many samples that program
has. Programs the model is bad at get seen more. Disable it with `--no-curriculum` / `TrainConfig.curriculum=False`.

Defaults: Adam, lr 1e-3, batch 64. The paper doesn't report its optimiser settings; these worked on the toy data.

**Metrics** (teacher-forced, from `evaluate`): `acc/prog`, `acc/eop`, `acc/scope` (start *and* end
decoded exactly), `acc/arg_<name>`, and the individual losses. Task success requires rollouts in the
simulator ([Section 6](#6-inference-algorithm-1)).

```bash
uv sync
uv run python -m ntp.train --data stack_train.h5 --val-data stack_test.h5 \
    --spec-stride 10 --pair task --epochs 50 --out checkpoints/ntp.pt
```

---

## 6. Inference (Algorithm 1)

`NTPExecutor.run(robot, demo_frames)` implements the paper's recursive interpreter:

```
RUN(program i, window w):
    repeat:
        out = NTP(i, demo[w], observe(), memory.read())
        i2  = argmax program logits (root masked)
        if i2 is an API:  args = decode(out.args); robot.call(i2, args); memory.update(...)
        else:             w2 = w.start + decode_scope(out.scope); RUN(i2, w2)
        if sigmoid(out.eop) ≥ 0.5: return
```

There are safety budgets for rollouts that go wrong: `max_depth`, `max_steps_per_call`, and `max_api_calls`.
When one is exceeded the run stops and `ExecutionResult.aborted` says why. `ExecutionResult.trace`
records every decision (program, window, output, EOP, args or child window) for debugging.

### What the MuJoCo environment must provide

```python
class RobotAPI(Protocol):
    def observe(self) -> np.ndarray: ...              # current frame, same layout as training
    def call(self, api: str, args: dict) -> np.ndarray | None: ...
    # optional: def memory_frame(self) -> np.ndarray   # if memory needs different frames (e.g. DINOv3)
    # optional: def arg_mask(self, head, choices) -> bool array | None   # valid choices of a categorical arg
```

`call("move_to", {"obj": "cube_3", "mode": "above"})`, `call("grip", {})` and `call("release", {})` map
directly onto `TracedPrimitives` in `datasets/collect.py`. That class already has `move_to(obj, mode)`,
`close_gripper()` and `release()`. `call` may return the frames observed while the API ran (used by
memory). Otherwise the executor reads a frame after the call.

### Sim rollout evaluation (`ntp/rollout.py`)

`SimRobot` is that adapter for all six tasks. The model only outputs `(api, obj, mode)`; `SimRobot` re-derives
what the expert passes on top (tolerances, step limits, slow counted motions, which object is held) with the
expert's own rules. For each episode of a data file, the scene is rebuilt from its stored task and seed, the
episode's own frames are the task spec, and success is `env._check_success()`.

```bash
uv run python -m ntp.rollout --ckpt checkpoints/stack.pt  --data datasets/stack_test.h5 --out results/rollout_stack.json
uv run python -m ntp.rollout --ckpt checkpoints/button.pt --data datasets/button_val.h5   # also reports count errors
uv run python -m ntp.rollout --ckpt checkpoints/stack.pt  --data datasets/stack_test.h5 --replay   # adapter check
```

With a checkpoint trained on merged moves (`extra["merge_moves"]`, section 9), `SimRobot(merged=True)` runs
each merged call as the expert's moves it replaced: `at` → safe, above, at; `stack` → safe, stack;
`over` → safe, over. `SimRobot.arg_mask` only lets `move_to` target objects that are in the scene (absent and
padded slots are masked out of the `obj` head before argmax).

The task spec is the episode's own demo (`--pair self`) or another demo of the same task instance from
`--spec-data` (`--pair task`); the default is the pairing the checkpoint was trained with.

`--replay` sends the demo's own API calls instead of the model's. It should succeed on every episode; if
not, the adapter has drifted from the expert (`tests/test_rollout.py` checks this).

---

## 7. Deviations from the paper and the diagram

| Item | Paper / diagram | Here | Why |
| --- | --- | --- | --- |
| API argument decoder | Text: the TSI decodes args. Diagram: args come off the core network. | Core network heads | Follows the authors' implementation diagram; the core already sees the spec embedding. |
| Scoping conv input | Text: conv over embedded frames, then concat `[p; y; s]` | Conv over TSI outputs, which already contain `p` and `s` | Follows the diagram; equivalent information. |
| Input normalisation | n/a | Per-dimension mean/std fitted on training frames | Positions are about 0.1 m; without it the arg heads learned much more slowly on the toy data. |
| Arg heads | One API (`move_to`) with an object-index argument | Generic named heads, categorical or continuous, shared across APIs by name | `collect.py` logs `move_to(obj, mode)`, and counting tasks use raw xyz targets. |
| Visual encoder | 7-layer VGG on 64×64 RGB (E2E) | `FeatureEncoder` over precomputed features | The proposal uses frozen DINOv3 ViT-B. |
| Simulator | Bullet, PR2 gripper | MuJoCo 3.2.7 / robosuite 1.5.1, Sawyer | Team decision. |
| API granularity | pick = `move_to(obj)`, `grip`; place = `move_to(dest)`, `release`: the API does the approach | The expert logs safe → above → at; the loader merges each same-object run into one call (`merge_moves`), the rollout expands it back | Matches the paper's decisions per object and removes near-duplicate states (section 9). |
| `move_to` object argument | Index over the scene's objects | Categorical over 16 fixed slots, absent slots masked at inference (`arg_mask`) | Fixed-size heads across tasks; the mask stops calls to objects that aren't there. |
| Task-spec pairing | Not defined precisely. Training: each demo supervised with its own expert trace. Test: one demo of a new task, "without restriction on initial configurations". | Both: `--pair self` (own demo) and `--pair task` (same objects and goals, new layout; spec demos from `datasets/collect_spec_demos.py`) | Neither is a guaranteed replica; `self` matches the training description, `task` is the stricter unseen-layout test. See `docs/training_and_eval.md`, "Task-spec pairing". |
| Data volume | Stacking: 1000 tasks × 100 demos | 1000 × 1 (sorting 500, cleanup 960) | Collection time. |

---

## 8. Extension point: EvoMem memory (implemented on this branch)

The proposal adds EvoMem-VLA's state-evolution memory as an extra input to the core network
(proposal Figs. 1 and 2). Plain NTP uses `NullMemory` and no context encoder, so the
baseline network is exactly the reactive NTP described above; on this branch the
CountVonCount memory is implemented (`ntp/evomem.py`).

There are two parts, deliberately separate:

1. **`StateEvolutionMemory`** (`ntp/evomem.py`, implements the `Memory` protocol of
   `ntp/memory.py`): a *non-learned* 33-slot buffer, `read() -> (33, 769)` float32 with a
   valid bit in the last column. Layout (see the module docstring): the cover state, a
   rolling window `[Δ3, s(t-2L), Δ2, s(t-L), Δ1, s(t)]` (L=15 control steps), a keyframe
   album of 5 `(Δκ, sκ)` pairs (one per primitive API call, oldest dropped), and a program
   history of 16 `(prog, arg, ok)` entries. The frozen DINOv3+DeltaTok encoders live behind
   its `delta_fn` argument; with `delta_fn=None` (until the deltas are cached) delta rows
   stay invalid while states and history work.
2. **`SlotProjection`** (`ntp/evomem.py`): the learned per-slot projection, passed to
   `NTP(...)` as its `context_encoder`. State rows go through `Linear(3N→32)`, delta rows
   through `Linear(768→32)`, history rows through `Embedding(prog,16) + Embedding(arg,14)
   + ok one-hot(2) = 32`; each row's 32 values concatenate with its valid bit into 33, and
   all 33 slots flatten to the 1,089-value context concatenated into the core's first FC.

The **same memory protocol is driven in both training and inference**, so their memory
states agree at every decision point (`tests/test_evomem.py::test_replay_equals_manual_drive`):

- `reset(first_state, first_frame)` once per episode, `step(state, frame)` once per control
  step, `update_call(program, args, ok, is_primitive)` once per program call when it returns.
- Training (`ntp/data.py::_replay_memory`) steps through every logged timestep, drains the
  events in `(end, -index)` order — children before their parent — and snapshots `read()` at
  each sample's timestep (shared per distinct timestep).
- Inference (`ntp/executor.py`) replays each primitive call's per-step `CallResult.states`
  and `.frames` through `step()`, then `update_call`s it with the primitive's `ok` flag;
  returning non-primitives are logged too (a completed subtree counts as ok), as is the root.
- `RobotAPI.call` returns a `CallResult` (frames, states, ok); `robot.state()` supplies the
  raw object positions. Both are required for the memory — the adapter must log per-step
  states/frames exactly like the collectors do.

`--memory evomem` on `python -m ntp.train` wires all of it up, fits `SlotProjection`
normalisation on the demo states, and stores the context encoder in the checkpoint
(`load_checkpoint` rebuilds it from `CONTEXT_ENCODERS`). `tools/smoke_test_deltatok.py`
validates the frozen DINOv3+DeltaTok pipeline itself (frames → φ → gΔ → hΔ → reconstructed
frame; see its `--help`).

---

## 9. Reactive ambiguity

A reactive core is a function of `(program, demo window, state)`. If the expert makes a call that
**doesn't change the state** and then does something different, two consecutive steps have identical
inputs but different targets. No reactive network can fit both, and at test time it loops forever.

**This happens in the current `datasets/collect.py`:** `pick()` starts with `self.release()`
unconditionally, and the gripper is already open, so the state before and after that `release` is the
same. On a toy reproduction NTP plateaued at 93.6% program accuracy, and rollouts got stuck calling
`release` over and over (6% task success). `find_reactive_ambiguities` detects this (1 mm tolerance), and `python -m ntp.train` prints a
warning when it finds any.

There are two fixes:

- **For plain NTP:** only call `release()` in `pick` when the gripper is closed (or drop it). The toy
  fixture does this (`ToyBlocks(always_release=False)`).
- **Zero-step calls (fixed in the loader).** A `move_to` whose target is already within tolerance takes 0
  sim steps. In stacking, the transit height (0.95) is 5 mm from "above" for a cube on the table, so 17% of
  `move_to(cube, above)` calls right after `move_to(cube, safe)` are no-ops, and the model looped on
  `above` in every sim rollout (0/3). `load_h5_episodes` drops such calls by default (`drop_noop_calls`):
  they changed nothing, so the target from that state is the next real call. This took stacking from 753
  ambiguous steps to 0 and sorting from 10 to 0. The detector also compares API arguments now; it
  previously missed this because both targets are `move_to`, only the mode differs.
- **Near-duplicate states (merged in the loader).** Even when not a no-op, "after `move_to(obj, safe)`" and
  "after `move_to(obj, above)`" differ by a few mm for small objects (within tolerance), while the next call
  differs (above vs at). Sorting rollouts looped on `move_to(block, above)`. The paper's API has no such
  split: `move_to(obj)` does the whole approach. `load_h5_episodes` therefore folds consecutive `move_to`
  calls on the same object (same parent) into one call with the last mode (`merge_moves`, on by default for
  stacking / sorting / cleanup, `--merge-moves on|off|auto` in `ntp.train`). The `above` mode disappears from
  these tasks, pick / place / drop have 3 calls each, and the ambiguity scan reports 0 on all three. The
  counting tasks are never merged: `move_to(button, press)`, `move_to(button, above)` *is* the counted press.
- **This is the project's thesis in miniature.** Counting tasks (press the button *n* times) are made of
  exactly these state-preserving repetitions. Reactive NTP *cannot* solve them; memory is what breaks the
  tie. The detector is a cheap way to show which steps of a counting dataset need memory.

---

## 10. Results so far (toy fixture only)

On the kinematic toy world (4 cubes, 80 tasks, 8 demos each, spec stride 2, `pair="task"`, 30 epochs, about 90 s on GPU):

- Teacher-forced: program 100%, EOP 100%, scope 100%, args at least 99%.
- Closed-loop rollouts on new random layouts: 97/100 tasks completed (`tests/test_learning.py` asserts ≥ 80%).

With only 3 demos per task, teacher-forced accuracy was still about 100%, but rollouts dropped to 64–88%.
The failures were overfitting to the training layouts (root EOP not firing, `move_to` mode repeated).
More layouts per task fixed it. This is not a substitute for simulator evaluation; it shows that the
pieces fit together and that the model learns.

---

## 11. Running things

```bash
uv sync                                  # creates .venv from pyproject.toml / uv.lock
uv run pytest -m "not slow"              # unit tests, <1 s
uv run pytest -m slow                    # end-to-end learning test (~1.5 min on GPU)
uv run python -m ntp.train --help
```

Load a checkpoint and run it:

```python
from ntp.train import load_checkpoint
from ntp.executor import NTPExecutor
from ntp.data import subsample_index

model, programs, extra = load_checkpoint("checkpoints/ntp.pt")
demo = demo_frames[subsample_index(len(demo_frames), extra["spec_stride"])]
result = NTPExecutor(model, programs).run(robot_api, demo)
```

---

## 12. Open questions for the team

1. **`collect.py` `pick()` releases unconditionally**; see [Section 9](#9-reactive-ambiguity). Changing it to release only when
   the gripper is closed would make the block-stacking baseline learnable by plain NTP.
2. **Spec stride.** 10 is a guess for about 1000-step episodes. Primitive windows don't need to survive
   subsampling, but `pick`/`place` windows should span several frames.
3. **Program set for counting tasks.** VLA-REPLICA tasks (press button *n* times, lift bowl *n* times,
   pour *n* shakes) need their own hierarchy, e.g. `press_n → press → move_to/…`. `ProgramSet` is
   generic; `block_stacking_programs` is just the first instance.
4. **Spec pairing.** `pair="task"` needs at least two demos per task; otherwise it falls back to self-pairing.
