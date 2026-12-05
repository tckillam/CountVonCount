# Training and evaluation: NTP baseline vs CountVonCount

Two models train and evaluate on the same raw-trace datasets:

- **NTP** — the reactive baseline: the same core network, **no memory** (`NullMemory`, no context encoder).
- **CVC (CountVonCount)** — the same core network plus a **33-slot state-evolution memory** (`ntp/evomem.py`) and a `SlotProjection` context encoder (1,089 values). The memory's delta tokens come from frozen DINOv3 + DeltaTok (768-d per pair); the lag is per dataset (see `docs/datasets.md` for the embedded-token format, "Delta-token lag choice" below for the probed lags).

Dataset formats, generation and validation: `docs/datasets.md`. Model details:
`docs/ntp_and_cvc_architecture.md`. Everything below applies to **both** models unless marked **(NTP only)** or **(CVC only)**.

## Architecture

| Setting | Value |
|---|---|
| Hidden size (`--hidden`) | 128 |
| Program embedding / key size | 128 / 32 |
| Task-spec encoder | temporal conv, kernel 3 |
| State encoder | `ObjectStateEncoder`: per-object FC (not shared) + robot FC, `obj_dim=3`, `robot_dim=4` |
| State frame | `[obj_i - eef for each slot, eef, grip]`; absent/padded slots at 0 offset |
| Input normalisation | fitted on the training frames |
| Memory **(NTP only)** | none: reactive core, no recurrent state |
| Memory **(CVC only)** | 33 slots: cover + rolling window (`s(t)`, `s(t-L)`, `s(t-2L)`, deltas), 5 keyframe pairs, 16-entry program history; each slot projected to 32 values + valid bit |

| Task | Object slots | `move_to` modes (after merging) | Programs |
|---|---|---|---|
| Stacking | 16 (8 cubes + pad) | 3: at, stack, safe | 7 |
| Sorting | 16 (12 objects, 4 trays) | 3: at, safe, over | 7 |
| Cleanup | 16 (4 bowls, 8 forks, bin + pad) | 4: at, stack, safe, over | 9 |
| Button | 3 (button + 2 clutter) | 2: above, press | 5 |
| Bowl | 3 (bowl + 2 distractors) | 3: above, at, up | 7 |
| Pepper | 4 (shaker, plate + 2 distractors) | 6: above, at, over, shake, left_above, left_at | 8 |

## Data preprocessing (in the loader; the `.h5` files are unchanged)

| Step | Tasks | What | Why |
|---|---|---|---|
| Merge moves (`--merge-moves auto`) | stacking, sorting, cleanup — **never counting** | Consecutive `move_to` calls on the same object fold into one call with the last mode: pick = `move_to(obj, at)`, grip, `move_to(obj, safe)`; the rollout expands merged calls back into the expert's phases | The paper's API granularity. Removes near-duplicate states that made the reactive core loop |
| Drop zero-step calls | all | Primitive calls that took 0 sim steps are removed | Same input, two targets (`docs/ntp_and_cvc_architecture.md` §9) |

After both steps the reactive-ambiguity scan reports 0 ambiguous steps on stacking, sorting and
cleanup. **Counting is never merged**: `move_to(button, press)` → `move_to(button, above)` is the
counted press, so its repetition ambiguity is kept — that is what the memory is for.

## Task-spec pairing

The model is conditioned on a demo (the task spec) and acts in a scene.

| `--pair` | Spec shown for an episode | Note |
|---|---|---|
| `self` | the episode's own demo (same scene, same layout) | Easier at test time: the demo shows the exact positions |
| `task` | another demo of the same task instance: same objects, goals and order, **different random layout** | The stricter "unseen layout" test; the closest reading of the paper's eval condition (freshly randomised scene, separately recorded demo) |

**The paper does not define its demo pairing precisely** (it never says whether a training spec is
the episode's own demo or another one, nor, for sorting, whether the demo shows the same objects in
the same order). Neither setting is a guaranteed exact replica; both are reported.

Scoping requires the demo slice for step *k* to be about the same object as the one to act on:
same-task demos with *different objects* gave 62% object accuracy and 0% rollout success on all 3
seeds (sorting; those runs are kept in `results/ntp/history/3_sort_ptask_different_objects/`);
same-instance demos give 98–99.6%. Pairing rule
(`ntp.data.pair_spec_episodes`): same `task_id` and same instance (`Episode.instance()`), random
draw; training also requires the same call structure so scope labels line up; an episode without a
partner uses its own demo.

Spec demos (`datasets/collect_spec_demos.py`): stacking and sorting pair from extra
`*_spec.h5` files; cleanup pairs within its 4 same-instance demos per task; counting pairs within
its train files (2–27 same-instance demos per task) and, at eval, from the val file's other demo
of the task. With `task`, stacking and sorting train on twice as many executions as with `self`.

## Training

| Setting | Value |
|---|---|
| Optimiser | Adam, lr 1e-3, no weight decay |
| Batch size | 64 |
| Epochs | 50 (stacking, sorting, cleanup); 100 (button, bowl, pepper: tiny datasets) |
| Curriculum | on (NPI-style: batches drawn in proportion to each program's error, momentum 0.9) |
| Spec stride (`--spec-stride`) | 10 |
| Seed (`--seed`) | 0 (sorting also 1, 2 for run-to-run spread) |
| Checkpoint | recipe-v2: best-validation epoch (`.pt.best`); older generations saved the final epoch. `extra` stores `spec_stride`, `merge_moves`, `pair`, `seed`, `lag`, `memory`, dropout values and `best_epoch` |
| **(CVC only)** Delta lag (`--lag`) | fixed: counting 25, stacking/sorting/cleanup 15 (no re-probing; see "Delta-token lag choice") |
| **(CVC only)** Delta tokens (`--delta-cache`) | cvc_v1 files are their own token source; pixel-free training (a full image-bearing trace decompresses to ~65 GB — never load eagerly) |

Teacher-forced metrics (`acc/prog`, `acc/arg_obj`, `acc/arg_mode`, `acc/scope`, `acc/eop`) are
val-set values at the selected checkpoint. Older generations used the final epoch and only monitored
`--val-data`; recipe-v2 saves the best-validation epoch as `{ckpt}.pt.best`.

```bash
D=datasets
# NTP, pair=self
for t in stack sort cleanup; do
  python -m ntp.train --data $D/${t}_train.h5 --val-data $D/${t}_test.h5 \
    --epochs 50 --out checkpoints/$t.pt
done
# NTP, pair=task (spec twins double the training data)
python -m ntp.train --pair task --data $D/stack_train.h5 $D/history/907bc86/stack_train_spec.h5 \
  --val-data $D/stack_test.h5 $D/history/907bc86/stack_test_spec.h5 --epochs 50 --out checkpoints/stack_ptask.pt
# CVC, recipe-v2 (cvc_v1 files are their own delta-token source)
python -m ntp.train --data cvc/stack_train.h5 --val-data cvc/stack_test.h5 \
  --epochs 50 --memory evomem --lag 15 --delta-cache cvc/stack_train.h5,cvc/stack_test.h5 \
  --context-dropout 0.15 --history-dropout 0.15 --clip-grad 1.0 --out checkpoints/stack_cvc.pt
for t in button bowl pepper; do
  python -m ntp.train --data cvc/${t}_train.h5 --val-data cvc/${t}_val.h5 \
    --epochs 100 --memory evomem --lag 25 --delta-cache cvc/${t}_train.h5,cvc/${t}_val.h5 \
    --context-dropout 0.15 --history-dropout 0.15 --clip-grad 1.0 --out checkpoints/${t}_cvc.pt
done
```

Published NTP baselines are archived under `checkpoints/history/907bc86/` on HF `CSC2626/ntp`; the `--out` paths above are local training outputs.
The single-component study trains with `--components {states,deltas,history}`, which zeroes inactive memory slots at training and eval; arms without deltas skip the frozen vision encoder during rollout. Protocol: `docs/ablation_plan.md`.

## Delta-token lag choice (CVC only)

The lag L controls the temporal span of every delta-token pair: rolling pairs `D(t-L, t)`,
`D(t-2L, t-L)`, `D(t-3L, t-2L)` and one album pair `D(k-L, k)` per primitive call end. L sets how
much world change each delta token can encode — too small and the pair spans a fraction of a
primitive, too large and it blurs several repetitions together.

**How it was chosen**: for each task, candidate lags were scored with a linear probe — every
training episode is replayed through `StateEvolutionMemory` at the candidate lag (pixel-free, with
tokens from that lag's cache), `memory.read()` is snapshotted at every control step, and a ridge
regression predicts the ground-truth counter from the snapshot. The counter ground truth is the
env's own hysteresis counter replicated offline from the logged object positions (button cap
depression, bowl lift height, shaker-over-plate dips; `tools/count_probe.py`). The lag with the
best held-out probe accuracy wins.

| Task | 15 | 25 | 30 | chosen |
|---|---|---|---|---|
| Button | 90.1% | **93.7%** | 92.9% | 25 (probed) |
| Bowl | **89.0%** | 88.4% | 87.7% | 15 (probed) |
| Pepper | 96.2% | **96.4%** | 95.4% | 25 (probed) |
| Stacking | TBD (default) | TBD | TBD | 15 (fixed, unprobed) |
| Sorting | TBD | TBD | TBD | 15 (fixed, unprobed) |
| Cleanup | TBD | TBD | TBD | 15 (fixed, unprobed) |

Button is the clearest case: one press cycle is ~29 sim steps, so lag 15 spans half a cycle and
probed worst; lag 25 ≈ one cycle and won. Bowl and pepper were probed the same way (`lag 15` spans
half a lift/shake cycle, hence the near-tie between 15 and 25 on pepper); the estimates from
cycle-length reasoning (bowl 15, pepper 25) were confirmed. Stacking, sorting and cleanup keep the
default 15 (primitives are ~10–30 steps there, matching the original EvoMem-VLA choice) —
unprobed. **Policy for new collections (OOD variants,
scale-ups): no re-probing** — the lag tracks the repetition-cycle length, a property of the task's
primitive dynamics, not of the count or variant, so the fixed values (counting 25,
stacking/sorting/cleanup 15) carry over; new data is tokenized directly at those lags.

## Sim rollout evaluation (closed-loop)

`ntp/rollout.py`. For each episode of the eval file: rebuild the scene from its stored task and
seed, give the model its spec, and let the interpreter drive through the primitives.

| Setting | Value |
|---|---|
| EOP threshold | 0.5 |
| Max call depth | 8 |
| Max steps per program call | 50 |
| API-call budget | 2× the demo's API calls (at least demo + 10); merged moves count once |
| Object mask | `move_to` can only target objects present in the scene (`SimRobot.arg_mask`) |
| Zero-step calls | excluded from the memory stream (they desync the delta lag and were dropped from training data); still counted against the budget |
| **(CVC only)** Memory | rebuilt per episode; delta tokens computed **live** (DINOv3 + DeltaTok on the rollout frames — closed-loop pairs are never in the token cache), so the eval env renders the agentview camera |
| Success | `env._check_success()`, the same check every stored demo passed |

Adapter check: `--replay` (the demo's own calls instead of the model) succeeded on every episode
tried, and `tests/test_rollout.py` replays a full stacking episode merged and unmerged with the
exact same number of sim steps.
