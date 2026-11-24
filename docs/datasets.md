# Datasets, results, and NTP-vs-CVC comparison

All models train and evaluate on the same raw-trace datasets. Raw traces are the single source of
truth: one HDF5 group per episode, one row per recorded timestep (`T+1` rows; the collector appends
a terminal observation with a zero action), with the full program call tree under `events/`.
Training views (index cards / samples) point back into them and never bake feature vectors.

Formats: `raw_trace_v1` (state-only, published on HF `CSC2626/ntp`) and `cvc_v1` (the same trace
plus embedded delta tokens, published on HF `CSC2626/cvc`). Generation is deterministic from
seeds (`docs/dataset_generation.md`) — files are not shared, each side regenerates them.

## Episode schema

```text
ep_XXXXX/                              # one group per episode
  attrs:  format, task_id, split, success, n_steps, seed, task_kind,
          obj_keys (comma-separated), spec (goals json)
  obj_pos    (T+1, N, 3)  float32  # world frame; N padded across the task (stacking: 16 = 8 cubes + 8 pads)
  obj_valid  (T+1, N)     bool/int # 0 for absent / padded slots
  eef_pos    (T+1, 3)     float32
  grip       (T+1,)       float32  # gripper command in effect BEFORE this step's action (-1 open at reset)
  action     (T+1, 7)     float32  # the logged OSC command (last row: zero-action terminal marker, never applied)
  prog_id    (T+1,)                # per-step program-vocabulary id
  events/name,args(json),parent,depth,start,end,ok,prog_id   # full program call tree, ok = per-call success
# no `image` dataset: frames are regenerable from (seed, task_id)
```

## Load-time preprocessing (in `ntp/data.py`; the `.h5` files are unchanged)

| Step | Tasks | What | Why |
|---|---|---|---|
| Drop zero-step calls (`drop_noop_calls`) | all | Primitive calls that took 0 sim steps are removed, parents re-indexed | Same input, two targets (`docs/ntp.md` §9). Cost 80 points of closed-loop stacking success before the fix. Raw files keep them for provenance |
| Merge moves (`merge_moves`, default on for the NTP task kinds — **never counting**) | stacking, sorting, cleanup | Consecutive same-object `move_to` calls fold into one call with the last mode: pick = `move_to(obj, at)`, grip, `move_to(obj, safe)` | The paper's API granularity. Removes near-duplicate states that made the reactive core loop; the rollout expands merged calls back into the expert's phases. Counting keeps its repetition ambiguity — that is what memory is for |

After both steps the reactive-ambiguity scan reports 0 ambiguous steps on stacking, sorting and
cleanup. Absent/padded slots sit at the eef in the core frames (relative offset 0) and are zeroed
in the memory states. A directory or glob path loads files in sorted order (canonical episode
order).

## `cvc_v1` additions — delta tokens embedded (CVC only)

```text
ep_XXXXX/
  attrs:  format="cvc_v1", delta_lag=L, dino_revision, deltatok_revision, token_created
  delta_pairs   (P, 2)  int32    # raw-timeline indices (u, v), u <= v; u clamped to >= 0
  delta_tokens  (P, 768) float32 # DeltaTok gDelta token for the frame pair at steps (u, v)
```

- **`delta_lag` L** — control steps between the two frames of every delta pair (one lag per file).
- **Pair set** — exactly the pairs `StateEvolutionMemory` queries when the episode is replayed at
  lag `L`: for every decision point `t`: `(t-L, t)`, `(t-2L, t-L)`, `(t-3L, t-2L)`; for every
  primitive call end `k`: `(k-L, k)`; `u` clamped to `>= 0`. Operationally: drive the memory with a
  recording `token_fn` — that set is normative. **Supersets are legal** (the set survives the
  load-time noop drop and move merging, which remove queries but never add them); missing pairs
  leave those delta rows invalid.
- Tokens attach to the stored timeline; frames are regenerable from `(seed, task_id)` if a
  different lag is wanted.
- **Encoder provenance is mandatory** (`dino_revision`, `deltatok_revision`, creation date).
- File naming `{task}_{split}.h5` is shared with the NTP format, so both loaders share one code
  path; `--delta-cache file.h5` trains CVC directly from the file (it is its own token source).

Conversion: `tools/make_cvc_dataset.py` (raw traces + a `delta_tokens_v1` cache from
`tools/compute_delta_tokens.py` -> `cvc_v1`; `--merge-moves` embeds a merged call tree with
per-step `prog_id` remapped). The lag is probed per task against the offline hysteresis counters
(`tools/count_probe.py`).

## Published files

| repo | files |
|---|---|
| HF `CSC2626/ntp` | `stack/sort/cleanup_{train,test}.h5`, `button/bowl/pepper_{train,val}.h5`, plus `*_spec.h5` pair=task demo files (~259 MB + specs) |
| HF `CSC2626/cvc` | `stack_{train,test}.h5` (lag 15), `button/bowl/pepper_{train,val}.h5` (lags 25/15/25, probed), ~360 MB total |

## Regeneration vs published files — cross-validation

Each side regenerates datasets from seeds; the regeneration was validated against the published
HF snapshot (`tools/compare_datasets.py`, `tools/compare_counting.py`).

**Stacking — structurally identical, machine-float close.** Every episode matches the published
file on seed, task_id, n_steps and the full event tree; `obj_pos` differs only by machine float
noise (byte-exact 131/1000, worst 8 µm; test worst 0.8 mm — contact amplification).

**Counting — same distribution.** Button train: all 50 episodes within 0.1 mm (effectively
identical). Bowl/pepper: same seeds/tasks but contact-chaos float divergence (worst 19 mm) and a
different retry (burn) pattern after ~ep 15 (pepper). Val files: same variant mix, different
episode order. Differences are collection-machine float noise and retry order — not structural.

Verdict: regenerated datasets are the same task distribution, not bit-identical supervision.
Each side's files are self-consistent with its own training and evaluation results.

## Counting results — NTP vs CVC (closed-loop, 10 val episodes per task, 2 replicas)

The counting tasks are the memory testbed: each repetition leaves the world in (nearly) the same
state, so a stateless core cannot distinguish "press again" from "stop" (`docs/ntp.md` §9).
Counting is never merged — the repetition ambiguity is kept by design.

Setup: recollected with frames (512², published seed recipe); lag probed per task (button 25,
bowl 15, pepper 25 — the default 15 spans half a repetition cycle and probed worst); training 100
epochs, `pair=self`, stride 10; evaluation `ntp/rollout.py` with CVC driving the 33-slot memory on
live DINOv3+DeltaTok deltas.

| Task / model | success | by n | count-exact | mean count error |
|---|---|---|---|---|
| button NTP r1/r2 | **0% / 0%** | n1: 0%, n3: 0% | 0% | **+23.0** (runaway press loop) |
| button CVC r1 | **60%** | n1: 60%, n3: 60% | 60% | −0.7 |
| button CVC r2 | **50%** | n1: 20%, n3: 80% | 60% | +0.1 |
| bowl NTP r1/r2 | **0% / 0%** | n1: 0%, n3: 0% | 0% | −1.8 |
| bowl CVC r1 | **60%** | n1: 50%, n3: 75% | 60% | +0.4 |
| bowl CVC r2 | **50%** | n1: 33%, n3: 75% | 50% | +0.6 |
| pepper NTP r1/r2 | **0% / 0%** | n1: 0%, n2: 0%, n3: 0% | 0% | −2.1 |
| pepper CVC r1 | **30%** | n1: 0%, n2: 0%, n3: 100% | 30% | +0.7 |
| pepper CVC r2 | **30%** | n1: 0%, n2: 20%, n3: 67% | 30% | +0.5 |

Findings:

1. **NTP is at flat zero everywhere** — all tasks, all n, both replicas — looping the repetition
   program until the step budget aborts (button's +23 count error = runaway pressing). Matches the
   reactive-ambiguity analysis in `docs/ntp.md` §9.
2. **CVC is better on every task and aggregate**: 50–60% (button/bowl), 30% (pepper), count-exact
   30–60% vs 0% — far outside eval noise (±15 on 10-episode sets). The NTP 0% is nevertheless
   robust: 6 independent runs, plus diagnostic traces showing the press loop directly.
3. **n=3 is the sharpest signal**: NTP 0% everywhere; CVC 60–100% — program history plus
   cycle-aligned delta tokens break the tie a reactive core provably cannot.
4. CVC's residual failures are mostly undercounting/early stop (count error ≈ −1 to −2), not
   overcounting — the memory stops the loop but does not always keep the count.
5. Pepper is the weakest task (30%): the shortest cycle and the most visual count signal — a
   candidate for a finer lag grid and more training data.
6. Training-run variance is large (identical stacking configs ranged 70%↔0%); the comparison uses
   2 replicas per model and agrees in direction on every task.

Artifacts: raw traces with frames `/mnt/data/ramy/cvc/counting_raw/`, cvc_v1 files
`/mnt/data/ramy/cvc/cvc_dataset_counting/` (both published on HF `CSC2626/cvc`), per-lag token
caches `counting_tokens_{task}_l{15,25,30}.h5`, probe `tools/count_probe.py`, eval JSONs and
checkpoints under `/mnt/data/ramy/cvc/`.

## Stacking results — NTP vs CVC (closed-loop, 50 val episodes, pair=self)

| Model | success |
|---|---|
| NTP, published data (final baseline) | **96%** |
| NTP, regenerated data + merged moves (our rerun) | **90%** (45/50, 0 aborted) |
| CVC, unmerged traces (lag 15) | **70%** (35/50) |
| CVC, merged traces (lag 15, 2 replicas) | **20% / 66%** (bimodal) |

Pair=task reference (NTP published): stacking **100%**, sorting **75%**, cleanup **94%**.

Reading: NTP regenerated reproduces the published operating point (90% vs 96%, within the ±5–7
noise of 50-episode sets). CVC sits at parity within run-to-run variance on stacking — the memory
neither helps nor clearly hurts here. Stacking is the sanity check; the counting separation above
is the thesis result. The full NTP-vs-CVC closed-loop tables for sorting/cleanup and the
pair=task columns are in `docs/training_and_eval.md`.

## Artifacts

- Eval JSONs: `/mnt/data/ramy/cvc/eval_{task}_{model}_r{replica}.json` (also tracked in
  `results/`); checkpoints in `/mnt/data/ramy/cvc/checkpoints/`.
- Probes and comparison tools: `tools/count_probe.py`, `tools/compare_datasets.py`,
  `tools/compare_counting.py`.
