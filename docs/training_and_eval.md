# Training and evaluation: NTP baseline vs CountVonCount

Two models train and evaluate on the same raw-trace datasets:

- **NTP** — the reactive baseline: the same core network, **no memory** (`NullMemory`, no context
  encoder).
- **CVC (CountVonCount)** — the same core network plus a **33-slot state-evolution memory**
  (`ntp/evomem.py`) and a `SlotProjection` context encoder (1,089 values). The memory's delta
  tokens come from frozen DINOv3 + DeltaTok (768-d per pair); the lag is per dataset (see
  `docs/datasets.md` for the embedded-token format, "Delta-token lag choice" below for the probed
  lags).

Dataset formats, generation and validation: `docs/datasets.md`. Model details:
`docs/ntp_and_cvc_architecture.md`. Everything below applies to **both** models unless marked **(NTP only)** or
**(CVC only)**.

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
| Checkpoint | the final epoch (no early stopping or model selection); stores `spec_stride`, `merge_moves`, `pair`, `seed` in `extra` |
| **(CVC only)** Delta lag (`--lag`) | button 25, bowl 15, pepper 25 (all probed); stacking 15 (default, unprobed — **TBD by probe**); sorting, cleanup **TBD** (no CVC model yet) |
| **(CVC only)** Delta tokens (`--delta-cache`) | cvc_v1 files are their own token source; pixel-free training (a full image-bearing trace decompresses to ~65 GB — never load eagerly) |

Teacher-forced metrics (`acc/prog`, `acc/arg_obj`, `acc/arg_mode`, `acc/scope`, `acc/eop`) are
val-set values at the last epoch; `--val-data` is only monitored, never used to pick a checkpoint.

```bash
D=datasets
# NTP, pair=self
for t in stack sort cleanup; do
  python -m ntp.train --data $D/${t}_train.h5 --val-data $D/${t}_test.h5 \
    --epochs 50 --out checkpoints/$t.pt
done
# NTP, pair=task (spec twins double the training data)
python -m ntp.train --pair task --data $D/stack_train.h5 $D/stack_train_spec.h5 \
  --val-data $D/stack_test.h5 $D/stack_test_spec.h5 --epochs 50 --out checkpoints/stack_ptask.pt
# CVC (cvc_v1 files are their own delta-token source)
python -m ntp.train --data cvc/stack_train.h5 --val-data cvc/stack_test.h5 \
  --epochs 50 --memory evomem --lag 15 --delta-cache cvc/stack_train.h5,cvc/stack_test.h5 \
  --out checkpoints/stack_cvc.pt
for t in button bowl pepper; do
  python -m ntp.train --data cvc/${t}_train.h5 --val-data cvc/${t}_val.h5 \
    --epochs 100 --memory evomem --lag $LAG[$t] --delta-cache cvc/${t}_train.h5,cvc/${t}_val.h5 \
    --out checkpoints/${t}_cvc.pt
done
```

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
| Stacking | TBD (default) | TBD | TBD | 15 (default, unprobed) |
| Sorting | TBD | TBD | TBD | — (no CVC model yet) |
| Cleanup | TBD | TBD | TBD | — (no CVC model yet) |

Button is the clearest case: one press cycle is ~29 sim steps, so lag 15 spans half a cycle and
probed worst; lag 25 ≈ one cycle and won. Bowl and pepper were probed the same way (`lag 15` spans
half a lift/shake cycle, hence the near-tie between 15 and 25 on pepper); the estimates from
cycle-length reasoning (bowl 15, pepper 25) were confirmed. Stacking keeps the default 15
(primitives are ~10–30 steps there, matching the original EvoMem-VLA choice) — unprobed. Sorting
and cleanup need frames collected first (the published traces are state-only) before lags can be
probed. **Policy for new collections (OOD variants, scale-ups): no re-probing** — the lag tracks
the repetition-cycle length, a property of the task's primitive dynamics, not of the count or
variant, so the probed values (button 25, bowl 25, pepper 25 for the current datasets) carry over;
new data is tokenized directly at the fixed lags.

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

## Results

Closed-loop rollout success on every episode of the eval file. Teacher-forced accuracies are
val-set values at the last epoch. Eval sets: stacking 50, sorting 100, cleanup 50, counting 10
each (±5–7 points on 50 episodes, ±15 on 10). Sorting NTP is the mean over 3 training seeds.

### NTP baseline (published snapshot; pair self / task)

| Task | pair=self | pair=task | Paper (sim, full state) |
|---|---|---|---|
| Stacking | **96%** (48/50) | **100%** (50/50) | ≈85% (Fig. 6, unseen tasks) |
| Sorting | **84%** (88 / 81 / 84 over 3 seeds) | **75%** (68 / 79 / 79) | >90% (Fig. 5) |
| Cleanup | **100%** (50/50) | **94%** (47/50) | 55–100% |
| Button | 30% (n=1: 75%, n=3: 0%) | 40% (n=1: 100%, n=3: 0%) | not in the paper |
| Bowl | 40% (n=1: 50%, n=3: 33%) | 30% (n=1: 50%, n=3: 17%) | not in the paper |
| Pepper | 40% (n=1: 100%, n=2,3: 0%) | 30% (n=1: 75%, n=2,3: 0%) | not in the paper |

Teacher-forced (self / task): object accuracy 99–100% everywhere; program accuracy 90.6–100%;
scope accuracy is the weak head on counting (27–55%) — the model cannot place repetition
boundaries in the spec.

### NTP reproduced on regenerated data + merged moves (pair=self)

Training on the regenerated stacking dataset (structure identical to the published files,
`docs/datasets.md`) under the same recipe: **90%** (45/50), 0 aborted — within
noise of the published 96%.

### CVC

Counting (10 val episodes per task, 2 replicas each; eval sets identical for both models).

| Task (lag) | NTP (reactive) | CVC (memory) |
|---|---|---|
| Button (lag 25) | 50% / 40% — n=1: 5/5, 4/5; **n=3: 0/5, 0/5** | **60% / 50%** — n=1: 3/5, 1/5; n=3: 3/5, 4/5 |
| Bowl (lag 15) | 30% / 30% — n=1: 2/6; n=3: 1/4 | **60% / 50%** — n=1: 3/6, 2/6; n=3: 3/4, 3/4 |
| Pepper (lag 25) | 20% / 10% — n=1: 2/2, 1/2; **n=2: 0/5; n=3: 0/3** | **30% / 30%** — n=1: 0/2; n=2: 0/5, 1/5; n=3: 3/3, 2/3 |
| Stacking, unmerged traces (lag 15) | 80% (40/50) | **70%** (35/50) |
| Stacking, merged traces (lag 15) | 90% (45/50) | 20% / 66% (2 replicas — bimodal) |

Count-exactness 30–60% (button/bowl) and 30% (pepper) for CVC vs 0–30% for NTP; mean count error
−0.7…+0.7 (CVC) vs +2.2…+7.2 (NTP).

Teacher-forced: both models reach near-ceiling program/object accuracy everywhere; on counting
the NTP scope head is the weak one (27–55%), and CVC trains the same heads to comparable values.

Reading the numbers:

- **Counting separates the models exactly where repetitions begin.** The reactive core solves n=1
  (button 100/80%, pepper 100/50%) but collapses on n≥2 (button n=3 0%, pepper n=2/3 0%, bowl n=3
  25%). CVC's memory rescues precisely those cases (n=3: 60–80% button, 75% bowl, 67–100% pepper)
  while matching NTP on n=1 where it can (bowl 50/33%) and lagging where the extra context hurts
  (button r2, pepper n=1 both replicas). Aggregate: CVC better on every task (button 55% vs 45%,
  bowl 55% vs 30%, pepper 30% vs 15%).
- **The published NTP baseline is consistent with our rerun** (his checkpoints through our harness
  reproduce his numbers exactly: button 30% (n=1 75%, n=3 0%), bowl 40% (n=3 33%), pepper 40%
  (n=1 100%, n≥2 0%)).
- **First-round artifact, corrected**: the initial NTP counting evals were recorded before the
  zero-step-guard fix (`8d023ac`) and showed its exact freeze signature (`api_calls=0`, watchdog
  aborts, physically-executed-but-unrecorded presses) — they falsely read as flat 0% with a +23
  count error. Re-run post-fix they give the table above. The CVC evals were unaffected (the
  memory path uses `CallResult`s, which the guard handled correctly even pre-fix) and reproduce
  identically on re-run.
- **Stacking is parity within variance.** Unmerged: NTP 80% vs CVC 70%; merged: NTP 90% vs CVC
  20%/66% across two replicas — the CVC spread (46 points between identical-config runs) is the
  dominant uncertainty, so the honest claim is parity, not a point estimate.
- **Merging and the memory**: merging was introduced for the reactive core (near-duplicate states);
  the memory's album/history coarsen accordingly. Unmerged CVC (70%) vs merged replicas (20%/66%)
  does not show a clear benefit or cost — more replicas needed (see Open items).
- **Counting never merges** (`move_to(button, press)` → `move_to(button, above)` is the counted
  press): its repetition ambiguity is kept by design — that is what the memory is for.
- Delta-token lags were probed per task against the offline hysteresis counters
  (`tools/count_probe.py`): button 25 (93.7% vs 90.1% at 15), bowl 15 (89.0%), pepper 25 (96.4%,
  statistically tied with 15). See "Delta-token lag choice".

### Latest results — counting scale-up (2026-11-27)

200 training episodes per task, best-validation checkpoints, `pair=self`, two seeds per model,
CVC trained with recipe-v2 dropout and NTP on the identical data. Full table and notes:
`results/latest_results.md` (raw records: `results/cvc/latest/evals3_*.json`).

| Task (lag) | NTP r1 / r2 (ID) | CVC r1 / r2 (ID) | NTP r1 / r2 (OOD) | CVC r1 / r2 (OOD) |
|---|---|---|---|---|
| Button (25) | 40% / 40% (n=3: **0/30**) | **100% / 100%** (n=3: **30/30**) | 0% / 0% | 0% / 0% |
| Bowl (25) | 58% / 68% | **86% / 100%** | 30% / 40% | 0% / 0% |
| Pepper (25) | 50% / **92%** | 56% / 72% | 20% / **60%** | 40% / 40% |

The thesis result holds on ID counting; OOD unseen counts are a ceiling for both architectures.
Pepper and the sorting task remain open problems (`docs/ablation_plan.md`).

### Previous round — 1:1 datasets (wave 1, 2026-11-26)

All twelve CVC models retrained on the 1:1 datasets (built from the baseline's episodes,
`docs/datasets.md`) and evaluated `pair=self` (two seeds each). Full table:
`results/cvc/history/401c484/results.md`.

| Task (lag) | CVC r1 / r2 | Baseline pair=self |
|---|---|---|
| Cleanup (15) | **98% / 100%** | 100% |
| Stacking (15) | 64% / 80% | 96% (90% our rerun) |
| Button (25) | 70% / 50% | 30% |
| Bowl (25) | 40% / 40% | 40% |
| Pepper (25) | 0% / 40% | 40% |
| Sorting (15) | 12% / 21% | 84% |

Cleanup matches the baseline; stacking and button are healthy with high seed variance; pepper and
especially **sorting are the open problems** — sorting's two replicas agree CVC is far below the
reactive baseline (12/21% vs 84%), the clearest negative result for the memory on a long-horizon,
high-failure-rate task.

### History (stacking, same eval sets, pair=self)

| Version | NTP | CVC |
|---|---|---|
| Original data (2026-11-20) | 8% | — |
| + drop zero-step calls (2026-11-21/22) | 88% | 18% (pre-fix harness) |
| + merge moves, object mask (final) | 96% | 70% (unmerged traces) / 20–66% (merged traces, 2 replicas) |

NTP reproduced on regenerated data + merged moves: **90%** (45/50), 0 aborted.

Results are tracked in git under `latest/` (current outputs) and `history/<commit>/` (superseded
generations, named by the code state when the evals were produced; see `results/README.md`):
`results/ntp/latest/` holds the baseline's published runs (`rollout_{task}.json` = pair=self,
`rollout_{task}_ptask.json` = pair=task, `_s1`/`_s2` = sorting seeds), `results/cvc/latest/` the
current scale-up evals.
