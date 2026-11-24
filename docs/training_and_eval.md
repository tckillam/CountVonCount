# NTP training and sim evaluation: configs and results

The hyperparameters, commands and results of the final NTP baseline (2026-11-22/23), in two task-spec settings
(`--pair self` and `--pair task`, see "Task-spec pairing"). Datasets and how they were generated:
`docs/dataset_generation.md`. Model details: `docs/ntp.md`.

## Model

Same architecture for every task. Only the program set and the argument heads depend on the data.

| Setting | Value |
|---|---|
| Hidden size (`--hidden`) | 128 |
| Program embedding / key size | 128 / 32 |
| Task-spec encoder | temporal conv, kernel 3 |
| State encoder | `ObjectStateEncoder`: per-object FC (not shared) + robot FC, `obj_dim=3`, `robot_dim=4` (eef xyz + gripper) |
| State frame | `[obj_i - eef for each slot, eef, grip]`; absent / padded slots set to 0 offset |
| Input normalisation | fitted on the training frames |
| Memory | none (`NullMemory`, no context encoder): plain reactive NTP |

| Task | Object slots | `move_to` modes (after merging) | Programs |
|---|---|---|---|
| Stacking | 16 (8 cubes + pad) | 3: at, stack, safe | 7 |
| Sorting | 16 (12 objects, 4 trays) | 3: at, safe, over | 7 |
| Cleanup | 16 (4 bowls, 8 forks, bin + pad) | 4: at, stack, safe, over | 9 |
| Button | 3 (button + 2 clutter) | 2: above, press | 5 |
| Bowl | 3 (bowl + 2 distractors) | 3: above, at, up | 7 |
| Pepper | 4 (shaker, plate + 2 distractors) | 6: above, at, over, shake, left_above, left_at | 8 |

## Data preprocessing (in the loader, the `.h5` files are unchanged)

| Step | Tasks | What | Why |
|---|---|---|---|
| Merge moves (`merge_moves`, `--merge-moves auto`) | stacking, sorting, cleanup | Consecutive `move_to` calls on the same object (same parent) become one call with the last mode: pick = `move_to(obj, at)`, grip, `move_to(obj, safe)`; place = `move_to(dest, stack)`, release, `move_to(dest, safe)`; drop = the same with `over` | The paper's API granularity (`move_to(obj)` does the approach). Removes near-duplicate states (after "safe" vs after "above") that made the reactive core loop. The rollout expands each merged call back into the expert's moves. |
| Drop zero-step calls (`drop_noop_calls`) | all | Primitive calls that took 0 sim steps are removed | Same input, two targets (`docs/ntp.md` section 9) |

After both steps the reactive-ambiguity scan reports 0 ambiguous steps on stacking, sorting and cleanup. The counting
tasks are never merged (`move_to(button, press)`, `move_to(button, above)` is the counted press) and keep their
ambiguities: that is what memory is for.

## Task-spec pairing

The model is conditioned on a demo (the task spec) and acts in a scene. Two settings:

| `--pair` | Spec shown for an episode | Relation to the paper |
|---|---|---|
| `self` | the episode's own demo (same scene, same layout) | Matches the paper's training description: each demo is supervised with its own expert trace ("ground-truth hierarchical decomposition of the specification … by rolling a hard-coded expert policy"). Easier at test time: the demo shows the exact positions. |
| `task` | another demo of the same task instance: same objects, goals and goal order, **different random layout** | The stricter "unseen layout" test, our closest reading of the paper's test condition ("a single demonstration", "without restriction on initial configurations"; the real-robot demos were recorded in simulation). Trained the same way so train and test match. |

**The paper does not define its demo pairing precisely** (it never says whether a training spec is the episode's own
demo or another one, nor, for sorting, whether the demo shows the same objects in the same order). Neither setting
is a guaranteed exact replica; we report both.

Why `task` uses the same objects and order: NTP slices the demo step by step (scoping) and hands each slice to the
sub-program for the matching step. If the demo shows other objects or another pick order, the slice for step *k* is
about a different object than the one to pick, and the model can only guess. We first trained sorting on same-task
demos with different objects (the sorting training file's other demos share only the category→tray mapping): object
accuracy 62%, rollout success 0% for all 3 seeds (kept in `results/history/3_sort_ptask_different_objects/`). With same-instance spec
demos it is 98–99.6% and 68–79%.

Pairing rule (`ntp.data.pair_spec_episodes`): same `task_id` and same instance (`Episode.instance()`: every
non-primitive call with its arguments), drawn at random (seed 0). Training also requires the same call structure, so
the scope labels line up; an episode without such a partner uses its own demo (reported in the training log). At
rollout the structure need not match.

Spec demos needed (`datasets/collect_spec_demos.py`, `docs/dataset_generation.md` "Spec demos"):

| Task | Training pairs from | Eval spec from | Self-fallbacks (train / eval) |
|---|---|---|---|
| Stacking | `stack_train.h5` + `stack_train_spec.h5` (1 demo per task otherwise) | `stack_test_spec.h5` | 0 / 0 |
| Sorting | `sort_train.h5` + `sort_train_spec.h5` | `sort_test_spec.h5` | 24 of 1000 / 0 |
| Cleanup | `cleanup_train.h5` (4 same-instance demos per task) | `cleanup_test_spec.h5` | 3 of 960 / 0 |
| Counting | their train files (2–27 same-instance demos per task) | the val file's other demo of the task | 0 / 0 |

With `task`, stacking and sorting train on twice as many executions as with `self` (each demo and its spec twin are
both training episodes). Cleanup and counting use the same data in both settings.

## Training

| Setting | Value |
|---|---|
| Optimiser | Adam, lr 1e-3, no weight decay |
| Batch size | 64 |
| Epochs | 50 (stacking, sorting, cleanup); 100 (button, bowl, pepper: tiny datasets) |
| Curriculum | on (NPI-style: batches drawn in proportion to each program's error, momentum 0.9) |
| Spec stride (`--spec-stride`) | 10 (the demo is subsampled to every 10th frame) |
| Seed (`--seed`) | 0; sorting also 1 and 2 (run-to-run spread) |
| Device | RTX 4070 Laptop GPU; 5–15 min per NTP task, under a minute per counting task |
| Checkpoint | the final epoch (no early stopping or model selection) |

`--val-data` is only monitored, never used to pick a checkpoint. Each checkpoint stores `spec_stride`,
`merge_moves`, `pair` and `seed` in `extra`; `ntp.rollout` reads them.

```bash
# pair=self (checkpoints/{t}.pt)
for t in stack sort cleanup; do
  uv run python -m ntp.train --data datasets/${t}_train.h5 --val-data datasets/${t}_test.h5 \
    --epochs 50 --out checkpoints/$t.pt > checkpoints/$t.log 2>&1
done
for s in 1 2; do
  uv run python -m ntp.train --data datasets/sort_train.h5 --val-data datasets/sort_test.h5 \
    --epochs 50 --seed $s --out checkpoints/sort_s$s.pt > checkpoints/sort_s$s.log 2>&1
done
for t in button bowl pepper; do
  uv run python -m ntp.train --data datasets/${t}_train.h5 --val-data datasets/${t}_val.h5 \
    --epochs 100 --out checkpoints/$t.pt > checkpoints/$t.log 2>&1
done

# pair=task (checkpoints/{t}_ptask.pt)
D=datasets
uv run python -m ntp.train --pair task --epochs 50 --data $D/stack_train.h5 $D/stack_train_spec.h5 \
  --val-data $D/stack_test.h5 $D/stack_test_spec.h5 --out checkpoints/stack_ptask.pt
for s in 0 1 2; do   # seed 0 -> sort_ptask.pt, 1 -> sort_ptask_s1.pt, 2 -> sort_ptask_s2.pt
  uv run python -m ntp.train --pair task --epochs 50 --seed $s --data $D/sort_train.h5 $D/sort_train_spec.h5 \
    --val-data $D/sort_test.h5 $D/sort_test_spec.h5 --out checkpoints/sort_ptask$([ $s = 0 ] || echo _s$s).pt
done
uv run python -m ntp.train --pair task --epochs 50 --data $D/cleanup_train.h5 \
  --val-data $D/cleanup_test.h5 $D/cleanup_test_spec.h5 --out checkpoints/cleanup_ptask.pt
for t in button bowl pepper; do
  uv run python -m ntp.train --pair task --epochs 100 --data $D/${t}_train.h5 --val-data $D/${t}_val.h5 \
    --out checkpoints/${t}_ptask.pt
done
```

| Task | Train episodes (self / task) | Training samples (self / task) | Val samples (self / task) |
|---|---|---|---|
| Stacking | 1000 / 2000 | 39,465 / 78,930 | 1,953 / 3,906 |
| Sorting | 500 / 1000 | 35,770 / 71,538 | 6,927 / 13,855 |
| Cleanup | 960 / 960 | 64,725 / 64,725 | 3,555 / 7,110 |
| Button | 50 | 462 | 96 |
| Bowl | 50 | 674 | 136 |
| Pepper | 50 | 906 | 180 |

The counting `pair=self` checkpoints (`button.pt`, `bowl.pt`, `pepper.pt`) are from 2026-11-20: the merge and the
zero-step fix don't change their data, so they were not retrained.

## Sim rollout evaluation

`ntp/rollout.py` (see `docs/ntp.md`, "Sim rollout evaluation"). For each episode of the eval file: rebuild the
scene from its stored task and seed, give the model its spec (own demo, or the same-instance demo from
`--spec-data`), and let it drive.

| Setting | Value |
|---|---|
| EOP threshold | 0.5 |
| Max call depth | 8 |
| Max steps per program call | 50 |
| API-call budget (`--api-budget`) | 2× the demo's API calls (at least demo + 10), counted in model calls (merged moves count once) |
| Object mask | `move_to` can only target objects present in the scene (`SimRobot.arg_mask`) |
| Success | `env._check_success()`, the same check every stored demo passed. Judged on the scene at the end, so a run that finishes the task and then hits a budget still counts as success. |
| Env | robosuite 1.5.1, MuJoCo 3.2.7, Sawyer, BASIC controller, 20 Hz, state only, `OMP_NUM_THREADS=1` |
| Per-call settings | re-derived from the expert's rules by `SimRobot` (tolerances, step limits, slow counted motions, held object) |

```bash
D=datasets
# pair=self (the checkpoint's pairing is the default)
for t in stack sort sort_s1 sort_s2 cleanup; do
  uv run python -m ntp.rollout --ckpt checkpoints/$t.pt --data $D/${t%_s*}_test.h5 --out results/final/rollout_$t.json
done
for t in button bowl pepper; do
  uv run python -m ntp.rollout --ckpt checkpoints/$t.pt --data $D/${t}_val.h5 --out results/final/rollout_$t.json
done
# pair=task
for t in stack sort cleanup; do
  for c in ${t}_ptask $([ $t = sort ] && echo sort_ptask_s1 sort_ptask_s2); do
    uv run python -m ntp.rollout --ckpt checkpoints/$c.pt --data $D/${t}_test.h5 --spec-data $D/${t}_test_spec.h5 \
      --out results/final/rollout_$c.json
  done
done
for t in button bowl pepper; do
  uv run python -m ntp.rollout --ckpt checkpoints/${t}_ptask.pt --data $D/${t}_val.h5 --out results/final/rollout_${t}_ptask.json
done
```

Adapter check: `--replay` (the demo's own calls, merged, instead of the model) succeeded on every episode tried
(3 per NTP task), and `tests/test_rollout.py` replays a full stacking episode merged and unmerged with the exact
same number of sim steps.

## Results

Rollout success on every episode of the eval file (stacking 50, sorting 100, cleanup 50, counting 10 each). Sorting
is the mean over 3 training seeds, with the per-seed values. Teacher-forced accuracies are on the val set at the last
epoch (seed 0).

| Task | **pair=self** | **pair=task** | Paper (sim, full state) |
|---|---|---|---|
| Stacking | **96%** (48/50) | **100%** (50/50) | ≈85% (Fig. 6, unseen tasks) |
| Sorting | **84%** (88 / 81 / 84) | **75%** (68 / 79 / 79) | >90% (Fig. 5) |
| Cleanup | **100%** (50/50) | **94%** (47/50) | 55–100% |
| Button | 30% (n=1: 75%, n=3: 0%) | 40% (n=1: 100%, n=3: 0%) | not in the paper |
| Bowl | 40% (n=1: 50%, n=3: 33%) | 30% (n=1: 50%, n=3: 17%) | not in the paper |
| Pepper | 40% (n=1: 100%, n=2, 3: 0%) | 30% (n=1: 75%, n=2, 3: 0%) | not in the paper |

| Task | Object acc. (self / task) | Scope acc. (self / task) | Program acc. (self / task) |
|---|---|---|---|
| Stacking | 100 / 99.9% | 97.1 / 95.6% | 99.9 / 100% |
| Sorting | 99.1 / 98.4% | 93.2 / 93.4% | 100 / 99.9% |
| Cleanup | 99.9 / 99.8% | 96.8 / 94.9% | 100 / 100% |
| Button | 100 / 100% | 27.3 / 31.8% | 91.7 / 90.6% |
| Bowl | 100 / 100% | 43.8 / 25.0% | 94.1 / 93.4% |
| Pepper | 100 / 100% | 55.0 / 55.0% | 96.1 / 95.6% |

Reading the numbers:
- **No calls to absent objects** in any run (the object mask), and no task-spec fallbacks at evaluation.
- **Stacking and cleanup** match or beat the paper in both settings. Stacking `task` also had twice the training data.
- **Sorting** is the one task below the paper (75–84% vs >90%). Its failures are mostly runs that exhaust the call
  budget (2–21 of 100 per seed), and the spread between seeds is about ±5 points, so one seed is not enough to
  compare. `task` is lower than `self`, as expected from the harder test.
- **Counting tasks**: success for n=1, failure for n=3 in both settings. Each repetition starts and ends in the same
  state, so a memory-less NTP cannot tell how many it has done: the expected baseline for EvoMem. Their 10-episode
  val sets give roughly ±15 points, so the self/task differences there are noise.
- Eval set sizes give roughly ±5–7 points on 50 episodes and ±4–5 on 100.

### History (same eval sets, pair=self)

| Version | Stacking | Sorting | Cleanup |
|---|---|---|---|
| Original (2026-11-20) | 8% | 63% | 88% |
| + drop zero-step calls (2026-11-21/22) | 88% | 49% | (not retrained) |
| + merge moves, object mask (final) | 96% | 84% (3 seeds) | 100% |

Old checkpoints: `checkpoints/{stack,sort}_before_noop_fix.pt`, `checkpoints/{stack,sort,cleanup}_before_merge.pt`.
Rollout results (`results/`, tracked in git): `final/` holds the final runs above (`rollout_{task}.json` = pair=self,
`rollout_{task}_ptask.json` = pair=task, `_s1` / `_s2` = sorting seeds); `history/1_original/` the 2026-11-20 runs,
`history/2_zero_step_fix/` the stacking and sorting runs after the zero-step fix, `history/3_sort_ptask_different_objects/`
the failed sorting pair=task attempt; `run_logs/` the job logs and the CPU temperature log (`temps.log`).

## Thermal limits (this laptop)

Rollouts and data collection are CPU-bound (MuJoCo); only training uses the GPU. On this laptop 17 or 8 parallel
sim processes pushed the CPU package to 95–99 °C within seconds; 4 processes hold about 80–88 °C. All runs above were
done with at most 4 sim processes, one thread each, and a watchdog that pauses jobs at 94 °C and stops them at 99 °C (readings in `results/run_logs/temps.log`).
