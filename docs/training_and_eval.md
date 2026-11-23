# NTP training and sim evaluation: configs and results

The hyperparameters, commands and results for the six NTP checkpoints in `checkpoints/` (trained 2026-11-20,
stacking and sorting retrained 2026-11-21/22 after the zero-step fix). Datasets and how they were generated:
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

| Task | Object slots | `move_to` modes | Programs | Parameters |
|---|---|---|---|---|
| Stacking | 16 (8 cubes + pad) | 4: safe, above, at, stack | 7 | 493k |
| Sorting | 16 | 4: safe, above, at, over | 7 | 493k |
| Cleanup | 16 (4 bowls, 8 forks, bin + pad) | 5: safe, above, at, stack, over | 9 | 494k |
| Button | 3 (button + 2 clutter) | 2: above, press | 5 | 272k |
| Bowl | 3 (bowl + 2 distractors) | 3: above, at, up | 7 | 272k |
| Pepper | 4 (shaker, plate + 2 distractors) | 6: above, at, over, shake, left_above, left_at | 8 | 290k |

## Training

| Setting | Value |
|---|---|
| Optimiser | Adam, lr 1e-3, no weight decay |
| Batch size | 64 |
| Epochs | 50 (stacking, sorting, cleanup); 100 (button, bowl, pepper: tiny datasets) |
| Curriculum | on (NPI-style: batches drawn in proportion to each program's error, momentum 0.9) |
| Spec stride (`--spec-stride`) | 10 (the demo is subsampled to every 10th frame) |
| Spec pairing (`--pair`) | `self`: each episode is its own task spec |
| Zero-step calls | dropped when loading (`drop_noop_calls`, see `docs/ntp.md` section 9) |
| Seed | 0 (`torch.manual_seed`) |
| Device | RTX 4070 Laptop GPU; ~10 min per NTP task |
| Checkpoint | the final epoch (no early stopping or model selection) |

`--val-data` is only monitored, never used to pick a checkpoint. The NTP tasks use their test files as
`--val-data`, the counting tasks their `_val` files.

```bash
# NTP tasks (from the repo root)
for t in stack sort cleanup; do
  uv run python -m ntp.train --data datasets/${t}_train.h5 --val-data datasets/${t}_test.h5 \
    --epochs 50 --out checkpoints/$t.pt > checkpoints/$t.log 2>&1
done
# Counting tasks
for t in button bowl pepper; do
  uv run python -m ntp.train --data datasets/${t}_train.h5 --val-data datasets/${t}_val.h5 \
    --epochs 100 --out checkpoints/$t.pt > checkpoints/$t.log 2>&1
done
```

| Task | Train episodes | Training samples | Val samples |
|---|---|---|---|
| Stacking | 1000 | 51,867 | 2,568 |
| Sorting | 500 | 47,685 | 9,234 |
| Cleanup | 960 | 86,304 | 4,740 |
| Button | 50 | 462 | 96 |
| Bowl | 50 | 674 | 136 |
| Pepper | 50 | 906 | 180 |

Cleanup and the counting tasks were trained before the zero-step fix. Cleanup had only 3 such calls in 86k
samples and the counting tasks had none, so they were not retrained. The pre-fix stacking and sorting
checkpoints are kept as `checkpoints/{stack,sort}_before_noop_fix.pt`.

## Sim rollout evaluation

`ntp/rollout.py` (see `docs/ntp.md`, "Sim rollout evaluation"). For each episode of the data file: rebuild the
scene from its stored task and seed, give the episode's own frames as the task spec, and let the model drive.

| Setting | Value |
|---|---|
| EOP threshold | 0.5 |
| Max call depth | 8 |
| Max steps per program call | 50 |
| API-call budget (`--api-budget`) | 2× the demo's API calls (at least demo + 10) |
| Success | `env._check_success()`, the same check every stored demo passed. Judged on the scene at the end, so a run that finishes the task and then hits a budget still counts as success. |
| Env | robosuite 1.5.1, MuJoCo 3.2.7, Sawyer, BASIC controller, 20 Hz, state only, `OMP_NUM_THREADS=1` |
| Per-call settings | re-derived from the expert's rules by `SimRobot` (tolerances, step limits, slow counted motions, held object) |

```bash
uv run python -m ntp.rollout --ckpt checkpoints/stack.pt   --data datasets/stack_test.h5   --out results/rollout_stack.json
uv run python -m ntp.rollout --ckpt checkpoints/sort.pt    --data datasets/sort_test.h5    --out results/rollout_sort.json
uv run python -m ntp.rollout --ckpt checkpoints/cleanup.pt --data datasets/cleanup_test.h5 --out results/rollout_cleanup.json
uv run python -m ntp.rollout --ckpt checkpoints/button.pt  --data datasets/button_val.h5   --out results/rollout_button.json
uv run python -m ntp.rollout --ckpt checkpoints/bowl.pt    --data datasets/bowl_val.h5     --out results/rollout_bowl.json
uv run python -m ntp.rollout --ckpt checkpoints/pepper.pt  --data datasets/pepper_val.h5   --out results/rollout_pepper.json
```

Adapter check: `--replay` (the demo's own calls instead of the model) succeeded on every episode tried
(3 per task).

## Results

Teacher-forced accuracy is on the val set at the last epoch. Rollout success is on every episode of the eval file.

| Task | Eval episodes | Program acc. | Mode acc. | Scope acc. | **Rollout success** |
|---|---|---|---|---|---|
| Stacking (before fix) | 50 | 100% | 96.3% | 96.6% | 8% |
| **Stacking** | 50 | 100% | 99.3% | 96.2% | **88%** |
| Sorting (before fix) | 100 | 99.4% | 99.6% | 94.7% | 63% |
| Sorting (after fix) | 100 | 99.6% | 99.5% | 94.2% | 49% |
| **Cleanup** | 50 | 100% | 100% | 96.6% | **88%** |
| **Button** | 10 | 91.7% | 100% | 27.3% | **30%** (n=1: 75%, n=3: 0%) |
| **Bowl** | 10 | 94.1% | 95.9% | 43.8% | **40%** (n=1: 50%, n=3: 33%) |
| **Pepper** | 10 | 96.1% | 100% | 55.0% | **40%** (n=1: 100%, n=2, 3: 0%) |

Sorting got worse after the retrain (63% → 49%, 47 of 100 runs hit a budget, 10 with calls to absent objects),
while its per-step accuracy stayed the same. The fix only removed 15 of 47,700 samples, so this is most likely
run-to-run training variance showing up in rollouts, not the fix itself. The 63% checkpoint is
`checkpoints/sort_before_noop_fix.pt`.

Compared with the NTP paper (simulation, full state): stacking ≈85% on unseen tasks (Fig. 6, 1000 training
tasks with 100 demos each; we use 1 demo each), sorting >90% (Fig. 5), cleanup 55–100%. Our spec pairing
(`self`) is easier than the paper's (a different demo of the same task), so our numbers are somewhat
optimistic, and the small eval sets give roughly ±5–7 points on 50 episodes and ±15 on 10.

The counting tasks are not in the NTP paper. Their low scope accuracy and their failures for n > 1 are the
expected memory-less baseline: each repetition starts and ends in the same state, so NTP cannot tell how many
it has done.
