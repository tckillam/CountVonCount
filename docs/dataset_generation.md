# Dataset generation: seeds and reproducibility

Dataset generation is **deterministic**: the same task with the same seed always produces the same episode, on any
core and in any order. Every episode stores its `seed` and `task_id`, so nothing needed to rebuild it is lost.

- **Test sets** reproduce exactly from the README commands.
- **NTP training sets** (stacking, sorting, cleanup) were generated in parallel pieces. The plain README command
  gives *different* (equally valid) episodes; the piece commands below reproduce the data exactly.
- **Counting tasks** (button, bowl, pepper) were single runs and reproduce from their commands.

## Terms

- **Episode**: one complete demo of a task, from the starting layout to done, with every step recorded.
  `stack_train.h5` holds 1000 of them.
- **Seed**: a number that sets the random parts of the scene (object positions, distractor colours). Each episode
  needs a different seed so the model sees varied layouts instead of memorising one.
- **Expert**: the scripted controller that performs the demo. It is not perfect.
- **Failed attempt**: the expert sometimes fails (grasp slips, a neighbouring object is knocked, a tower topples,
  a `move_to` runs out of steps). Failed demos are discarded and the collector retries with the **next** seed.
  Failures are deterministic too: the same seed fails the same way. Stacking fails ~30% of attempts.

## How seeds are assigned

A run starts at `--seed0` (default 0) and adds 1 per **attempt**, including failed ones. So 84 saved episodes may
use ~120 seeds, and some seeds are missing from the saved file.

## Test vs training

| | How it was run | Seeds | Reproduce with README command? |
|---|---|---|---|
| Test (`*_test.h5`) | One process, default `--seed0 0` | 0, 1, 2, … (stack_test: 0–68) | **Yes** |
| Train (`*_train.h5`) | 12 / 4 / 6 parallel processes, each with its own task slice and `--seed0 k×1,000,000` | 0–~124, 1,000,000–~1,000,124, … | **No**, use the piece commands below |

Why train differs: in the single README run, a task gets whatever seed the counter has reached (e.g. 120). In the
parallel run it got a seed from its process's block (e.g. 1,000,028). Different seed → different layout →
different episode. The **tasks** (goals) are the same in both; only the starting layouts differ.

Why the gap of 1,000,000: the number of seeds a process uses is not known in advance (it depends on failures), so
tight ranges like 0–100 / 101–200 could overlap and duplicate layouts. The large gap guarantees they never do.

## Commands that produced the current datasets

Run from `datasets/` with `MUJOCO_GL=egl OMP_NUM_THREADS=1`. Training pieces: process `k` takes every `n`-th task of
the split file's `"train"` list, starting at index `k` (`train[k::n]`), passed as repeated `--task-id`.

```bash
# Task slice for piece k of n, as --task-id flags
ids() { python3 -c "import json,sys; s=json.load(open('$1'))['train']; n,k=int(sys.argv[1]),int(sys.argv[2]); \
print(' '.join('--task-id '+t for t in s[k::n]))" "$2" "$3"; }

# Stacking train: 12 pieces
for k in $(seq 0 11); do
  uv run python collect_ntp.py --task stacking --split train --no-images \
    --out stack_train_$k.h5 --seed0 $((k*1000000)) $(ids stack_split.json 12 $k) &
done
# Sorting train: 4 pieces
for k in 0 1 2 3; do
  uv run python collect_ntp.py --task sorting --split train --no-images \
    --out sort_train_$k.h5 --seed0 $((k*1000000)) $(ids sort_split.json 4 $k) &
done
# Cleanup train: 6 pieces
for k in $(seq 0 5); do
  uv run python collect_ntp.py --task cleanup --split train --no-images \
    --out cleanup_train_$k.h5 --seed0 $((k*1000000)) $(ids cleanup_split.json 6 $k) &
done

# Test sets (single runs, seed 0)
uv run python collect_ntp.py --task stacking --split test --max-tasks 50 --no-images --out stack_test.h5 &
uv run python collect_ntp.py --task sorting  --split test --max-tasks 100 --demos-per-task 1 --no-images --out sort_test.h5 &
uv run python collect_ntp.py --task cleanup  --split test --max-tasks 50  --demos-per-task 1 --no-images --out cleanup_test.h5 &

# Counting tasks (single runs; old format, collected before the raw-trace merge)
uv run python collect_memory.py --task press_button --demos 50 --out button_train.h5 &
uv run python collect_memory.py --task lift_bowl    --demos 50 --out bowl_train.h5 &
uv run python collect_memory.py --task pour_pepper  --demos 50 --out pepper_train.h5 &
uv run python collect_memory.py --variants 71-75 --demos 2 --seed0 5000 --out button_val.h5 &
uv run python collect_memory.py --variants 61-65 --demos 2 --seed0 5000 --out bowl_val.h5 &
uv run python collect_memory.py --variants 51-55 --demos 2 --seed0 5000 --out pepper_val.h5 &
wait
```

The pieces were then merged in order (`_0`, `_1`, …) into `stack_train.h5`, `sort_train.h5`, `cleanup_train.h5`,
renumbering episodes. Merging in a different order gives the same episodes in a different order.

## Spec demos for `--pair task` (2026-11-22/23)

`--pair task` conditions the model on **another demo of the same task instance**: same objects and goals, objects
placed differently (the stricter "unseen layout" test; the NTP paper does not define its pairing precisely, see
`docs/training_and_eval.md`, "Task-spec pairing"). Our test files have one demo per task, and so does
`stack_train.h5`. `collect_spec_demos.py` records one more demo for each successful episode of a file: same `present`
objects, goal order and constraints (copied from the episode's `spec` attr), new layout from a new seed. Same objects
and order matter: NTP hands demo step *k* to execution step *k*, so a demo with other objects or another pick order
doesn't say what to pick. Source files are never modified; the new demos go to separate files.

| File | Demos | Made from | Seeds |
|---|---|---|---|
| `stack_train_spec.h5` | 1 per episode of `stack_train.h5` (1000) | `stack_train.h5` | 20,000,000 + i×50 + attempt |
| `sort_train_spec.h5` | 1 per episode of `sort_train.h5` (500) | `sort_train.h5` | 30,000,000 + i×50 + attempt |
| `stack_test_spec.h5` / `sort_test_spec.h5` / `cleanup_test_spec.h5` | 1 per test episode | `*_test.h5` | 100,000,000 + i×50 + attempt |

`i` is the source episode's index (its `ep_<i>` name is kept, and `spec_of_episode` names it), and the attempt counter
restarts for every episode, so a seed depends only on the episode, never on the sharding or on other episodes'
failures. Cleanup training (4 demos per task) and the counting files (2 to 27 per task) already hold several demos of
each task *instance* and need none. Sorting training has 125 demos per task, but a sorting task is only the
category→tray mapping: its demos have different objects and pick orders, so it needs its own spec demos too.
Every source episode got one (none needed more than 50 attempts).

```bash
cd datasets
for k in 0 1 2; do
  uv run python collect_spec_demos.py --src stack_train.h5 --out spec_pieces/stack_train_spec_$k.h5 \
    --seed0 20000000 --shard $k/3 &
done
for k in 0 1 2 3; do   # run after the others (4 processes at a time)
  uv run python collect_spec_demos.py --src sort_train.h5 --out spec_pieces/sort_train_spec_$k.h5 \
    --seed0 30000000 --shard $k/4 &
done
for t in sort stack cleanup; do
  uv run python collect_spec_demos.py --src ${t}_test.h5 --out spec_pieces/${t}_test_spec_0.h5 --seed0 100000000
done &
wait
uv run python collect_spec_demos.py --merge stack_train_spec.h5 spec_pieces/stack_train_spec_{0,1,2}.h5
uv run python collect_spec_demos.py --merge sort_train_spec.h5 spec_pieces/sort_train_spec_{0,1,2,3}.h5
for t in sort stack cleanup; do uv run python collect_spec_demos.py --merge ${t}_test_spec.h5 spec_pieces/${t}_test_spec_0.h5; done
```

Run with at most 4 processes at a time: more than that drove this laptop's CPU to 98 °C within seconds (see
`docs/training_and_eval.md`, "Thermal limits").

## Verification (2026-11-21)

- Same command run twice: every saved array identical (actions, positions, gripper, programs, `ok` flags).
- Rebuilt two stored training episodes from their stored task and seed on one core
  (`stack_1359` / seed 1,000,028 and `stack_965` / seed 5,000,125): identical to the copies in `stack_train.h5`.
- Piece task slices checked against every stored training episode: all match.
- Caveat: tested on one machine with the pinned versions in `uv.lock` (MuJoCo 3.2.7, robosuite 1.5.1). A different
  machine or MuJoCo version can give tiny floating-point differences that grow over long episodes.

## Time

Measured on one core: stacking ~6 s, sorting ~7 s, cleanup ~3 s per saved episode (failed attempts included).

| Training set | Episodes | One core |
|---|---|---|
| Stacking | 1000 | ~1.7 h |
| Sorting | 500 | ~1 h |
| Cleanup | 960 | ~0.8 h |
| **Total** | | **~3.5 h** (allow up to ~5 h) |

In parallel it took 1–2 hours, not 22× faster, because 30+ processes shared the CPU and it throttled.

## VLA (counting tasks)

Same idea, with one difference in how tasks are chosen:

- `collect_memory.py` first draws the task list (count `n`, colour) from a random generator seeded with `--seed0`,
  then runs episodes with seeds `seed0, seed0+1, …`, one per attempt. A failed attempt retries the **same task**
  with the next seed.
- So one run with the same `--seed0` and `--demos` reproduces the same tasks and episodes. The counting sets are small
  (50 train episodes per task), so they don't need to be split; run each as a single process.
- If they ever are split, the same issue as NTP training applies: record each piece's `--seed0`.
- Images: not yet verified that rendering is bit-identical between runs. Check once with two image runs before
  relying on regenerating instead of sharing files.
- The current `button/bowl/pepper` files are in the old format and have no images. They must be re-collected for the
  VLA after the Step 2 fields and the image size are decided (`docs/vla_dataset_plan.md`).

## Recommendations

1. **Share the files** (team drive, not git; `.h5` is gitignored). This is the simplest way to guarantee everyone
   trains on the same data.
2. **Task-based seeds for new collections: `--seed-scheme task_block`** (added 2026-11-22, `datasets/seeding.py`).
   Each task owns a block of 1000 seeds: `seed = seed0 + task_index × 1000 + attempt`, with `task_index` the task's
   position in the split file (`train` then `test`) for `collect_ntp.py`, or the demo job's position in the job list
   for `collect_memory.py`. One process, 22 processes, a different order or a single `--task-id` then give identical
   episodes, and no `--seed0 k×1,000,000` offsets are needed.
   - The default stays `--seed-scheme counter`, the original running counter, so **every command above still
     reproduces the current files exactly** (re-checked on 3 `stack_test.h5` episodes: bit-identical).
   - Each new file records its scheme in the `seed_scheme` and `seed0` file attrs. Files without the attr were made
     with `counter`.
   - `tests/test_seeding.py` checks that `counter` matches the original loop and that `task_block` is split-independent.
   - The spec demos (`collect_spec_demos.py`) already use per-episode seeds (section above).
