# Plan: counting-task dataset for the VLA / memory model

**Goal:** `collect_memory.py` (press button / lift bowl / pour pepper) writes the same **raw-trace format** as
`collect_ntp.py`, with the extra fields a VLA with memory needs. Afterwards one loader (`ntp_samples.py`) reads all
6 tasks, and NTP, CountVonCount and the VLA all train from the same files.

**Why:** the counting tasks still use the old format. They have no `obj_valid`, no `events/ok`, `prog_id` is an
event index, there are no vocabulary attributes, images are only 128 px and off by default, and the language
instruction is only an episode attribute. These are the memory tasks, so they are the ones the VLA needs most.

Background: `DatasetFormatSuggestion.md` (the agreed raw-trace idea), README section "Raw-trace format".

---

## Step 0: decide as a team (before writing any code)

Fill in each answer and commit this file, so the format is written down this time.

| # | Question | Suggested default | Answer |
|---|---|---|---|
| D1 | Image size | 256 x 256 (512 is ~4x the disk; check what DeltaTok / the VLA backbone actually needs) | |
| D2 | Cameras | `agentview` + `robot0_eye_in_hand` (wrist). VLAs usually use both | |
| D3 | Language instruction per episode | Yes, as an attr `instruction` (counting tasks already generate it) | |
| D4 | Robot state (proprio) | eef pos (3) + eef quat (4) + gripper finger qpos (2) + gripper command (1) | |
| D5 | Per-step count label (`count_t`, the env's counter at step t) | Yes. Not a model input, but needed to measure over/under-counting and to debug memory | |
| D6 | Episodes per task | 50 train (paper) + 2 per ID/OOD variant for eval | |
| D7 | Control rate / action space | Keep the 20 Hz, 7-D OSC delta `[dx,dy,dz,0,0,0,grip]` | |
| D8 | Slot count `N` | 16, same as NTP tasks (`ntp_tasks.N_SLOTS`) | |

Disk check before collecting: `T` ≈ 150–300 steps per counting episode. At 256 px, one camera is about
200 KB per raw frame, so an episode is ~40–60 MB before gzip; 2 cameras × 150 train episodes ≈ 15 GB raw.

---

## Step 1: write the raw-trace format in `collect_memory.py`

Reuse what the NTP collector already has. Don't write a new saver.

1. **Primitives:** make `MemoryPrimitives` (in `collect_memory.py`) record the same per-step logs as
   `NTPPrimitives` in `collect_ntp.py`:
   - `event_id` per step (innermost event index), with `prog_id` = vocabulary id (`ntp_samples.PROG_ID`).
     Copy `NTPPrimitives._reset_trace` / `_record`.
   - a per-call `ok` flag: copy the `program()` context manager and `_set_ok` from `NTPPrimitives`.
   - The counting vocabulary (`press_button`, `press`, `lift_bowl`, `grasp`, `lift`, `pour_pepper`, `shake`,
     `place_left`, `home` and the modes `press`, `up`, `over`, `shake`, `left_above`, `left_at`) is **already** in
     `ntp_samples.PROGRAMS` / `MODES`. Don't reorder those lists, only append.
   - Easiest route: subclass `NTPPrimitives` instead of `TracedPrimitives`, and override `move_to` / `home` as
     `MemoryPrimitives` does now.
2. **`ok` rules** (write them in the class docstring):
   - `move_to` / `home`: reached the target
   - `grip`: object grasped (bowl / shaker; for the button, always true)
   - `press` / `lift` / `shake`: the env counter went up by exactly 1 during the call (read `env.counts()`
     before and after)
   - `place_left`: `success_terms()["pepper_left"]`
   - root: `env._check_success()`
3. **Saving:** replace `save_episode(...)` in `collect_memory.main` with `collect_ntp.save_raw_trace(...)`.
   - Pass `valid=` so absent distractor slots are `obj_valid = False`. Get the mask from the env: the slots
     `memory_env` filled this episode.
   - Pad to `N_SLOTS` (D8).
   - Keep the episode attrs collect_memory writes today (`task`, `n`, `color`, `split`, `variant`,
     `instruction`, `count`, `task_id`, `terms`) and add `task_kind="counting"`, `n_goals=n`.
4. **File attrs:** same as `collect_ntp.main`: `format`, `task_kind`, `root_program`, `programs`, `modes`,
   `n_slots`, `camera`, `img_size`. Since each output file holds one counting task, `root_program` is that task.
5. **Images:** default ON with `--img-size` (D1) and `--cameras` (D2); add `--no-images`, mirroring
   `collect_ntp.py`.
   - `save_raw_trace` writes one `image` dataset. Extend it to write `image/<camera>`, or one key per camera
     like `image_wrist`.
   - Update `ntp_samples.RawTrace.images` to match. Keep `image` meaning agentview so existing code still works.

## Step 2: add the VLA fields (from the Step 0 decisions)

All of these are per-step arrays with `T+1` rows, written by `save_raw_trace` only when present in `p.log`, so the
NTP collector is unaffected:

| Key | Shape | Source |
|---|---|---|
| `eef_quat` | (T+1, 4) | `obs["robot0_eef_quat"]` (D4) |
| `gripper_qpos` | (T+1, 2) | `obs["robot0_gripper_qpos"]` (D4) |
| `count` | (T+1,) int | `env.counts()["count"]` at each step (D5) |
| `image_wrist` | (T+1, S, S, 3) uint8 | `obs["robot0_eye_in_hand_image"][::-1]` (D2) |

Add the logging in `MemoryPrimitives._record` (call `super()._record` first). The episode attr `instruction`
(D3) already exists. Also add it to `collect_ntp.py` episodes, e.g. "Stack cube_5 on cube_3, then ...", if the VLA
trains on those tasks too.

## Step 3: loaders

1. `ntp_samples.build_samples_h5` should work on the new counting files unchanged. Check it.
2. `ntp_samples.RawTrace.episode`: also return `instruction`, `count`, and the proprio arrays when present.
3. `CountVonCountSamples`: add `with_instruction=True` (item gets the string) and expose `count_t` for eval.
4. `ntp/data.py load_h5_episodes` (NTP baseline) already handles `obj_valid`, so nothing to do. Re-run
   `uv run python -m ntp.train --data button_train.h5` once to confirm.

## Step 4: docs

- README "Raw-trace format" table: add the new keys, and say the counting tasks now use it.
- README "HDF5 trace format" section (old format): mark it as legacy, used only by `collect.py`'s 2-cube demo.
- `collect_memory.py` docstring: new output format and flags.

## Step 5: verify

1. Tests (add to `tests/test_memory_tasks.py`, MuJoCo headless):
   - one episode per task: keys and shapes match the README table; `obj_valid` is False exactly on the absent
     distractor slots; `events/ok` is all True on a successful episode
   - `count` is non-decreasing and ends at `n`
   - `build_samples_h5` runs on the file and the card count is > 0
   - existing invariant (see `tests/test_collect_trace.py`): `grip[t] == action[t-1][6]`
2. `uv run pytest` passes. Existing NTP tests must not change.
3. Smoke-collect 2 episodes per task with images and open one in Python. Check the frames look right: not
   upside down, and the wrist camera shows the gripper.
4. Measure disk per episode and update the estimate in Step 0.

## Step 6: collect

From `datasets/`, with `MUJOCO_GL=egl` on a headless Linux box:
```
uv run python collect_memory.py --task press_button --demos 50 --out button_train.h5
uv run python collect_memory.py --task lift_bowl    --demos 50 --out bowl_train.h5
uv run python collect_memory.py --task pour_pepper  --demos 50 --out pepper_train.h5
uv run python collect_memory.py --variants 51-60 --demos 2 --out pepper_eval.h5      # one task per file
uv run python collect_memory.py --variants 61-70 --demos 2 --out bowl_eval.h5
uv run python collect_memory.py --variants 71-80 --demos 2 --out button_eval.h5
```
Don't commit `.h5` files (they're in `.gitignore`); share them through the team drive.

---

## Out of scope / known gaps

- **Sim rollout evaluation** (running a trained policy in the env and scoring the count) needs an adapter from
  `ntp/executor.py RobotAPI` to the robosuite envs. That's a separate task.
- **Image data for the NTP tasks** (stacking / sorting / clean-up) isn't needed for the counting experiments. At
  512 px it would be hundreds of GB.
