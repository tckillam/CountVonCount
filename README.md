# CountVonCount

 Extending NTP with EvoMem-VLA for Counting Tasks

## Neural Task Programming (`ntp/`)

From-scratch PyTorch implementation of NTP (Xu et al., ICRA 2018), trained on the expert traces
written by `datasets/collect.py`. Design, data format, training, inference and the EvoMem extension
point are documented in [`docs/ntp_and_cvc_architecture.md`](docs/ntp_and_cvc_architecture.md).

```bash
uv sync
uv run pytest -m "not slow"
uv run python -m ntp.train --data stack_train.h5 --out checkpoints/ntp.pt
```

## Simulation (robosuite / MuJoCo, Sawyer)

Requires Python 3.10-3.13. MuJoCo 3.2.7 does not provide wheels for newer Python
versions.

The project supports Windows, Linux, and macOS where Python and MuJoCo wheels are
available. Windows uses a compatibility loader for robosuite's MuJoCo DLL path;
Linux and macOS use robosuite's native loader. Rendering requires a desktop
OpenGL session; `MUJOCO_GL=egl` is for headless Linux, not Windows.

```bash
uv sync
uv run python datasets/env.py --render                  # 2-cube stack demo in the viewer
```

If `uv sync` reports `Access is denied` while uninstalling packages, close
running Python processes and recreate the local environment:

```powershell
Remove-Item -Recurse -Force .venv
uv sync
```

### NTP tasks: block stacking, object sorting, table clean-up

The three tasks of the NTP paper (Xu et al., ICRA 2018), on the same Sawyer table, with one collector
(`collect_ntp.py`), one environment (`ntp_env.py`) and one task module (`ntp_tasks.py`). Every task writes the
same raw-trace format (below) with `N = 16` object slots.

| Task (`--task`) | Program hierarchy | Scene | Task space and split |
| --- | --- | --- | --- |
| `stacking` | `block_stacking > pick_and_place > pick / place` | 8 cubes | 2000 goal-tower tasks from `stack_2000.json`; seeded split, 1000 train |
| `sorting` | `object_sorting > pick_and_drop > pick / drop` | 1-3 objects of each of 4 categories (red cube, blue tall block, green wide bar, yellow flat slab), 4 trays | 256 category-to-tray mappings. Train on the 4 cyclic mappings that cover every category-tray pair, test on the other 252 (as in the paper) |
| `cleanup` | `table_cleanup > pick_and_place` (bowls) `/ pick_and_drop` (forks) `> pick / place / drop` | 1-4 bowls, 0-8 forks, 1 bin | 297 tasks = bowl count x bowl stacking order x fork count; seeded split, 240 train |

Leaf APIs are always `move_to(obj, mode)`, `grip`, `release`. The sub-programs are:

- `pick(obj)`: `release` (only if the gripper is closed), `move_to(obj, safe)`, `move_to(obj, above)`, `move_to(obj, at)`, `grip`, `move_to(obj, safe)`
- `place(dest)`: `move_to(dest, safe)`, `move_to(dest, stack)`, `release`, `move_to(dest, safe)`
- `drop(dest)`: `move_to(dest, safe)`, `move_to(dest, over)`, `release`, `move_to(dest, safe)`

In **clean-up**, the first bowl goes into the bin, each further bowl is stacked on the previous one (in the task's
order), and then each fork is dropped onto the top bowl. Success means the bottom bowl is in the bin, every other
bowl is on the one before it, and every fork is in the bin. In **sorting**, success means every object is in the
tray its category maps to. Per episode, the sorting object counts and pick order are random (seeded).

```bash
cd datasets
uv run python collect_ntp.py --task stacking --split train --out stack_train.h5
uv run python collect_ntp.py --task stacking --split test  --out stack_test.h5   --max-tasks 50
uv run python collect_ntp.py --task sorting  --split train --out sort_train.h5          # 4 tasks x 125 demos
uv run python collect_ntp.py --task sorting  --split test  --out sort_test.h5    --max-tasks 100 --demos-per-task 1
uv run python collect_ntp.py --task cleanup  --split train --out cleanup_train.h5       # 240 tasks x 4 demos
```

- Each kind's split is written to `stack_split.json` / `sort_split.json` / `cleanup_split.json` the first time
  the collector runs. Later runs reuse it, so everyone shares one split. Delete the file only if you want a new split.
- Images are **on** by default: 512x512 `agentview` frames for the DeltaTok memory, about 475 MB per ~600-step
  episode before gzip. Use `--no-images` for a state-only trace, or `--img-size` to change the size.
- Useful flags: `--demos-per-task`, `--max-tasks`, `--n-train`, `--min-sep` (object spacing; default 0.10 for
  stacking, 0.12 otherwise), `--verbose` (print each failed attempt). The run ends with expert success per number
  of goals and a `failures by (n_goals, first failed goal idx)` summary.

**Simplifications vs. the paper:** the tasks are scaled down to fit 16 slots and the reachable table area. Sorting
uses 4-12 objects (the paper uses up to 40), and clean-up uses up to 8 forks (the paper uses up to 20). All objects are boxes
(categories differ by colour and proportions). Bowls are short square blocks, forks are small flat bars, trays are
open boxes, and the bin is a deep (12 cm) open box so that forks sliding off a tall stack stay inside. The paper does not give a
program hierarchy for clean-up, so the one above is our design.

#### Raw-trace format (`collect_ntp.py`)

The collector writes the unified **raw trace** from `docs/datasets.md`. Baseline NTP and
CountVonCount each build their training samples from it. `T = n_steps`, and every per-step array has `T + 1` rows:

| Key | Shape / dtype | Contents |
| --- | --- | --- |
| `obj_pos` | `(T+1, N, 3)` float32 | World frame, `N = --n-slots` (16), ordered as `obj_keys`. Each kind has a fixed slot layout: graspable objects first, containers last, then `pad<i>` |
| `obj_valid` | `(T+1, N)` bool | False for padded slots and for objects absent from the episode |
| `eef_pos`, `grip`, `action` | float32 | End-effector xyz, gripper command in effect before the step (`grip[t] = action[t-1][6]`, -1 at reset), 7-D action |
| `prog_id` | `(T+1,)` int64 | Program-vocabulary id of the innermost active call (-1 = none). **No longer an event index** |
| `event_id` | `(T+1,)` int64 | Index into `events/` of the innermost active call (what `prog_id` used to hold) |
| `image` | `(T+1, S, S, 3)` uint8 | `agentview` RGB, one gzip chunk per frame |
| `events/{name,args,parent,depth,start,end,ok,prog_id}` | one row per call | `ok` = per-call success flag, `prog_id` = vocabulary id |

File attrs: `format`, `task_kind`, `root_program`, `programs` and `modes` (JSON vocabularies from `ntp_samples.py`),
`n_slots`, `camera`, `img_size`. Episode attrs include `task_id`, `split`, `n_goals`, and `spec` (JSON with the goal
sequence, the success constraints and the present objects).
`ok` means: `move_to` reached its target; `grip` has both fingerpads on the object; `release` let go of it; `pick`
grasped and lifted it; `place` / `drop` / `pick_and_place` / `pick_and_drop` satisfied that object's success
constraint; the root program met every constraint.

How the expert stays reliable (`collect_ntp.py`, `NTPPrimitives`):

- **Dynamic safe height.** `move_to(obj, "safe")` goes to `max(SAFE_Z, tallest other object + SAFE_CLEARANCE)`,
  so transit always clears the tallest tower currently on the table (a fixed height cannot work for 8 cubes).
- **Geometry-aware heights.** `stack` / `over` heights come from the target's and the held object's sizes. For a
  container they use its floor (`stack`) or the top of whatever is already inside it (`over`); dropping onto an
  object also measures anything already piled on it, so the next fork is released above the pile instead of
  being pushed into it.
- **Grasp-offset compensation.** After lifting, the object's offset from the end effector is measured, and the
  *object* (not the fingertips) is aligned over the target for transit and the final descent.
- **Fits the gripper.** Objects are at most 5 cm across the gripper's closing axis, and all are boxes: round objects
  (and stacks of short cylinders) are unstable in MuJoCo and get tipped or walk over. Objects are spaced
  ≥ 12 cm apart in sorting and clean-up, and the end effector aligns to 4 mm above an object before descending.
  Short objects are grasped above their centre, so the fingertips (1.4 cm below the end effector) never reach the
  object's bottom and cannot shove the object underneath when stacking.
- **Goal ordering.** Stacking runs a stable topological sort (`order_goals`), so a cube is never picked after
  something has been placed on it.
- **Early abort.** After each goal its constraint is checked; a failed episode stops immediately and is not saved.

### HDF5 trace format

`collect.py` and `collect_memory.py` write one group `ep_XXXXX` per successful episode in the format below.
(`collect_ntp.py` writes the raw-trace superset described above.)

| Key                                                         | Contents                                                                                         |
| ----------------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| `action`, `eef_pos`, `grip`, `obj_pos`, `prog_id` | Per-step logs, length `n_steps + 1` (the last row is the terminal obs with a zero action)      |
| `image`                                                   | `agentview` RGB, only with `--images`                                                        |
| `events/{name,args,parent,depth,start,end}`               | The program call tree in call order; `start`/`end` index the step arrays (`end` exclusive) |
| attrs                                                       | `seed`, `success`, `spec`, `n_steps`, `obj_keys`, `move_timeouts`, plus task attrs   |

`obj_pos` is `(steps, N, 3)` in the world frame, ordered as `obj_keys`. `collect.py` logs its 2 cubes. Counting
tasks log fixed object slots (target object first, then distractor slots); absent slots report (0, 0, 0).

Leaf APIs are `move_to(obj, mode)`, `grip`, `release` (and `home` for the counting tasks). Modes:
`above`, `at`, `stack`, `safe`, `over` (NTP tasks); `press`, `up`, `over`, `shake`, `left_above`, `left_at` (counting).

### Building training samples (index cards)

The raw trace is the single source of truth. `ntp_samples.py` turns it into one **index card** per program call
(Fig. 3 of the NTP paper). A card only points back into the raw trace. It stores no observation features, so
baseline NTP and CountVonCount build their own observation views from the same cards when a sample is read:

```bash
cd datasets
uv run python ntp_samples.py stack_train.h5      # writes stack_train_samples.h5 (index cards) and prints a summary
```

```python
from ntp_samples import NTPSamples, CountVonCountSamples, collate_pad

ntp = NTPSamples("stack_train_samples.h5", spec_stride=1)                 # baseline NTP
cvc = CountVonCountSamples("stack_train_samples.h5", memory_factory=MyDeltaTokMemory, with_image=False)
loader = torch.utils.data.DataLoader(ntp, batch_size=64, shuffle=True, collate_fn=collate_pad)  # numpy -> torch.from_numpy
```

Card fields (int64, one row per call): `ep_id` (index into `ep_names`), `spec_start` / `spec_end` (the parent's
window), `state_t`, `prog_in` / `prog_out` (program ids in `PROGRAMS`, never event indices), `eop`,
`scope_start` / `scope_end` (relative to `spec_start`), `is_api`, `arg_obj` / `arg_mode` (slot id / `MODES` id,
-1 if absent), `event_in` / `event_out` (join key into the trace's `events/`, e.g. `events/ok`), `depth`,
`child_idx`, `n_children`. The samples file stores the raw trace's path relative to itself (`trace_file`), so
keep the two files together or pass `trace_path=` explicitly.

| View                     | Observation                                                                                                                 | Programs / args                                                                       | Extras                                                                    |
| ------------------------ | --------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- | ------------------------------------------------------------------------- |
| `NTPSamples`           | `[obj_i - eef (3N), eef xyz, grip]` = **3N + 4** (28 for 8 cubes), zero for invalid slots (same as `ntp/data.py`) | `NTP_PROGRAMS` / `NTP_MODES` (ids match `ntp.programs.block_stacking_programs`) | `spec_stride`                                                           |
| `CountVonCountSamples` | `spec_obj`/`state_obj` positions + `*_valid` bits, `*_robot` = `[eef, grip]`                                      | `PROGRAMS` / `MODES` (stacking + counting)                                        | `prog_history`, `context` from `memory_factory`, optional `image` |

Conventions to be aware of:

- **Windows are inclusive**, as on the `ntp` branch: `[start, end]`, where `frames[end]` is the state the call left
  behind (the raw trace has `T + 1` rows, so this frame always exists).
- **Scope targets are only given for non-API children.** For API children (`move_to`, `grip`, `release`, `home`)
  `has_scope` is False. Their labels, and padded spec steps, are `IGNORE = -100`, which `cross_entropy` skips.
- **Spec stride is a view option**, not part of the card. The window is subsampled with its first and last frame
  kept, and the scope is mapped onto the strided window.
- **Memory is built when a sample is read, never stored.** `memory_factory()` must follow the `ntp.memory.Memory`
  protocol (`reset` / `update` / `read`). It is replayed over the episode's API calls, using image frames if the
  trace has them and state frames otherwise. A sample at `state_t` sees every API call with `end <= state_t`.
  Replays are cached for a few episodes, so group batches by `ep_id` when memory is expensive.
- **Zero-length calls are dropped** (a `move_to` already within tolerance takes no steps). EOP is computed after
  dropping.
- `PROGRAMS` / `MODES` are the raw-trace vocabularies whose ids are written into trace files. Only ever append to them.
- Old samples files (baked `features`) are rejected; rebuild them from the raw trace.

### VLA-REPLICA memory / counting tasks

The three memory tasks from VLA-REPLICA (Table C.1, variants 51-80), in the same Sawyer + table
setup as the NTP stacking task:

| Variants | Task                                                                              | ID (training)                     | OOD                       |
| -------- | --------------------------------------------------------------------------------- | --------------------------------- | ------------------------- |
| 51-60    | Pour *n* shakes of pepper into the plate, then put the pepper left of the plate | 1-3 shakes, red plate             | 4-5 shakes, blue plate    |
| 61-70    | Lift the *color* bowl *n* times                                               | green/red/blue bowl, 1 or 3 lifts | 2 or 4 lifts, yellow bowl |
| 71-80    | Press the button *n* times                                                      | 1 or 3 presses                    | 2, 4 or 5 presses         |

Every task also requires the arm to return home. The env counts presses, lifts and shakes itself;
the counts are never observations, so a policy has to remember them.

```bash
cd datasets
uv run python collect_memory.py --variants 77 --render                    # watch "press the button 4 times"
uv run python collect_memory.py --task press_button --demos 50 --out button_train.h5
uv run python collect_memory.py --task lift_bowl    --demos 50 --out bowl_train.h5
uv run python collect_memory.py --task pour_pepper  --demos 50 --out pepper_train.h5
uv run python collect_memory.py --variants 76-80 --out button_ood.h5     # one demo per OOD variant
```

Add `--images` to record 128x128 `agentview` frames. Run without a display by prefixing `MUJOCO_GL=egl`.
Output uses the same HDF5 trace format as `collect.py`, plus per-episode `task`, `n`, `color`,
`count`, `instruction` and `variant` attributes.

**Simplifications vs. the real benchmark:** bowls are graspable 4 cm cylinders; a pepper "shake"
is the shaker dipping toward the plate and rising again (no particles); the button is a sprung cap
on a slide joint. "Left of the plate" is +y, the robot's left.
