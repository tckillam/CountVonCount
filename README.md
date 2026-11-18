# CountVonCount

 Extending NTP with EvoMem-VLA for Counting Tasks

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

### NTP block stacking (8 cubes)

The NTP block-stacking task: 8 cubes, goal towers from `stack_2000.json`, scripted expert with a
hierarchical program trace (`block_stacking > pick_and_place > pick / place > move_to / grip / release`).
Success = every `end_constraint` (`src` on top of `target`) holds.

```bash
cd datasets
uv run python collect_ntp_stack.py --tasks stack_2000.json --split train --out stack_train.h5
uv run python collect_ntp_stack.py --tasks stack_2000.json --split test  --out stack_test.h5 --max-tasks 50
```

- The train/test split of task ids is seeded and written to `stack_split.json` the first time you run
  the collector; it is reused afterwards so everyone shares one split (default 1000 train, rest test).
  Delete the file only if you want a new split.
- Images are off by default (about 49 MB per episode raw). Add `--images` for 128x128 `agentview` frames.
- Useful flags: `--demos-per-task`, `--max-tasks`, `--min-sep` (minimum cube spacing, default 0.10),
  `--verbose` (print each failed attempt). The run ends with expert success per number of goals and a
  `failures by (n_goals, first failed goal idx)` summary.

How the expert stays reliable on tall towers (`collect.py`, `TracedPrimitives`):

- **Dynamic safe height.** `move_to(obj, "safe")` goes to `max(SAFE_Z, tallest other cube + SAFE_CLEARANCE)`,
  so transit always clears the tallest tower currently on the table (a fixed height cannot work for 8 cubes).
- **Grasp-offset compensation.** After lifting, the cube's offset from the end effector is measured and the
  *cube* (not the fingertips) is aligned over the target for transit and the stack descent.
- **Goal ordering.** `task_to_expert_spec` runs a stable topological sort (`order_goals`) so a cube is never
  picked after something has been placed on it. A bottom-up file comes back unchanged.
- **Early abort.** After each `pick_and_place` the placement is verified; a failed episode stops immediately
  and is not saved.

### HDF5 trace format

All collectors (`collect.py`, `collect_ntp_stack.py`, `collect_memory.py`) write one group `ep_XXXXX` per
successful episode:

| Key                                                   | Contents                                                                                  |
| ----------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| `action`, `eef_pos`, `grip`, `obj_pos`, `prog_id`      | Per-step logs, length `n_steps + 1` (the last row is the terminal obs with a zero action) |
| `image`                                               | `agentview` RGB, only with `--images`                                                     |
| `events/{name,args,parent,depth,start,end}`           | The program call tree in call order; `start`/`end` index the step arrays (`end` exclusive) |
| attrs                                                 | `seed`, `success`, `spec`, `n_steps`, `obj_keys`, `move_timeouts`, plus task attrs         |

`obj_pos` is `(steps, N, 3)` in the world frame, ordered as `obj_keys`. Stacking logs the 8 cubes. Counting
tasks log fixed object slots (target object first, then distractor slots); absent slots report (0, 0, 0).

Leaf APIs are `move_to(obj, mode)`, `grip`, `release` (and `home` for the counting tasks). Modes:
`above`, `at`, `stack`, `safe` (stacking); `press`, `up`, `over`, `shake`, `left_above`, `left_at` (counting).

### Building NTP training samples

`ntp_samples.py` turns a trace file into one sample per program call, as in Fig. 3 of the NTP paper:

```bash
cd datasets
uv run python ntp_samples.py stack_train.h5      # writes stack_train_samples.h5 and prints a summary
```

```python
from ntp_samples import NTPSamples, collate_pad
ds = NTPSamples("stack_train_samples.h5")
loader = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=True, collate_fn=collate_pad)  # numpy -> torch.from_numpy
```

Each sample contains:

- `spec`: the parent program's demo slice (per-step features), steps `[spec_start, spec_end)`
- `state`: features at the step where the child call starts
- `prog_in` / `prog_out`: parent and child program ids (`PROGRAMS` in `ntp_samples.py`)
- `arg_obj`, `arg_mode`: `move_to` arguments (index into `obj_keys`, index into `MODES`); -1 otherwise
- `eop`: true on the parent's last child
- `scope_start`, `scope_end` (+ per-step `scope_labels`): the child's first/last step relative to the slice,
  i.e. the Start / End / Inside / Outside targets

Conventions to be aware of:

- **Features are gripper-relative:** `[obj_pos_i - eef_pos for each slot (3N), grip command (1)]`, so width
  `3N + 1` (25 for 8 cubes). Absolute `eef_pos` is stored separately in the samples file.
- **Zero-length calls are dropped** (a `move_to` already within tolerance takes no steps and has no frames to
  point at). EOP is computed after dropping.
- A one-step child has Start == End; `scope_labels` marks it as Start only.
- One task kind per file. To mix stacking and counting data, build each with the same `pad_objs=N` so the
  feature widths match; the program and mode vocabularies already cover both.
- The samples file is state-only. For the EvoMem extension regenerate demos with `--images`; the source demo
  path is stored in the samples file's `demo_path` attribute, so frames can be looked up by episode and step.
- `ntp_samples.py` also lists programs and modes for tasks that are not in this repo yet; the extra ids are
  unused.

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
