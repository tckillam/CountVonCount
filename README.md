# CountVonCount
 Extending NTP with EvoMem-VLA for Counting Tasks

## Simulation (robosuite / MuJoCo, Sawyer)

```bash
uv sync
uv run python datasets/env.py --render                  # 2-cube stack demo in the viewer
```

### VLA-REPLICA memory / counting tasks

The three memory tasks from VLA-REPLICA (Table C.1, variants 51-80), in the same Sawyer + table
setup as the NTP stacking task:

| Variants | Task | ID (training) | OOD |
| --- | --- | --- | --- |
| 51-60 | Pour *n* shakes of pepper into the plate, then put the pepper left of the plate | 1-3 shakes, red plate | 4-5 shakes, blue plate |
| 61-70 | Lift the *color* bowl *n* times | green/red/blue bowl, 1 or 3 lifts | 2 or 4 lifts, yellow bowl |
| 71-80 | Press the button *n* times | 1 or 3 presses | 2, 4 or 5 presses |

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
