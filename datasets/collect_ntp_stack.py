"""
collect_ntp_stack.py: generate NTP block-stacking demos from stack_2000.json.

  python collect_ntp_stack.py --tasks stack_2000.json --split train --out stack_train.h5
  python collect_ntp_stack.py --tasks stack_2000.json --split test  --out stack_test.h5 --max-tasks 50

Then:  python -c "from ntp_samples import build_samples_h5; print(build_samples_h5('stack_train.h5'))"

Images are OFF by default: ~1000 steps/episode x 128x128x3 is ~49 MB/episode raw.
Pass --images only if you need frames (e.g. for the EvoMem-style delta tokens).
"""
import argparse
import json
import os
import numpy as np
import h5py

from collect import TracedPrimitives, expert_stack, save_episode
from ntp_stack_env import NTPStackEnv
from ntp_stack_tasks import load_task_file, make_split, task_to_expert_spec, is_on_top

TABLE_Z = 0.8
# Transit height is DYNAMIC: tallest other cube centre + SAFE_CLEARANCE, floored at SAFE_Z.
# A fixed height can't work for 8 cubes: a 7-cube tower's top cube centre is at TABLE_Z + 0.325
# (~1.125), above the old fixed SAFE_Z of 1.08, so the arm drove straight into tall towers.
# Clearance 0.09 => carried cube bottom is ~4 cm above the tallest tower top.
SAFE_Z = TABLE_Z + 0.15
SAFE_CLEARANCE = 0.09
STACK_DZ = 0.053  # Held-cube center above the target cube's center (0.05 + 3 mm)


def make_env(task_file, use_images, img_size=128, cameras=("agentview",), min_sep=0.10):
    from robosuite_compat import suite
    ctrl = suite.load_composite_controller_config(controller="BASIC")
    return NTPStackEnv(task_file=task_file, min_sep=min_sep, robots="Sawyer", controller_configs=ctrl,
                       has_renderer=False, has_offscreen_renderer=use_images,
                       use_camera_obs=use_images, camera_names=list(cameras),
                       camera_heights=img_size, camera_widths=img_size,
                       control_freq=20, horizon=100_000, ignore_done=True)


def main():
    import logging
    logging.getLogger("robosuite_logs").setLevel(logging.ERROR)  # hide the per-reset warnings
    
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True, help="path to stack_2000.json")
    ap.add_argument("--split", default="train", choices=["train", "test"])
    ap.add_argument("--split-file", default="stack_split.json")
    ap.add_argument("--n-train", type=int, default=1000)
    ap.add_argument("--demos-per-task", type=int, default=1)
    ap.add_argument("--max-tasks", type=int, default=None)
    ap.add_argument("--min-sep", type=float, default=0.10,
                    help="min cube-centre spacing; raise (e.g. 0.12) if fingers clip neighbours")
    ap.add_argument("--verbose", action="store_true", help="print every failed attempt")
    ap.add_argument("--images", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed0", type=int, default=0)
    args = ap.parse_args()

    spec = load_task_file(args.tasks)
    if os.path.exists(args.split_file):  # Reuse so the whole team shares one split
        split = json.load(open(args.split_file))
    else:
        split = make_split(spec, n_train=args.n_train, seed=0)
        json.dump(split, open(args.split_file, "w"))
        print(f"wrote {args.split_file}")
    ids = split[args.split][: args.max_tasks]

    env = make_env(args.tasks, args.images, min_sep=args.min_sep)
    p = TracedPrimitives(env, obj_keys=env.cube_names, save_images=args.images,
                         safe_z=SAFE_Z, safe_clearance=SAFE_CLEARANCE,
                         mode_offsets={"stack": STACK_DZ})

    kept, tried, seed = 0, 0, args.seed0
    fail_by_len = {}
    fail_at = {}          # (n_goals, index of first failed goal) -> count; "final" = all placed, last check failed
    state = {}

    def check(top, bottom):
        pos = env.cube_positions()
        ok = is_on_top(pos[top], pos[bottom], cube=2 * env.cube_half)
        if not ok:
            state["failed"] = (top, bottom)
        return ok
    with h5py.File(args.out, "w") as f:
        for tid in ids:
            task = env.tasks[tid]
            goals = task_to_expert_spec(task)
            got = 0
            while got < args.demos_per_task and seed < args.seed0 + 50 * len(ids) * args.demos_per_task:
                np.random.seed(seed)
                env.set_task(task)
                p.reset()
                state.clear()
                expert_stack(p, goals, check=check)
                p.finalize()
                ok = bool(env._check_success())
                tried += 1
                fail_by_len.setdefault(len(goals), [0, 0])[1] += 1
                print(f"seed {seed}: success={ok} steps={p.n_steps} timeouts={p.timeouts}", flush=True)
                if ok:
                    save_episode(f, kept, p, dict(task_id=tid, goals=goals), seed, ok)
                    g = f[f"ep_{kept:05d}"]
                    g.attrs.update(task_id=tid, split=args.split, n_goals=len(goals))
                    fail_by_len[len(goals)][0] += 1
                    kept += 1
                    got += 1
                else:
                    gi = goals.index(state["failed"]) if "failed" in state else "final"
                    fail_at[(len(goals), gi)] = fail_at.get((len(goals), gi), 0) + 1
                    if args.verbose:
                        print(f"  FAIL {tid}: {len(goals)} goals, first bad goal idx={gi}, "
                              f"move timeouts={p.timeouts}")
                seed += 1
            if got and kept % 20 == 0:
                print(f"  {kept} demos kept / {tried} attempts")
    print(f"kept {kept} / {tried} attempts ({kept / max(tried, 1):.0%} expert success)")
    for n, (ok, tot) in sorted(fail_by_len.items()):
        print(f"  {n} goals: {ok}/{tot} succeeded")
    print("failures by (n_goals, first failed goal idx):", dict(sorted(fail_at.items(), key=str)))


if __name__ == "__main__":
    main()
