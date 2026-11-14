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
from datasets.ntp_stack_env import NTPStackEnv
from datasets.ntp_stack_tasks import load_task_file, make_split, task_to_expert_spec

TABLE_Z = 0.8
SAFE_Z = TABLE_Z + 0.28  # TUNE: carried cube bottom must clear a 4-cube tower (0.20 m)
STACK_DZ = 0.053  # Held-cube center above the target cube's center (0.05 + 3 mm)


def make_env(task_file, use_images, img_size=128, cameras=("agentview",)):
    import robosuite as suite
    ctrl = suite.load_composite_controller_config(controller="BASIC")
    return NTPStackEnv(task_file=task_file, robots="Sawyer", controller_configs=ctrl,
                       has_renderer=False, has_offscreen_renderer=use_images,
                       use_camera_obs=use_images, camera_names=list(cameras),
                       camera_heights=img_size, camera_widths=img_size,
                       control_freq=20, horizon=100_000, ignore_done=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True, help="path to stack_2000.json")
    ap.add_argument("--split", default="train", choices=["train", "test"])
    ap.add_argument("--split-file", default="stack_split.json")
    ap.add_argument("--n-train", type=int, default=1000)
    ap.add_argument("--demos-per-task", type=int, default=1)
    ap.add_argument("--max-tasks", type=int, default=None)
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

    env = make_env(args.tasks, args.images)
    p = TracedPrimitives(env, obj_keys=env.cube_names, save_images=args.images,
                         safe_z=SAFE_Z, mode_offsets={"stack": STACK_DZ})

    kept, tried, seed = 0, 0, args.seed0
    fail_by_len = {}
    with h5py.File(args.out, "w") as f:
        for tid in ids:
            task = env.tasks[tid]
            goals = task_to_expert_spec(task)
            got = 0
            while got < args.demos_per_task and seed < args.seed0 + 50 * len(ids) * args.demos_per_task:
                np.random.seed(seed)
                env.set_task(task)
                p.reset()
                expert_stack(p, goals)
                p.finalize()
                ok = bool(env._check_success())
                tried += 1
                fail_by_len.setdefault(len(goals), [0, 0])[1] += 1
                if ok:
                    save_episode(f, kept, p, dict(task_id=tid, goals=goals), seed, ok)
                    g = f[f"ep_{kept:05d}"]
                    g.attrs.update(task_id=tid, split=args.split, n_goals=len(goals))
                    fail_by_len[len(goals)][0] += 1
                    kept += 1
                    got += 1
                seed += 1
            if got and kept % 20 == 0:
                print(f"  {kept} demos kept / {tried} attempts")
    print(f"kept {kept} / {tried} attempts ({kept / max(tried, 1):.0%} expert success)")
    for n, (ok, tot) in sorted(fail_by_len.items()):
        print(f"  {n} goals: {ok}/{tot} succeeded")


if __name__ == "__main__":
    main()
