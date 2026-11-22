"""verify_replay.py: determinism spot-check for collected raw traces.

Replays stored episodes from their logged (seed, task_id, actions) in a freshly seeded env and
compares every logged obj_pos row against the trace — the same single-episode replay property the
team relies on to regenerate datasets without sharing raw files (docs/dataset_generation.md).

Usage: python tools/verify_replay.py <trace.h5> [n_episodes]
Run from anywhere; imports resolve relative to the repo's datasets/ directory.
"""
import os
import sys

import h5py
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "datasets"))

from robosuite_compat import suite  # noqa: E402
from ntp_env import NTPEnv  # noqa: E402


def make_env(kind, task_file=None, img_size=512):
    ctrl = suite.load_composite_controller_config(controller="BASIC")
    return NTPEnv(kind=kind, task_file=task_file, min_sep=None, robots="Sawyer",
                  controller_configs=ctrl, has_renderer=False, has_offscreen_renderer=False,
                  use_camera_obs=False, camera_names=["agentview"], camera_heights=img_size,
                  camera_widths=img_size, control_freq=20, horizon=100_000, ignore_done=True)


def main():
    path, n_ep = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2
    kind = str(h5py.File(path, "r").attrs["task_kind"])   # noqa: F841 (replay is kind-agnostic)
    with h5py.File(path) as f:
        for name in sorted(f.keys())[:n_ep]:
            g = f[name]
            seed, tid = int(g.attrs["seed"]), str(g.attrs["task_id"])
            actions = g["action"][()]                     # (T+1, 7); the last row is the finalize marker
            stored = g["obj_pos"][()]                     # (T+1, N, 3), padded to n_slots
            # pads are appended by pad_slots at save time; the env itself only has the real objects
            obj_keys = [k for k in str(g.attrs["obj_keys"]).split(",") if not k.startswith("pad")]
            stored = stored[:, :len(obj_keys)]

            env = make_env(g.attrs.get("task_kind", "stacking") if hasattr(g.attrs, "get") else "stacking")
            np.random.seed(seed)
            env.set_task(tid)
            obs = env.reset()                             # collector order: seed -> set_task -> reset
            worst, t_worst = 0.0, -1
            pos0 = np.stack([obs[f"{k}_pos"] for k in obj_keys])
            d0 = np.abs(pos0 - stored[0]).max()
            for t, a in enumerate(actions[:-1]):          # the finalize zero-action is never applied
                obs, _, _, _ = env.step(a)
                pos = np.stack([obs[f"{k}_pos"] for k in obj_keys])
                d = np.abs(pos - stored[t + 1]).max()
                if d > worst:
                    worst, t_worst = d, t + 1
            status = "MATCH" if max(d0, worst) < 1e-4 else "MISMATCH"
            print(f"{name}: seed {seed} task {tid} T={len(actions) - 1}  reset d={d0:.2e}  "
                  f"max step d={worst:.2e} @t={t_worst}  -> {status}")
            env.close()


if __name__ == "__main__":
    main()
