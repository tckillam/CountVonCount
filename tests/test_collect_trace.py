"""Trace invariants the NTP loader relies on, checked on a real (headless MuJoCo) clean-up episode."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "datasets"))


def test_trace_grip_state_and_no_redundant_release():
    os.environ.setdefault("MUJOCO_GL", "egl")
    from collect_ntp import ABOVE_TOL, SAFE_CLEARANCE, SAFE_Z, NTPPrimitives, make_env, run_expert

    env = make_env("cleanup", use_images=False)
    p = NTPPrimitives(env, obj_keys=env.slots, save_images=False, safe_z=SAFE_Z,
                      safe_clearance=SAFE_CLEARANCE, above_tol=ABOVE_TOL)
    np.random.seed(0)
    env.set_task("cleanup_009")             # 2 bowls, 0 forks: two picks, each with the gripper open
    p.reset()
    run_expert(p, "cleanup", list(env.goals))
    p.finalize()

    grip, action = np.asarray(p.log["grip"]), np.asarray(p.log["action"])
    assert grip[0] == -1 and np.array_equal(grip[1:], action[:-1, 6])   # state before the step
    for e in p.events:
        if e["name"] == "grip":
            assert grip[e["start"]] == -1 and grip[e["end"]] == 1    # decision not visible beforehand
        if e["name"] == "release":
            assert grip[e["start"]] == 1 and grip[e["end"]] == -1
    picks = [i for i, e in enumerate(p.events) if e["name"] == "pick"]
    assert len(picks) == 2
    for i in picks:                          # gripper was open: pick must not start with a no-op release
        kids = [e["name"] for e in p.events if e["parent"] == i]
        assert "release" not in kids, kids
