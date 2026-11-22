"""Sim rollout adapter (ntp/rollout.py): replaying an expert demo's API calls through SimRobot must reproduce
the demo, i.e. the adapter re-derives the expert's per-call settings and held-object bookkeeping correctly."""
import json

import numpy as np
import pytest

pytest.importorskip("robosuite")

from ntp import rollout as R  # noqa: E402

R._import_datasets()

PRIMS = ("move_to", "grip", "release", "home")


def _replay_matches(kind, spec, seed, run_expert):
    env, p = R.make_sim(kind, spec=spec if kind not in R.NTP_KINDS else None)
    try:
        R.reset_episode(env, p, kind, spec, seed)
        run_expert(env, p)
        assert env._check_success(), "expert itself failed; pick another seed"
        demo_frames = len(p.log["action"])
        calls = [(e["name"], e["args"]) for e in p.events if e["name"] in PRIMS]

        R.reset_episode(env, p, kind, spec, seed)
        robot = R.SimRobot(env, p, kind, n_objects=len(p.obj_keys))
        for api, args in calls:
            robot.call(api, args)
        assert env._check_success()
        assert len(p.log["action"]) == demo_frames      # same number of sim steps as the demo
        assert robot.invalid_calls == 0
    finally:
        env.close()


def test_replay_press_button():
    import collect_memory as M
    from memory_tasks import MemoryTask
    spec = MemoryTask("press_button", n=2).to_dict()
    _replay_matches("press_button", spec, 0, lambda env, p: M.expert_press_button(p, env.task))


@pytest.mark.slow
def test_replay_stacking():
    import collect_ntp as C
    split = json.load(open(R.DATASETS / "stack_split.json"))
    tid = split["test"][0]

    def expert(env, p):
        C.run_expert(p, "stacking", list(env.goals))

    env, _ = R.make_sim("stacking")
    np.random.seed(0)
    env.set_task(tid)
    spec = dict(task_id=tid, goals=[list(g) for g in env.goals])
    env.close()
    _replay_matches("stacking", spec, 0, expert)
