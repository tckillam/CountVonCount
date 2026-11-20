import json

import h5py
import numpy as np

from ntp.data import load_h5_episodes, object_state_frames
from tests.toy_world import ToyBlocks


def test_load_collect_format(tmp_path):
    """Write a file the way datasets/collect.py:save_episode does and read it back."""
    w = ToyBlocks(3, np.random.default_rng(0))
    w.expert([("cube_1", "cube_0")])
    T = len(w.frames)
    obj = np.random.rand(T, 3, 3).astype(np.float32)
    eef, grip = np.random.rand(T, 3), np.sign(np.random.randn(T))
    path = tmp_path / "demos.h5"
    with h5py.File(path, "w") as f:
        g = f.create_group("ep_00000")
        g.attrs.update(success=True, obj_keys=",".join(w.names), task_id="stack_1")
        g["obj_pos"], g["eef_pos"], g["grip"] = obj, eef, grip
        ev = g.create_group("events")
        ev["name"] = np.array([e["name"] for e in w.events], dtype="S")
        ev["args"] = np.array([json.dumps(e["args"]) for e in w.events], dtype="S")
        for k in ("parent", "start", "end"):
            ev[k] = np.array([e[k] for e in w.events])
        ev["depth"] = np.zeros(len(w.events), int)
        f.create_group("ep_00001").attrs.update(success=False)   # failures are skipped

    episodes, names = load_h5_episodes(str(path))
    assert names == w.names and len(episodes) == 1
    ep = episodes[0]
    assert ep.task_id == "stack_1"
    assert np.allclose(ep.frames, object_state_frames(obj, eef, grip))
    assert [e.name for e in ep.events] == [e["name"] for e in w.events]
    assert ep.events[ep.root].name == "block_stacking"


def test_absent_slots_are_zeroed(tmp_path):
    """Padded slots (obj_valid False) and all-zero slots (counting-task format) get a zero offset."""
    w = ToyBlocks(3, np.random.default_rng(0))
    w.expert([("cube_1", "cube_0")])
    T = len(w.frames)
    obj = np.random.rand(T, 3, 3).astype(np.float32) + 0.5
    eef, grip = np.random.rand(T, 3), -np.ones(T)
    path = tmp_path / "demos.h5"
    with h5py.File(path, "w") as f:
        for i, valid in enumerate([np.array([True, False, True]), None]):
            g = f.create_group(f"ep_{i:05d}")
            g.attrs.update(success=True, obj_keys=",".join(w.names))
            o = obj.copy()
            if valid is None:
                o[:, 1] = 0               # older format: absent slot reports (0, 0, 0)
            else:
                g["obj_valid"] = np.broadcast_to(valid, (T, 3))
            g["obj_pos"], g["eef_pos"], g["grip"] = o, eef, grip
            ev = g.create_group("events")
            ev["name"] = np.array([e["name"] for e in w.events], dtype="S")
            ev["args"] = np.array([json.dumps(e["args"]) for e in w.events], dtype="S")
            for k in ("parent", "start", "end"):
                ev[k] = np.array([e[k] for e in w.events])
    episodes, _ = load_h5_episodes(str(path))
    for ep in episodes:
        assert np.allclose(ep.frames[:, 3:6], 0)                                  # slot 1 offset
        assert np.allclose(ep.frames[:, 0:3], obj[:, 0] - eef)                    # slot 0 untouched
