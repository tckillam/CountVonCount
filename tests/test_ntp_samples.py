"""Tests for the raw-trace -> index-card pipeline (datasets/ntp_samples.py, ntp_stack_tasks.py).
Uses a small hand-built raw trace, so no simulator is needed."""
import json
import os
import sys

import h5py
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "datasets"))

from ntp_samples import (CARD_KEYS, IGNORE, MODES, NTP_MODES, NTP_PROGRAMS, PROG_ID, PROGRAMS,  # noqa: E402
                         SCOPE, CountVonCountSamples, NTPSamples, build_samples_h5, collate_pad, ntp_frames)
from ntp_stack_tasks import pad_slots, slot_names  # noqa: E402

T = 10          # n_steps; per-step arrays have T + 1 rows
N_REAL, N_SLOTS = 2, 3
# (name, parent, start, end, args); event 4 is a zero-length move_to (already within tolerance)
EVENTS = [
    ("block_stacking", -1, 0, 10, {"spec": [["a", "b"]]}),
    ("pick_and_place", 0, 0, 10, {"obj": "a", "dest": "b"}),
    ("pick", 1, 0, 5, {"obj": "a"}),
    ("move_to", 2, 0, 3, {"obj": "a", "mode": "above"}),
    ("move_to", 2, 3, 3, {"obj": "a", "mode": "at"}),
    ("grip", 2, 3, 5, {}),
    ("place", 1, 5, 10, {"dest": "b"}),
    ("move_to", 6, 5, 8, {"obj": "b", "mode": "stack"}),
    ("release", 6, 8, 10, {}),
]


def _depth(i):
    d = 0
    while EVENTS[i][1] >= 0:
        i, d = EVENTS[i][1], d + 1
    return d


def write_trace(path, rng):
    obj, valid = pad_slots(rng.normal(size=(T + 1, N_REAL, 3)), N_SLOTS)
    eef = rng.normal(size=(T + 1, 3)).astype(np.float32)
    grip = np.where(np.arange(T + 1) >= 3, 1.0, -1.0).astype(np.float32)
    with h5py.File(path, "w") as f:
        f.attrs.update(format="raw_trace_v1", programs=json.dumps(PROGRAMS), modes=json.dumps(MODES))
        g = f.create_group("ep_00000")
        g.attrs.update(success=True, n_steps=T, obj_keys=",".join(slot_names(["a", "b"], N_SLOTS)),
                       task_id="stack_0", split="train")
        g["obj_pos"], g["obj_valid"], g["eef_pos"], g["grip"] = obj, valid, eef, grip
        g["image"] = np.arange(T + 1, dtype=np.uint8)[:, None, None, None] * np.ones((1, 4, 4, 3), np.uint8)
        ev = g.create_group("events")
        ev["name"] = np.array([e[0] for e in EVENTS], dtype="S")
        ev["args"] = np.array([json.dumps(e[4]) for e in EVENTS], dtype="S")
        ev["parent"] = np.array([e[1] for e in EVENTS])
        ev["depth"] = np.array([_depth(i) for i in range(len(EVENTS))])
        ev["start"] = np.array([e[2] for e in EVENTS])
        ev["end"] = np.array([e[3] for e in EVENTS])
        ev["ok"] = np.ones(len(EVENTS), bool)
        ev["prog_id"] = np.array([PROG_ID[e[0]] for e in EVENTS])
    return obj, valid, eef, grip


@pytest.fixture
def trace(tmp_path):
    path = str(tmp_path / "trace.h5")
    arrays = write_trace(path, np.random.default_rng(0))
    summary = build_samples_h5(path)
    return path, summary, arrays


def card_of(ds, event_out):
    return int(np.flatnonzero(ds.d["event_out"] == event_out)[0])


class CallCounter:
    """Minimal Memory (ntp.memory protocol): counts API calls."""
    shape = (1,)

    def reset(self, first_frame):
        self.n, self.first_shape = 0, np.shape(first_frame)

    def update(self, frames, api, args):
        assert len(frames) >= 1
        self.n += 1

    def read(self):
        return np.array([self.n], np.float32)


def test_pad_slots():
    pos, valid = pad_slots(np.ones((4, 2, 3)), 5)
    assert pos.shape == (4, 5, 3) and pos.dtype == np.float32 and valid.dtype == bool
    assert valid[:, :2].all() and not valid[:, 2:].any() and not pos[:, 2:].any()
    assert slot_names(["x", "y"], 4) == ["x", "y", "pad2", "pad3"]
    with pytest.raises(ValueError):
        pad_slots(np.ones((1, 6, 3)), 5)


def test_cards_are_index_only(trace):
    path, summary, _ = trace
    assert summary["samples"] == 7            # 8 child calls, minus the zero-length move_to
    with h5py.File(summary["out"]) as o:
        floats = [k for k in o if o[k].dtype.kind == "f"]
        assert floats == [], f"samples file must not bake features: {floats}"
        assert set(CARD_KEYS) <= set(o)


def test_card_fields(trace):
    _, summary, _ = trace
    ds = NTPSamples(summary["out"])
    d = ds.d
    i = card_of(ds, 5)                        # grip, child of pick
    assert PROGRAMS[d["prog_in"][i]] == "pick" and PROGRAMS[d["prog_out"][i]] == "grip"
    assert d["eop"][i] == 1                   # last child once the zero-length move_to is dropped
    assert (d["spec_start"][i], d["spec_end"][i], d["state_t"][i]) == (0, 5, 3)
    assert (d["scope_start"][i], d["scope_end"][i], d["is_api"][i]) == (3, 5, 1)
    j = card_of(ds, 7)                        # move_to(b, stack)
    assert d["arg_obj"][j] == 1 and MODES[d["arg_mode"][j]] == "stack"
    assert 4 not in d["event_out"]


def test_ntp_view(trace):
    _, summary, (obj, valid, eef, grip) = trace
    ds = NTPSamples(summary["out"])
    F = ntp_frames(obj, valid, eef, grip)
    assert F.shape == (T + 1, 3 * N_SLOTS + 4)
    assert not F[:, 3 * N_REAL:3 * N_SLOTS].any()          # padded slot is zero, not -eef
    np.testing.assert_allclose(F[:, 3 * N_SLOTS:3 * N_SLOTS + 3], eef)

    it = ds[card_of(ds, 6)]                                 # place, child of pick_and_place
    assert it["spec"].shape == (T + 1, 3 * N_SLOTS + 4)     # inclusive window [0, 10]
    np.testing.assert_allclose(it["state"], F[5])
    assert NTP_PROGRAMS[it["prog_in"]] == "pick_and_place" and NTP_PROGRAMS[it["prog_out"]] == "place"
    assert it["has_scope"] and (it["scope_start"], it["scope_end"]) == (5, 10)
    assert it["scope_labels"][5] == SCOPE["start"] and it["scope_labels"][10] == SCOPE["end"]

    api = ds[card_of(ds, 7)]
    assert not api["has_scope"] and (api["scope_labels"] == IGNORE).all()
    assert NTP_MODES[api["arg_mode"]] == "stack" and api["arg_obj"] == 1


def test_spec_stride(trace):
    _, summary, _ = trace
    it = NTPSamples(summary["out"], spec_stride=3)[card_of(NTPSamples(summary["out"]), 6)]
    assert len(it["spec"]) == 5                             # frames 0, 3, 6, 9, 10
    assert (it["scope_start"], it["scope_end"]) == (1, 4)   # raw [5, 10] -> covering strided window


def test_countvoncount_view(trace):
    _, summary, (obj, valid, eef, grip) = trace
    ds = CountVonCountSamples(summary["out"], memory_factory=CallCounter, with_image=True)
    it = ds[card_of(ds, 8)]                                  # release at t=8
    np.testing.assert_allclose(it["state_obj"], obj[8])
    assert it["state_valid"].tolist() == [True, True, False] and it["spec_obj"].shape == (6, N_SLOTS, 3)
    np.testing.assert_allclose(it["state_robot"], np.r_[eef[8], grip[8]])
    assert [PROGRAMS[p] for p in it["prog_history"]] == ["move_to", "grip", "pick", "move_to"]
    assert it["context"].tolist() == [4.0]                  # APIs with end <= 8 (zero-length one included)
    assert it["image"].shape == (4, 4, 3) and it["image"][0, 0, 0] == 8

    no_mem = CountVonCountSamples(summary["out"])
    assert no_mem[0]["context"].shape == (0,)


def test_collate(trace):
    _, summary, _ = trace
    for ds in (NTPSamples(summary["out"]), CountVonCountSamples(summary["out"], memory_factory=CallCounter)):
        b = collate_pad([ds[i] for i in range(len(ds))])
        assert b["spec_mask"].shape == b["scope_labels"].shape
        assert (b["scope_labels"][~b["spec_mask"]] == IGNORE).all()
        assert b["prog_out"].shape == (len(ds),)
    assert b["prog_history"].shape[0] == len(ds) and b["context"].shape == (len(ds), 1)


def test_rejects_old_samples_file(tmp_path):
    p = str(tmp_path / "old_samples.h5")
    with h5py.File(p, "w") as o:
        o["features"] = np.zeros((2, 25), np.float32)
    with pytest.raises(ValueError, match="index-card"):
        NTPSamples(p)
