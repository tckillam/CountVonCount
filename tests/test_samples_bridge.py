"""Bridge tests: the datasets/ntp_samples.py replay path must drive ntp memories exactly like
ntp/data.py does (todo item 3 — memory <-> raw_trace_v1 adaptation).

Uses the same hand-built raw trace as test_ntp_samples.py, so no simulator is needed."""
import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "datasets"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ntp_samples import (APIS, PROG_ID, CountVonCountSamples, RawTrace,  # noqa: E402
                         build_samples_h5, replay_memory)
from ntp.data import _replay_memory, load_h5_episodes  # noqa: E402
from ntp.evomem import (DELTA_SLOTS, HISTORY_SLOTS, RAW_WIDTH, VALID_COL,  # noqa: E402
                        StateEvolutionMemory)

from tests.test_ntp_samples import T, N_SLOTS, card_of, write_trace  # noqa: E402


def stub_delta(u, v):
    """Deterministic stand-in for the frozen DINOv3+DeltaTok encoder (same as test_evomem)."""
    u, v = np.asarray(u, np.float32).reshape(-1), np.asarray(v, np.float32).reshape(-1)
    return np.pad(v[:768] - u[:768], (0, 768 - len(v[:768])))


def evomem():
    return StateEvolutionMemory(n_objects=N_SLOTS, delta_fn=stub_delta, program_ids=PROG_ID)


def _fused_rows(e):
    """The fused state rows CountVonCountSamples feeds in image mode (its _state_rows)."""
    T1 = len(e["obj_pos"])
    return np.concatenate([(e["obj_pos"] * e["obj_valid"][..., None]).reshape(T1, -1),
                           e["obj_valid"].astype(np.float32), e["eef_pos"], e["grip"][:, None]], axis=1)


class _Snap:
    """Minimal _replay_memory sample: only state_t is read, context is written."""

    def __init__(self, t):
        self.state_t, self.context = t, None


def test_replay_matches_data_loader(tmp_path):
    """datasets.replay_memory (v2 path) and ntp.data._replay_memory produce byte-identical
    memory states when driven with the same call predicate (leaf APIs = primitives)."""
    path = str(tmp_path / "trace.h5")
    write_trace(path, np.random.default_rng(0))
    tr = RawTrace(path)
    e = tr.episode("ep_00000")
    ts = [0, 2, 3, 5, 8, T]

    # side A: the samples view — image mode (frames + fused state rows)
    out_a = replay_memory(evomem(), tr.images("ep_00000"), e["events"], ts, states=_fused_rows(e))
    # side A': state mode — fused rows only, must agree with the image-mode driving
    out_a2 = replay_memory(evomem(), _fused_rows(e), e["events"], ts)

    # side B: my training path — load_h5_episodes + _replay_memory with the same predicate
    episodes, _ = load_h5_episodes(path)
    ep = episodes[0]
    apis_only = SimpleNamespace(is_primitive=lambda name: name in APIS)
    samples = [_Snap(t) for t in ts]
    _replay_memory(ep, apis_only, samples, evomem())

    for s, t in zip(samples, ts):
        np.testing.assert_array_equal(s.context, out_a[t])       # image mode == data loader
    # state mode has no images, so its delta rows are invalid — everywhere else it must agree
    non_delta = [i for i in range(N_SLOTS) if i not in DELTA_SLOTS]
    for t in ts:
        np.testing.assert_array_equal(out_a2[t][non_delta], out_a[t][non_delta])


def test_bridge_context_contents(tmp_path):
    """Through the samples view, the memory's state slots carry the fused rows' positions and
    the history slots record every call finished by state_t with the trace's ok flags."""
    path = str(tmp_path / "trace.h5")
    write_trace(path, np.random.default_rng(0))
    summary = build_samples_h5(path)
    ds = CountVonCountSamples(summary["out"], memory_factory=evomem, with_image=True)
    it = ds[card_of(ds, 8)]                      # release card: state_t = 8
    assert it["context"].shape == (33, RAW_WIDTH)            # 33 memory slots x (768 + valid)
    ctx = it["context"]
    # every non-zero-step call finished by t=8 is in the history (v2 records composites too;
    # zero-step primitives are skipped like ntp.data.drop_noop_calls):
    # move_to, move_to, pick, grip, move_to = 5 recorded - the zero-length move_to is a noop
    assert ctx[HISTORY_SLOTS, VALID_COL].sum() == 4.0
    assert ctx[0, VALID_COL] == 1.0                          # cover row: state(s0) is valid
    # image mode must NOT starve the state rows: s(t) (slot 6) valid with real positions
    assert ctx[6, VALID_COL] == 1.0 and np.abs(ctx[6, :9]).sum() > 0


def test_null_and_v1_memories_still_work(tmp_path):
    """NullMemory (v2, no frames) and a v1-style counter both drive through the view."""
    path = str(tmp_path / "trace.h5")
    write_trace(path, np.random.default_rng(0))
    summary = build_samples_h5(path)
    from ntp.memory import NullMemory

    ds = CountVonCountSamples(summary["out"], memory_factory=NullMemory)
    assert ds[0]["context"].shape == (0,)

    class V1Counter:                             # legacy protocol: reset/update/read only
        shape = (1,)

        def reset(self, first_frame):
            self.n = 0

        def update(self, frames, api, args):
            self.n += 1

        def read(self):
            return np.array([self.n], np.float32)

    ds1 = CountVonCountSamples(summary["out"], memory_factory=V1Counter)
    # grip card (state_t = 3): the two move_to APIs finished by then (zero-length one included)
    assert ds1[card_of(ds1, 5)]["context"].tolist() == [2.0]
