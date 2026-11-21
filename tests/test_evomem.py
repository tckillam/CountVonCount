"""Tests for the state-evolution memory (ntp/evomem.py) and its train/inference wiring."""
import numpy as np
import torch

from ntp.data import build_samples
from ntp.evomem import (ALBUM_DELTA_SLOTS, ALBUM_STATE_SLOTS, ANCHOR_DELTA_SLOTS,
                        ANCHOR_STATE_SLOTS, CONTEXT_DIM, DELTA_DIM, DELTA_SLOTS, HISTORY_SLOTS,
                        LAG, N_ANCHOR, N_HISTORY, N_KEYFRAMES, N_SLOTS, RAW_WIDTH, SLOT_VALUES,
                        VALID_COL, SlotProjection, StateEvolutionMemory, history_arg_ids)
from ntp.executor import NTPExecutor
from ntp.memory import NullMemory
from ntp.model import NTP, NTPConfig, ObjectStateEncoder
from ntp.programs import block_stacking_programs
from tests.toy_world import ToyBlocks

P = block_stacking_programs(["a", "b", "c", "d"])


def stub_delta(u, v):
    """Deterministic stand-in for the frozen DINOv3+DeltaTok encoder."""
    u, v = np.asarray(u, np.float32).reshape(-1), np.asarray(v, np.float32).reshape(-1)
    return np.pad(v[:DELTA_DIM] - u[:DELTA_DIM], (0, DELTA_DIM - len(v[:DELTA_DIM])))


def mem(n=2, delta_fn=None, program_ids=None, arg_fn=None):
    return StateEvolutionMemory(n_objects=n, delta_fn=delta_fn,
                                program_ids=program_ids if program_ids is not None else P.id,
                                arg_fn=arg_fn)


def test_layout_constants():
    assert N_SLOTS == 33 and SLOT_VALUES == 33 and CONTEXT_DIM == N_SLOTS * SLOT_VALUES == 1089
    assert RAW_WIDTH == DELTA_DIM + 1 and VALID_COL == DELTA_DIM
    assert len(ANCHOR_STATE_SLOTS) + len(ANCHOR_DELTA_SLOTS) == N_ANCHOR == 7
    assert len(ALBUM_DELTA_SLOTS) == len(ALBUM_STATE_SLOTS) == N_KEYFRAMES == 5
    assert len(HISTORY_SLOTS) == N_HISTORY == 16
    slots = sorted(ANCHOR_STATE_SLOTS + ANCHOR_DELTA_SLOTS + ALBUM_DELTA_SLOTS
                   + ALBUM_STATE_SLOTS + HISTORY_SLOTS)
    assert slots == list(range(N_SLOTS))            # every slot has exactly one role


def test_read_shape_and_empty():
    m = mem()
    assert m.shape == (N_SLOTS, RAW_WIDTH)
    assert m.read().shape == m.shape and m.read().dtype == np.float32
    assert not m.read().any()                        # nothing driven yet: every row invalid
    assert NullMemory().read().shape == (0,)         # plain NTP keeps its (0,) non-memory


def test_cover_and_rolling_states():
    m = mem(2)
    s = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], np.float32)
    m.reset(s)
    buf = m.read()
    for slot in ANCHOR_STATE_SLOTS:                  # s(0) = s(t) = s(t-L) = s(t-2L) = s(0)
        assert np.allclose(buf[slot, :6], s.reshape(-1)) and buf[slot, VALID_COL] == 1
    assert not buf[list(ANCHOR_DELTA_SLOTS)].any()   # no frames -> rolling deltas invalid
    for t in range(1, 4 * LAG):
        m.step(s + t)
    buf = m.read()
    last = 4 * LAG - 1
    assert np.allclose(buf[6, :6], (s + last).reshape(-1))             # s(t)
    assert np.allclose(buf[4, :6], (s + last - LAG).reshape(-1))      # s(t-L)
    assert np.allclose(buf[2, :6], (s + last - 2 * LAG).reshape(-1))   # s(t-2L)
    assert np.allclose(buf[0, :6], s.reshape(-1))                     # cover survives eviction


def test_rolling_deltas_use_lag():
    m = mem(delta_fn=stub_delta)
    s = np.zeros((2, 3), np.float32)
    m.reset(s, np.zeros(DELTA_DIM, np.float32))
    frames = [np.full(DELTA_DIM, t, np.float32) for t in range(1, 4 * LAG + 1)]
    for f in frames:
        m.step(s, f)
    buf = m.read()
    t = len(frames)                                  # current step
    pairs = {1: (t - 3 * LAG, t - 2 * LAG), 3: (t - 2 * LAG, t - LAG), 5: (t - LAG, t)}
    for slot, (u, v) in pairs.items():
        assert np.allclose(buf[slot, :DELTA_DIM], stub_delta(frames[u - 1], frames[v - 1]))
        assert buf[slot, VALID_COL] == 1


def test_keyframe_album_capacity_and_order():
    m = mem(delta_fn=stub_delta)
    m.reset(np.zeros((2, 3), np.float32), np.zeros(4, np.float32))
    for i in range(N_KEYFRAMES + 2):                 # 7 primitive calls, album keeps the last 5
        m.step(np.full((2, 3), float(i), np.float32), np.full(4, float(i), np.float32))
        m.update_call("move_to", {"obj": "a", "mode": "above"}, ok=(i % 2 == 0),
                       is_primitive=True)
    buf = m.read()
    kept = [buf[ALBUM_STATE_SLOTS[i], 0] for i in range(N_KEYFRAMES)]
    assert kept == [2.0, 3.0, 4.0, 5.0, 6.0]          # oldest two dropped, newest last
    # keyframe deltas pair (end-L -> end), clamped to the episode start like EvoMem
    assert all(buf[ALBUM_DELTA_SLOTS[i], VALID_COL] == 1 for i in range(N_KEYFRAMES))
    assert [buf[ALBUM_DELTA_SLOTS[i], 0] for i in range(N_KEYFRAMES)] == kept


def test_keyframe_delta_uses_event_local_lag():
    m = mem(delta_fn=stub_delta)
    m.reset(np.zeros((2, 3), np.float32), np.zeros(DELTA_DIM, np.float32))
    frames = [np.full(DELTA_DIM, t, np.float32) for t in range(1, LAG + 2)]
    for f in frames:
        m.step(np.zeros((2, 3), np.float32), f)
    m.update_call("grip", ok=True, is_primitive=True)        # ends at step LAG
    buf = m.read()
    assert np.allclose(buf[ALBUM_DELTA_SLOTS[0], :DELTA_DIM],
                       stub_delta(frames[0], frames[-1]))    # D(frame[end-L], frame[end])


def test_history_capacity_order_args_and_ok():
    arg_fn, _ = history_arg_ids(P)
    m = mem(arg_fn=arg_fn)
    m.reset(np.zeros((2, 3), np.float32))
    for i in range(N_HISTORY + 4):                   # 20 calls, history keeps the last 16
        m.update_call("move_to", {"obj": "a", "mode": "above"}, ok=(i % 2 == 0),
                      is_primitive=True)
        m.update_call("pick", {}, ok=True, is_primitive=False)
    buf = m.read()
    entries = [tuple(buf[s, :3]) for s in HISTORY_SLOTS]
    assert len(entries) == N_HISTORY
    p_move, p_pick = P.id("move_to"), P.id("pick")
    a_above = arg_fn("move_to", {"obj": "a", "mode": "above"})
    # 20 calls per loop iteration pair (move_to, pick); the history keeps entries 24..39,
    # i.e. i = 12..19: move_to(ok = i even) then pick(ok=True) per i.
    assert entries[0] == (p_move, a_above, 1.0)       # i=12: move_to, ok=True
    assert entries[1] == (p_pick, 0.0, 1.0)           # i=12: pick
    assert entries[2] == (p_move, a_above, 0.0)        # i=13: move_to, ok=False
    assert entries[-1] == (p_pick, 0.0, 1.0)          # newest last (i=19: pick)
    assert all(buf[s, VALID_COL] == 1 for s in HISTORY_SLOTS)


def test_arg_ids_mixed_radix():
    arg_fn, n = history_arg_ids(P)
    assert n == 1 + 4 * 4                            # 4 objects x 4 move modes, 0 = no argument
    assert arg_fn("grip", {}) == 0 and arg_fn("pick", {}) == 0
    seen = {arg_fn("move_to", {"obj": o, "mode": m})
            for o in ("a", "b", "c", "d") for m in ("above", "at", "stack", "safe")}
    assert seen == set(range(1, n))                 # bijective over the vocabulary


def test_replay_equals_manual_drive(toy):
    """Training replay and a hand-driven (online-style) memory agree at every decision point."""
    _, episodes, names, programs = toy
    ep = episodes[0]
    n = ep.states.shape[1]
    arg_fn, _ = history_arg_ids(programs)
    factory = lambda: mem(n, program_ids=programs.id, arg_fn=arg_fn)  # noqa: E731
    samples = build_samples([ep], programs, memory_factory=factory)
    replayed = {s.state_t: s.context for s in samples}
    order = sorted(range(len(ep.events)), key=lambda i: (ep.events[i].end, -i))
    for t in sorted(replayed):
        manual = factory()
        manual.reset(ep.states[0])
        ptr = 0
        for u in range(1, t + 1):
            manual.step(ep.states[u])
            while ptr < len(order) and ep.events[order[ptr]].end <= u:
                e = ep.events[order[ptr]]
                manual.update_call(e.name, e.args, ok=e.ok,
                                   is_primitive=programs.is_primitive(e.name))
                ptr += 1
        assert np.allclose(replayed[t], manual.read()), f"mismatch at t={t}"


def test_slot_projection_shape_valid_bits_and_grad():
    arg_fn, n_arg_ids = history_arg_ids(P)
    torch.manual_seed(0)
    proj = SlotProjection(state_dim=12, n_programs=len(P), n_arg_ids=n_arg_ids)
    assert proj.out_dim == CONTEXT_DIM == 1089
    ctx = torch.zeros(3, N_SLOTS, RAW_WIDTH)
    ctx[:, ANCHOR_STATE_SLOTS, :12] = torch.randn(3, len(ANCHOR_STATE_SLOTS), 12)
    ctx[:, ANCHOR_STATE_SLOTS, VALID_COL] = 1
    ctx[:, 1, :DELTA_DIM] = torch.randn(3, DELTA_DIM)          # one valid delta row
    ctx[:, 1, VALID_COL] = 1
    ctx[:, HISTORY_SLOTS[0], :3] = torch.tensor([[1., 2., 1.]]).expand(3, 3)
    ctx[:, HISTORY_SLOTS[0], VALID_COL] = 1
    out = proj(ctx)
    assert out.shape == (3, CONTEXT_DIM)
    for s in range(N_SLOTS):                                    # valid bits pass through unmixed
        assert torch.allclose(out[:, s * SLOT_VALUES + SLOT_VALUES - 1], ctx[:, s, VALID_COL])
    # gradients flow through every populated slot type
    out.sum().backward()
    assert proj.state_proj.weight.grad is not None
    assert proj.delta_proj.weight.grad is not None     # the populated delta row flows back
    assert proj.arg_emb.weight.grad is not None        # and so does the history entry


def test_checkpoint_roundtrip_with_context(tmp_path):
    from ntp.train import load_checkpoint, save_checkpoint
    arg_fn, n_arg_ids = history_arg_ids(P)
    torch.manual_seed(0)
    ce = SlotProjection(state_dim=12, n_programs=len(P), n_arg_ids=n_arg_ids)
    model = NTP(NTPConfig(len(P), P.arg_heads()), ObjectStateEncoder(4, 3, 4), ce)
    path = str(tmp_path / "ck.pt")
    save_checkpoint(path, model, P)
    loaded, progs, _ = load_checkpoint(path)
    assert type(loaded.context_encoder) is SlotProjection and progs.root == P.root
    x = torch.rand(2, N_SLOTS, RAW_WIDTH)
    assert torch.allclose(loaded.context_encoder(x), ce(x))


def test_executor_drives_state_memory():
    """The online executor logs every executed primitive into the program history."""
    torch.manual_seed(0)
    names = [f"cube_{i}" for i in range(2)]
    programs = block_stacking_programs(names)
    arg_fn, n_arg_ids = history_arg_ids(programs)
    world = ToyBlocks(len(names), np.random.default_rng(0))
    world.expert([(names[1], names[0])])
    demo = np.stack(world.frames)
    world.reset()
    ce = SlotProjection(state_dim=3 * len(names), n_programs=len(programs), n_arg_ids=n_arg_ids)
    model = NTP(NTPConfig(len(programs), programs.arg_heads()),
                ObjectStateEncoder(len(names), 3, 4), ce)
    m = StateEvolutionMemory(n_objects=len(names), program_ids=programs.id, arg_fn=arg_fn)
    res = NTPExecutor(model, programs, memory=m, max_steps_per_call=3,
                      max_api_calls=10).run(world, demo)
    buf = m.read()
    entries = int((buf[HISTORY_SLOTS, VALID_COL] == 1).sum())
    assert entries >= len(res.api_calls)             # every primitive call was logged
    assert np.isfinite(buf).all() and buf.shape == (N_SLOTS, RAW_WIDTH)