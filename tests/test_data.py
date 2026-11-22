import numpy as np

from ntp.data import (NTPDataset, build_samples, collate, find_reactive_ambiguities,
                      subsample_index, to_spec_window)
from ntp.memory import ApiCallCounter
from tests.toy_world import make_dataset


def test_sample_counts_and_targets(toy):
    _, episodes, _, P = toy
    samples = build_samples(episodes, P)
    n_calls = sum(len(ep.events) - 1 for ep in episodes)      # every non-root call is a target once
    assert len(samples) == n_calls
    for s in samples:
        assert not P.is_primitive(s.program)
        assert (s.scope is None) == P.is_primitive(s.target_prog)
    # exactly one EOP per non-primitive call
    calls = {(s.exec_ep, s.call) for s in samples}
    assert sum(s.eop for s in samples) == len(calls)


def test_scope_windows_nest(toy):
    _, episodes, _, P = toy
    for stride in (1, 3):
        for s in build_samples(episodes, P, spec_stride=stride, pair="task"):
            a, b = s.window
            if s.scope:
                assert 0 <= s.scope[0] <= s.scope[1] <= b - a


def test_subsampling_windows():
    idx = subsample_index(10, 3)
    assert idx.tolist() == [0, 3, 6, 9]
    assert to_spec_window(idx, 4, 7) == (1, 3)      # covers raw [3, 9] -> [4, 7]
    assert to_spec_window(idx, 3, 3) == (1, 1)


def test_task_pairing_uses_other_demo(toy):
    _, episodes, _, P = toy
    samples = build_samples(episodes, P, pair="task")
    assert any(s.spec_ep != s.exec_ep for s in samples)
    for s in samples:
        assert episodes[s.spec_ep].task_id == episodes[s.exec_ep].task_id


def test_collate(toy):
    _, episodes, _, P = toy
    ds = NTPDataset(episodes, build_samples(episodes, P, spec_stride=2), P, spec_stride=2)
    b = collate([ds[i] for i in range(8)])
    assert b["spec"].shape[:2] == b["spec_mask"].shape == b["scope"].shape
    assert (b["scope"][~b["spec_mask"]] == -100).all()


def test_memory_replay_matches_history(toy):
    _, episodes, _, P = toy
    apis = ["move_to", "grip", "release"]
    samples = build_samples(episodes, P, memory_factory=lambda: ApiCallCounter(apis))
    for s in samples[:200]:
        ep = episodes[s.exec_ep]
        done = [e.name for e in ep.events if P.is_primitive(e.name) and e.end <= s.state_t]
        assert s.context.tolist() == [done.count(a) for a in apis]


def test_reactive_ambiguity_detector(toy):
    _, episodes, _, P = toy
    assert find_reactive_ambiguities(episodes, build_samples(episodes, P)) == []
    _, bad, _ = make_dataset(n_tasks=3, demos_per_task=1, always_release=True)
    amb = find_reactive_ambiguities(bad, build_samples(bad, P))
    assert amb and all(P.name(a.target_prog) == "release" for a, _ in amb)


def test_drop_noop_calls_removes_zero_step_primitives_and_reindexes():
    from ntp.data import Event, drop_noop_calls
    evs = [Event("pick", {"obj": "a"}, -1, 0, 30),
           Event("move_to", {"obj": "a", "mode": "safe"}, 0, 0, 28),
           Event("move_to", {"obj": "a", "mode": "above"}, 0, 28, 28),   # no-op: already there
           Event("move_to", {"obj": "a", "mode": "at"}, 0, 28, 30)]
    out = drop_noop_calls(evs)
    assert [e.args.get("mode") for e in out] == [None, "safe", "at"]
    assert [e.parent for e in out] == [-1, 0, 0]


def test_reactive_ambiguity_detector_sees_argument_changes(toy):
    # Same state, same program (move_to), different mode: the pattern a zero-step move_to produces
    _, episodes, _, P = toy
    ep = episodes[0]
    samples = [s for s in build_samples([ep], P) if P.name(s.target_prog) == "move_to"][:2]
    frames = ep.frames.copy()
    frames[samples[1].state_t] = frames[samples[0].state_t]
    ep2 = type(ep)(frames, ep.events, ep.task_id)
    assert samples[0].args != samples[1].args
    assert find_reactive_ambiguities([ep2], samples)
