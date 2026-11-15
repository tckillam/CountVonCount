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
