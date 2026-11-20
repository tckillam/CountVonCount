"""Tests for the simulator-independent NTP task definitions (datasets/ntp_tasks.py)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "datasets"))

from ntp_samples import NTP_PROGRAMS, PROGRAMS  # noqa: E402
from ntp_tasks import (N_SLOTS, ROOT_PROGRAM, SORT_CATEGORIES, TASK_KINDS, check_constraints,  # noqa: E402
                       container_levels, default_split, episode_goals, half_height, is_container, kind_slots,
                       load_tasks, obj_type, pad_slots, sample_present)


@pytest.mark.parametrize("kind", TASK_KINDS)
def test_slots_fit_and_programs_known(kind):
    slots = kind_slots(kind)
    assert len(slots) <= N_SLOTS and len(set(slots)) == len(slots)
    assert all(is_container(s) for s in slots[[is_container(s) for s in slots].index(True):]) \
        if any(is_container(s) for s in slots) else True          # containers come last
    for prog in (ROOT_PROGRAM[kind], "pick_and_place", "pick_and_drop", "drop"):
        assert prog in PROGRAMS and prog in NTP_PROGRAMS


def test_sorting_task_space_and_paper_split():
    spec = load_tasks("sorting")
    assert len(spec["tasks"]) == 4 ** 4
    split = default_split("sorting", spec)
    assert len(split["train"]) == 4 and len(split["test"]) == 252
    train = [t for t in spec["tasks"] if t["id"] in split["train"]]
    pairs = {(c, t["mapping"][c]) for t in train for c in SORT_CATEGORIES}
    assert len(pairs) == 16                                  # every category-tray pair is seen in training


def test_cleanup_task_space():
    spec = load_tasks("cleanup")
    assert len(spec["tasks"]) == (1 + 2 + 6 + 24) * 9
    split = default_split("cleanup", spec)
    assert not set(split["train"]) & set(split["test"])


@pytest.mark.parametrize("kind", ["sorting", "cleanup"])
def test_episode_goals_cover_present_objects(kind):
    spec = load_tasks(kind)
    rng = np.random.RandomState(3)
    for task in spec["tasks"][::37]:
        present = sample_present(kind, task, rng)
        goals, cons = episode_goals(kind, task, present, rng)
        graspable = [n for n in present if not is_container(n)]
        assert sorted(s for _, s, _ in goals) == sorted(graspable)       # every object moved exactly once
        assert {c["src"] for c in cons} == set(graspable)
        assert all(d in present for _, _, d in goals)
        if kind == "sorting":
            assert all(d == task["mapping"][obj_type(s)] for _, s, d in goals)
            assert all(p == "pick_and_drop" for p, _, _ in goals)
        else:
            order = task["bowl_order"]
            assert [s for _, s, _ in goals[:len(order)]] == order          # bowls first, in the task's order
            assert goals[0][2] == "bin"
            assert all(d == order[-1] for p, _, d in goals[len(order):])  # forks onto the top bowl


def test_constraints_geometry():
    # Bowl resting on the bin floor, a second bowl on it, a fork lying on the stack
    bin_c = np.array([0.2, 0.0, 0.8 + half_height("bin")])
    floor = bin_c[2] + container_levels("bin")[0]
    b0 = bin_c * [1, 1, 0] + [0, 0, floor + half_height("bowl_0")]
    b1 = b0 + [0.005, 0, 2 * half_height("bowl_0")]
    fork = b1 + [0.03, 0.02, half_height("bowl_1") + half_height("fork_0")]
    pos = {"bin": bin_c, "bowl_0": b0, "bowl_1": b1, "fork_0": fork}
    cons = [dict(type="in", src="bowl_0", target="bin"), dict(type="on_top", src="bowl_1", target="bowl_0"),
            dict(type="in", src="fork_0", target="bin")]
    assert check_constraints(pos, cons)
    pos["fork_0"] = bin_c + [0.2, 0, 0]                           # fell off the side
    assert not check_constraints(pos, cons)


def test_pad_slots_with_absent_objects():
    pos, valid = pad_slots(np.ones((3, 4, 3)), 6, valid=[True, False, True, True])
    assert valid[0].tolist() == [True, False, True, True, False, False]
    assert not pos[:, 1].any() and pos[:, 0].all()
