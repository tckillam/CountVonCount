"""Tests for the VLA-REPLICA memory tasks (datasets/memory_tasks.py, memory_env.py, collect_memory.py)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "datasets"))

from memory_tasks import (VARIANTS, HysteresisCounter, count_error, parse_variant_ids,  # noqa: E402
                          sample_training_task, variants)


def test_variant_table_matches_paper():
    assert sorted(VARIANTS) == list(range(51, 81))
    assert {v.task for v in variants(split="ID")} == {"pour_pepper", "lift_bowl", "press_button"}
    assert [v.n for v in variants("press_button", "OOD")] == [2, 4, 2, 4, 5]
    assert VARIANTS[60].color == "blue" and VARIANTS[60].n == 5
    assert VARIANTS[77].instruction == "Press the button 4 times"


def test_parse_variant_ids():
    assert parse_variant_ids("51-53,60") == [51, 52, 53, 60]
    with pytest.raises(ValueError):
        parse_variant_ids("81")


def test_training_distribution_is_in_distribution():
    rng = np.random.default_rng(0)
    for task, ns in (("pour_pepper", {1, 2, 3}), ("lift_bowl", {1, 3}), ("press_button", {1, 3})):
        assert {sample_training_task(task, rng).n for _ in range(200)} == ns


def test_hysteresis_counter():
    c = HysteresisCounter(lo=0.3, hi=0.7)
    for x in [0, 0.8, 0.75, 0.9, 0.5, 0.8, 0.2, 0.8, 0.1]:   # jitter above hi must not double count
        c.update(x)
    assert c.count == 2
    c.reset()
    c.update(0.9, gate=False)
    assert c.count == 0
    assert count_error(VARIANTS[72], 2) == -1


@pytest.mark.parametrize("vid", [51, 65, 80])
def test_expert_solves_variant_in_sim(vid):
    """Runs MuJoCo headless (~10 s per variant)."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    from collect_memory import MemoryPrimitives, make_env, run_episode
    from memory_env import slot_names

    task = VARIANTS[vid]
    env = make_env(task)
    p = MemoryPrimitives(env, obj_keys=slot_names(task.task), save_images=False)
    ok, counts, terms = run_episode(env, p, task, seed=0)
    assert ok, (counts, terms)
    assert counts == {"count": task.n, "wrong": 0}
