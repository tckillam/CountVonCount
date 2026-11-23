"""Collection seed schemes (datasets/seeding.py): `counter` reproduces the original collectors' seeds exactly
(so the documented commands still rebuild the current datasets), `task_block` makes a task's seeds independent
of how the run is split."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "datasets"))

from seeding import BLOCK, SeedSchedule  # noqa: E402


def fails(seed):                     # stand-in for the expert: deterministic per seed, like the real one
    return seed % 3 == 0 or seed % 7 == 0


def collect(scheme, task_ids, task_index, seed0=0, demos=2):
    """The collect_ntp.py loop with the sim replaced by `fails`: {task: [seeds of saved demos]}."""
    s = SeedSchedule(scheme, seed0, limit=seed0 + 50 * len(task_ids) * demos)
    out = {}
    for tid in task_ids:
        got, out[tid] = 0, []
        s.start_task(task_index[tid])
        while got < demos and s.has_next():
            seed = s.next()
            if not fails(seed):
                out[tid].append(seed)
                got += 1
    return out


def original_loop(task_ids, seed0=0, demos=2):
    """collect_ntp.py before --seed-scheme existed, verbatim apart from the sim."""
    seed, out = seed0, {}
    for tid in task_ids:
        got, out[tid] = 0, []
        while got < demos and seed < seed0 + 50 * len(task_ids) * demos:
            if not fails(seed):
                out[tid].append(seed)
                got += 1
            seed += 1
    return out


TASKS = [f"t{i}" for i in range(10)]
INDEX = {t: i for i, t in enumerate(TASKS)}


def test_counter_matches_the_original_collector():
    assert collect("counter", TASKS, INDEX) == original_loop(TASKS)
    assert collect("counter", TASKS, INDEX, seed0=1_000_000) == original_loop(TASKS, seed0=1_000_000)


def test_counter_depends_on_the_split_task_block_does_not():
    full_c, full_b = collect("counter", TASKS, INDEX), collect("task_block", TASKS, INDEX)
    pieces_c, pieces_b = {}, {}
    for k in range(3):                                    # split into 3 processes, like the training sets
        part = TASKS[k::3]
        pieces_c.update(collect("counter", part, INDEX))
        pieces_b.update(collect("task_block", part, INDEX))
    assert pieces_c != full_c                             # the original problem
    assert pieces_b == full_b                             # solved
    assert collect("task_block", TASKS[::-1], INDEX) == full_b          # order doesn't matter either
    assert collect("task_block", ["t7"], INDEX)["t7"] == full_b["t7"]   # nor running a task alone
    assert all(INDEX[t] * BLOCK <= s < (INDEX[t] + 1) * BLOCK for t, v in full_b.items() for s in v)


def test_memory_collector_retry_limit():
    # collect_memory.py: max_tries attempts per job; counter keeps running across jobs
    s = SeedSchedule("counter", 5000)
    s.start_task(0, max_attempts=5)
    assert [s.next() for _ in range(2)] == [5000, 5001]
    s.start_task(1, max_attempts=5)
    seeds = []
    while s.has_next():
        seeds.append(s.next())
    assert seeds == [5002, 5003, 5004, 5005, 5006]
    b = SeedSchedule("task_block", 5000)
    b.start_task(3, max_attempts=5)
    assert b.next() == 5000 + 3 * BLOCK
    with pytest.raises(ValueError):
        b.start_task(0, max_attempts=BLOCK + 1)
