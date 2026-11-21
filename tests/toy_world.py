"""Kinematic toy block world for tests ONLY (no physics, not a simulator).

It produces traces with exactly the event structure of datasets/collect.py (block_stacking ->
pick_and_place -> pick/place -> move_to/grip/release) and implements `RobotAPI` so the executor can
be tested end to end without MuJoCo.
"""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np

from ntp.data import Episode, Event, object_state_frames

CUBE = 0.05
SAFE_Z = 0.30
OFFSETS = {"above": 0.12, "at": 0.0, "stack": CUBE}
MOVE_STEPS = 4
GRIP_STEPS = 2


class ToyBlocks:
    def __init__(self, n_objects=4, rng=None, always_release=False):
        # always_release=True mimics datasets/collect.py, whose pick() releases even when the gripper
        # is already open. That makes the trace reactively ambiguous (see docs/ntp.md).
        self.always_release = always_release
        self.rng = rng or np.random.default_rng()
        self.names = [f"cube_{i}" for i in range(n_objects)]
        self.reset()

    def reset(self):
        n = len(self.names)
        while True:   # rejection-sample a non-overlapping layout
            xy = self.rng.uniform(-0.25, 0.25, size=(n, 2))
            d = np.linalg.norm(xy[:, None] - xy[None], axis=-1) + np.eye(n)
            if d.min() > 0.1:
                break
        self.pos = np.c_[xy, np.full(n, CUBE / 2)]
        self.eef = np.array([0.0, 0.0, SAFE_Z])
        self.grip, self.held = -1.0, None
        self.frames: list[np.ndarray] = []
        self.states: list[np.ndarray] = []       # raw object positions, for the memory
        self.events: list[dict] = []
        self.stack: list[int] = []

    # logging (same conventions as collect.TracedPrimitives) -------------------------------------
    @property
    def t(self):
        return len(self.frames)

    def frame(self):
        return object_state_frames(self.pos[None], self.eef[None], np.array([self.grip]))[0]

    def _tick(self):
        self.frames.append(self.frame())       # state *before* the step
        self.states.append(self.pos.copy())    # raw positions, same timestep

    @contextmanager
    def program(self, name, **args):
        ev = dict(name=name, args=args, parent=self.stack[-1] if self.stack else -1, start=self.t)
        self.events.append(ev)
        self.stack.append(len(self.events) - 1)
        try:
            yield
        finally:
            ev["end"] = self.t
            self.stack.pop()

    # primitives ---------------------------------------------------------------------------------
    def _move(self, target):
        start = self.eef.copy()
        for k in range(1, MOVE_STEPS + 1):
            self._tick()
            self.eef = start + (target - start) * k / MOVE_STEPS
            if self.held is not None:
                self.pos[self.held] = self.eef

    def move_to(self, obj, mode):
        i = self.names.index(obj)
        target = self.pos[i].copy()
        if mode == "safe":
            target[2] = SAFE_Z
        else:
            target[2] += OFFSETS[mode]
        with self.program("move_to", obj=obj, mode=mode):
            self._move(target)

    def close_gripper(self):
        with self.program("grip"):
            for _ in range(GRIP_STEPS):
                self._tick()
            self.grip = 1.0
            d = np.linalg.norm(self.pos - self.eef, axis=1)
            if d.min() < 0.02:
                self.held = int(d.argmin())

    def release(self):
        with self.program("release"):
            for _ in range(GRIP_STEPS):
                self._tick()
            self.grip, self.held = -1.0, None

    # expert -------------------------------------------------------------------------------------
    def pick(self, obj):
        with self.program("pick", obj=obj):
            if self.always_release or self.grip > 0:
                self.release()
            self.move_to(obj, "safe")
            self.move_to(obj, "above")
            self.move_to(obj, "at")
            self.close_gripper()
            self.move_to(obj, "safe")

    def place(self, dest):
        with self.program("place", dest=dest):
            self.move_to(dest, "safe")
            self.move_to(dest, "stack")
            self.release()
            self.move_to(dest, "safe")

    def expert(self, spec):
        with self.program("block_stacking", spec=spec):
            for top, bottom in spec:
                with self.program("pick_and_place", obj=top, dest=bottom):
                    self.pick(top)
                    self.place(bottom)
        self._tick()                        # terminal frame, like collect.finalize()

    def success(self, spec):
        for top, bottom in spec:
            a, b = self.pos[self.names.index(top)], self.pos[self.names.index(bottom)]
            if np.linalg.norm(a[:2] - b[:2]) > 0.01 or abs(a[2] - b[2] - CUBE) > 0.01:
                return False
        return True

    def episode(self, task_id=""):
        evs = [Event(e["name"], e["args"], e["parent"], e["start"], e["end"]) for e in self.events]
        return Episode(np.stack(self.frames), evs, task_id=task_id,
                       states=np.stack(self.states).astype(np.float32))

    # RobotAPI -----------------------------------------------------------------------------------
    def observe(self):
        return self.frame()

    def state(self):
        return self.pos.copy()

    def call(self, api, args):
        f0, s0 = len(self.frames), len(self.states)
        if api == "move_to":
            self.move_to(args["obj"], args["mode"])
        elif api == "grip":
            self.close_gripper()
        elif api == "release":
            self.release()
        else:
            raise ValueError(api)
        from ntp.executor import CallResult
        return CallResult(frames=np.stack(self.frames[f0:] + [self.frame()]),
                          states=np.stack(self.states[s0:] + [self.pos.copy()]),
                          ok=True)


def random_task(names, rng, max_pairs=3):
    """Random set of towers: list of (top, bottom) pairs, bottom-up within each tower."""
    order = list(rng.permutation(names))
    n_pairs = int(rng.integers(1, min(max_pairs, len(names) - 1) + 1))
    pairs, i = [], 0
    while len(pairs) < n_pairs:
        height = int(rng.integers(2, len(order) - i + 1)) if len(order) - i >= 2 else 0
        if height < 2:
            break
        tower = order[i:i + height]
        for lo, hi in zip(tower, tower[1:]):
            if len(pairs) < n_pairs:
                pairs.append((str(hi), str(lo)))
        i += height
    return pairs


def make_dataset(n_tasks=40, demos_per_task=3, n_objects=4, seed=0, always_release=False):
    rng = np.random.default_rng(seed)
    world = ToyBlocks(n_objects, rng, always_release)
    tasks, episodes = [], []
    seen = set()
    while len(tasks) < n_tasks:
        spec = random_task(world.names, rng)
        if tuple(spec) in seen:
            continue
        seen.add(tuple(spec))
        tasks.append(spec)
        for _ in range(demos_per_task):
            world.reset()
            world.expert(spec)
            assert world.success(spec)
            episodes.append(world.episode(task_id=str(len(tasks) - 1)))
    return tasks, episodes, world.names
