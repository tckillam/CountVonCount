# collect.py: records expert demos with an NTP-style program trace

import json
import numpy as np
import h5py
from collections import deque
from contextlib import contextmanager

from env import make_env, Primitives

# Discrete move_to modes: z-offset above the target object's position
MOVE_MODES = {"above": 0.12, "at": 0.0, "stack": 0.045}


def _jsonable(o):
    return o.tolist() if hasattr(o, "tolist") else str(o)


class TracedPrimitives(Primitives):
    """Primitives that record a program trace and (obs_t, action_t) pairs."""

    # decision capture: keep frames at these lags behind every call start / call end, so delta
    # tokens for any interval in {5, 10, ..., 45} steps can be computed without re-collection.
    CAPTURE_OFFSETS = tuple(range(0, 46, 5))

    def __init__(self, env, obj_keys, camera="agentview", save_images=True, capture="all",
                 safe_z=None, mode_offsets=None, safe_clearance=None, fine_tol=0.005):
        """safe_z: world-frame height used by move_to(obj, "safe") for collision-free transit
        (None = old behavior, no safe mode).
        safe_clearance: if set, the safe height becomes dynamic:
            max(safe_z, tallest *other* cube centre + safe_clearance)
        so transit always clears the tallest tower currently on the table (safe_z is then a floor).
        mode_offsets overrides MOVE_MODES. fine_tol: tolerance for the final grasp / stack moves."""
        super().__init__(env, on_step=None)
        self.obj_keys = list(obj_keys)
        self.camera = camera
        self.save_images = save_images
        self.capture = capture        # "all": frame every step; "decision": only memory-needed frames
        self.safe_z = safe_z
        self.safe_clearance = safe_clearance
        self.fine_tol = fine_tol
        self.modes = {**MOVE_MODES, **(mode_offsets or {})}
        self.timeouts = 0  # move_to calls that hit max_steps
        self._reset_trace()

    # Trace bookkeeping
    def _reset_trace(self):
        self.timeouts = 0
        self.held, self.held_offset = None, np.zeros(3)
        self.events, self.stack = [], []
        self.log = {"action": [], "eef_pos": [], "grip": [], "obj_pos": [], "prog_id": []}
        if self.save_images:
            if self.capture == "decision":
                # ring of recent frames (covers the largest capture offset) + the kept set
                self._ring = deque(maxlen=max(self.CAPTURE_OFFSETS) + 1)   # (step idx, frame)
                self._needed: set[int] = set()   # step idx -> capture at its next _record
                self.log["image_sparse"] = {}    # kept frames: step idx -> frame
            else:
                self.log["image"] = []

    def reset(self):
        obs = super().reset()
        self._reset_trace()
        return obs

    @property
    def t(self):
        return len(self.log["action"])

    @contextmanager
    def program(self, name, **args):
        ev = dict(name=name, args=args, parent=self.stack[-1] if self.stack else -1,
                  depth=len(self.stack), start=self.t)
        self.events.append(ev)
        eid = len(self.events) - 1
        self.stack.append(eid)
        if self.save_images and self.capture == "decision":
            self._keep_around(self.t)          # call start: sample step + lag frames
        try:
            yield
        finally:
            ev["end"] = self.t
            if self.save_images and self.capture == "decision":
                self._keep_around(self.t)      # call end: keyframe state + its lag frames
            self.stack.pop()

    def _keep_around(self, center: int):
        """decision capture: keep the frame at `center` (stored at its own _record) and the
        frames at CAPTURE_OFFSETS behind it (copied from the ring while it still holds them)."""
        for off in self.CAPTURE_OFFSETS:
            idx = center - off
            if off == 0:
                self._needed.add(idx)          # this step's frame arrives at its own _record
            elif idx >= 0:                     # already recorded: copy from the ring now
                for ri, fr in self._ring:
                    if ri == idx:
                        self.log["image_sparse"][idx] = fr
                        break

    # Low-level logging: state before the action
    def _record(self, action):
        obs = self.obs
        # Gripper command in effect BEFORE this action (the previous action's; open at reset). Logging
        # self.grip instead would leak the decision: grasp()/release() set it before their first step.
        grip_state = float(self.log["action"][-1][6]) if self.log["action"] else -1.0
        self.log["action"].append(np.asarray(action, dtype=np.float32).copy())
        self.log["eef_pos"].append(obs["robot0_eef_pos"].copy())
        self.log["grip"].append(grip_state)
        self.log["obj_pos"].append(np.stack([obs[f"{k}_pos"] for k in self.obj_keys]))
        self.log["prog_id"].append(self.stack[-1] if self.stack else -1)
        if self.save_images:
            frame = obs[f"{self.camera}_image"][::-1].copy()
            if self.capture == "all":
                self.log["image"].append(frame)
            else:                                  # decision capture
                idx = len(self.log["action"]) - 1
                self._ring.append((idx, frame))
                if idx in self._needed:
                    self.log["image_sparse"][idx] = frame
                    self._needed.discard(idx)

    def _step(self, pos_delta=(0, 0, 0)):
        a = np.zeros(7)
        a[:3] = pos_delta
        a[6] = self.grip
        self._record(a)  # Log obs_t and a_t first
        super()._step(pos_delta)

    def finalize(self):
        """Call once after the expert finishes: appends the terminal obs (zero action)."""
        self.n_steps = self.t
        self._record(np.zeros(7))

    # Helpers for tall-tower stacking
    def _safe_height(self):
        """Transit height. Dynamic when safe_clearance is set: clears the tallest cube that is
        not currently in the gripper."""
        z = self.safe_z
        if self.safe_clearance is not None:
            others = [self.obs[f"{k}_pos"][2] for k in self.obj_keys if k != self.held]
            if others:
                z = max(z, max(others) + self.safe_clearance)
        return z

    def _measure_held_offset(self):
        """Where the held cube sits relative to the end effector (xyz). Used to align the CUBE
        (not the fingertips) over the tower. Zero if the cube is clearly not in the hand."""
        if self.held is None:
            self.held_offset = np.zeros(3)
            return
        off = np.asarray(self.obs[f"{self.held}_pos"]) - np.asarray(self.eef_pos)
        self.held_offset = off if np.linalg.norm(off) < 0.05 else np.zeros(3)

    # Leaf APIs (NTP: move_to, grip, release)
    def move_to(self, target, mode="above", **kw):
        if isinstance(target, str):
            obj = np.array(self.obs[f"{target}_pos"])
            if mode == "safe":  # Same xy as the object, at the safe height
                assert self.safe_z is not None, "pass safe_z= to use mode='safe'"
                pos = np.array([obj[0], obj[1], self._safe_height()])
                pos[:2] -= self.held_offset[:2]   # put the held cube (not the eef) over the target
                kw.setdefault("max_steps", 300)   # long lateral / vertical transits
            else:
                pos = obj + [0, 0, self.modes[mode]]
                if mode == "stack":
                    pos = pos - self.held_offset  # held cube centre lands at obj + stack offset
            args = dict(obj=target, mode=mode)
        else:  # Raw xyz (used by the counting tasks)
            pos = np.asarray(target, dtype=float)
            args = dict(target=pos.tolist())
        with self.program("move_to", **args):
            ok = super().move_to(pos, **kw)
        if not ok:
            self.timeouts += 1
        return ok

    def close_gripper(self, **kw):
        with self.program("grip"):
            super().grasp(**kw)

    grasp = close_gripper

    def release(self, **kw):
        with self.program("release"):
            super().release(**kw)

    # Composite programs
    def pick(self, obj):
        hi = "safe" if self.safe_z is not None else "above"
        with self.program("pick", obj=obj):
            self.held, self.held_offset = obj, np.zeros(3)
            if self.grip > 0:  # Only if closed: a no-op release gives NTP two targets for one input
                self.release()
            if hi == "safe":
                self.move_to(obj, "safe")  # Lateral transit at safe height
            self.move_to(obj, "above")
            self.move_to(obj, "at", tol=self.fine_tol)
            self.close_gripper()
            self.move_to(obj, hi)  # Straight up
            self._measure_held_offset()

    def place(self, dest):
        hi = "safe" if self.safe_z is not None else "above"
        with self.program("place", dest=dest):
            self.move_to(dest, hi)  # Lateral transit with the cube (aligned on the cube)
            self._measure_held_offset()  # re-measure: cube may have shifted in the hand
            self.move_to(dest, "stack", tol=self.fine_tol)  # Straight down onto the tower
            self.release()
            self.held, self.held_offset = None, np.zeros(3)
            self.move_to(dest, hi)  # Straight up (the placed cube now counts as part of the tower)

    def pick_and_place(self, obj, dest):
        with self.program("pick_and_place", obj=obj, dest=dest):
            self.pick(obj)
            self.place(dest)


def expert_stack(p, spec=None, check=None):
    """Root program. spec = list of (top, bottom) pairs, executed in order.
    check(top, bottom) -> bool is called after each pick_and_place; if it returns False the
    episode is abandoned early (it can't succeed, so don't waste simulation time on it)."""
    spec = spec or [("cubeA", "cubeB")]
    with p.program("block_stacking", spec=spec):
        for top, bottom in spec:
            p.pick_and_place(top, bottom)
            if check is not None and not check(top, bottom):
                break
    return spec


def save_episode(f, idx, p, spec, seed, success):
    g = f.create_group(f"ep_{idx:05d}")
    g.attrs.update(seed=seed, success=bool(success), spec=json.dumps(spec, default=_jsonable),
                   n_steps=p.n_steps, obj_keys=",".join(p.obj_keys), move_timeouts=p.timeouts)
    for k, v in p.log.items():
        g.create_dataset(k, data=np.asarray(v), compression="gzip")
    ev = g.create_group("events")
    ev.create_dataset("name", data=np.array([e["name"] for e in p.events], dtype="S"))
    ev.create_dataset("args", data=np.array(
        [json.dumps(e["args"], default=_jsonable) for e in p.events], dtype="S"))
    for k in ("parent", "depth", "start", "end"):
        ev.create_dataset(k, data=np.array([e[k] for e in p.events]))


if __name__ == "__main__":
    import logging
    logging.getLogger("robosuite_logs").setLevel(logging.ERROR)  # hide the per-reset warnings

    N_EPISODES, OUT = 50, "stack_demos.h5"
    env = make_env("Stack", cameras=("agentview",), img_size=128)
    p = TracedPrimitives(env, obj_keys=["cubeA", "cubeB"], save_images=False)

    kept, seed = 0, 0
    with h5py.File(OUT, "w") as f:
        while kept < N_EPISODES:
            np.random.seed(seed)
            p.reset()
            spec = expert_stack(p)
            p.finalize()
            ok = bool(env._check_success())
            print(f"seed {seed}: success={ok} steps={p.n_steps} timeouts={p.timeouts}", flush=True)
            if ok:
                save_episode(f, kept, p, spec, seed, ok)
                kept += 1
            seed += 1
        print(f"kept {kept} of {seed} attempts ({kept/seed:.0%} expert success)")
