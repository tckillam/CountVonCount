# collect.py: records expert demos with an NTP-style program trace

import json
import numpy as np
import h5py
from contextlib import contextmanager

from env import make_env, Primitives

# Discrete move_to modes: z-offset above the target object's position
MOVE_MODES = {"above": 0.12, "at": 0.0, "stack": 0.045}


def _jsonable(o):
    return o.tolist() if hasattr(o, "tolist") else str(o)


class TracedPrimitives(Primitives):
    """Primitives that record a program trace and (obs_t, action_t) pairs."""

    def __init__(self, env, obj_keys, camera="agentview", save_images=True,
                 safe_z=None, mode_offsets=None):
        """safe_z: world-frame height used by move_to(obj, "safe") for collision-free
        transit over tall towers (None = old behavior). mode_offsets overrides MOVE_MODES."""
        super().__init__(env, on_step=None)
        self.obj_keys = list(obj_keys)
        self.camera = camera
        self.save_images = save_images
        self.safe_z = safe_z
        self.modes = {**MOVE_MODES, **(mode_offsets or {})}
        self.timeouts = 0  # move_to calls that hit max_steps
        self._reset_trace()

    # Trace bookkeeping
    def _reset_trace(self):
        self.timeouts = 0
        self.events, self.stack = [], []
        self.log = {"action": [], "eef_pos": [], "grip": [], "obj_pos": [], "prog_id": []}
        if self.save_images:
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
        try:
            yield
        finally:
            ev["end"] = self.t
            self.stack.pop()

    # Low-level logging: state before the action
    def _record(self, action):
        obs = self.obs
        self.log["action"].append(np.asarray(action, dtype=np.float32).copy())
        self.log["eef_pos"].append(obs["robot0_eef_pos"].copy())
        self.log["grip"].append(self.grip)
        self.log["obj_pos"].append(np.stack([obs[f"{k}_pos"] for k in self.obj_keys]))
        self.log["prog_id"].append(self.stack[-1] if self.stack else -1)
        if self.save_images:
            self.log["image"].append(obs[f"{self.camera}_image"][::-1].copy())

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

    # Leaf APIs (NTP: move_to, grip, release)
    def move_to(self, target, mode="above", **kw):
        if isinstance(target, str):
            obj = np.array(self.obs[f"{target}_pos"])
            if mode == "safe":  # Same xy as the object, at the safe height
                assert self.safe_z is not None, "pass safe_z= to use mode='safe'"
                pos = np.array([obj[0], obj[1], self.safe_z])
            else:
                pos = obj + [0, 0, self.modes[mode]]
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
            self.release()
            if hi == "safe":
                self.move_to(obj, "safe")  # Lateral transit at safe height
            self.move_to(obj, "above")
            self.move_to(obj, "at")
            self.close_gripper()
            self.move_to(obj, hi)  # Straight up

    def place(self, dest):
        hi = "safe" if self.safe_z is not None else "above"
        with self.program("place", dest=dest):
            self.move_to(dest, hi)  # Lateral transit with the cube
            self.move_to(dest, "stack")  # Straight down onto the tower
            self.release()
            self.move_to(dest, hi)  # Straight up

    def pick_and_place(self, obj, dest):
        with self.program("pick_and_place", obj=obj, dest=dest):
            self.pick(obj)
            self.place(dest)


def expert_stack(p, spec=None):
    """Root program. spec = list of (top, bottom) pairs, executed in order."""
    spec = spec or [("cubeA", "cubeB")]
    with p.program("block_stacking", spec=spec):
        for top, bottom in spec:
            p.pick_and_place(top, bottom)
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
    N_EPISODES, OUT = 50, "stack_demos.h5"
    env = make_env("Stack", cameras=("agentview",), img_size=128)
    p = TracedPrimitives(env, obj_keys=["cubeA", "cubeB"], save_images=True)

    kept, seed = 0, 0
    with h5py.File(OUT, "w") as f:
        while kept < N_EPISODES:
            np.random.seed(seed)
            p.reset()
            spec = expert_stack(p)
            p.finalize()
            ok = bool(env._check_success())
            if ok:
                save_episode(f, kept, p, spec, seed, ok)
                kept += 1
            seed += 1
        print(f"kept {kept} of {seed} attempts ({kept/seed:.0%} expert success)")
