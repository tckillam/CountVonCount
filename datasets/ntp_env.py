"""
ntp_env.py: robosuite + Sawyer environment for the three NTP tasks (see ntp_tasks.py).

    env = NTPEnv(kind="sorting", robots="Sawyer", ...)
    np.random.seed(seed)
    env.set_task("sort_017")     # samples this episode's objects, expert goals and success constraints
    env.reset()                  # rebuilds the scene with only the present objects

Scene: the NTP stacking table. Graspable objects are scattered at random; trays (sorting) and the bin
(clean-up) sit at fixed spots on the far side of the table. Every slot of the kind has a `<name>_pos`
observation; absent objects report (0, 0, 0).
Success = every constraint of the episode holds (`on_top` or `in`).
Default camera frames are 512x512 (the raw-trace image size used for the DeltaTok memory tokens).
"""
import numpy as np

from robosuite_compat import suite as _suite  # noqa: F401  (sets up the MuJoCo DLL path on Windows)
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.models.arenas import TableArena
from robosuite.models.objects import BoxObject, CylinderObject
from robosuite.models.objects.composite import Bin
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.observables import Observable, sensor

from sawyer_fix import SawyerShoulderFix

from ntp_tasks import (CONTAINER_XY, OBJECT_REGION, OBJECT_TYPES, constraint_ok, container_levels,
                       episode_goals, half_height, inner_half, is_container, kind_slots, load_tasks, obj_type,
                       sample_layout, sample_present)

PALETTE = [(0.9, 0.1, 0.1, 1), (0.1, 0.3, 0.9, 1), (0.1, 0.7, 0.2, 1), (0.95, 0.85, 0.1, 1),
           (0.6, 0.2, 0.8, 1), (0.95, 0.5, 0.1, 1), (0.1, 0.8, 0.8, 1), (0.9, 0.4, 0.7, 1)]
TRAY_RGBA = [(0.25, 0.25, 0.28, 1), (0.45, 0.32, 0.2, 1), (0.2, 0.33, 0.42, 1), (0.42, 0.42, 0.42, 1)]
IMG_SIZE = 512

# move_to(obj, mode) heights above the target's centre (see NTPEnv.mode_dz)
ABOVE_DZ = 0.12       # hover before grasping
STACK_GAP = 0.003     # held object's bottom ends this far above the support surface (cubes: 0.053 total)
DROP_GAP = 0.03       # held object's bottom is this far above a container's contents when dropped
ONTO_GAP = 0.01       # ... and this far above an object it is dropped onto (e.g. a fork onto the top bowl),
PILE_MARGIN = 0.03    # counting anything piled within this margin of that object's footprint
# The fingertips reach FINGER_REACH below the eef point. Short objects are grasped above their centre so the
# fingertips stay GRASP_CLEAR above the object's bottom; otherwise they shove the support when stacking.
FINGER_REACH = 0.0145
GRASP_CLEAR = 0.004


class NTPEnv(SawyerShoulderFix, ManipulationEnv):
    def __init__(self, kind="stacking", task_file=None, min_sep=None, margin=0.03, workspace_scale=1.0,
                 random_yaw=False, use_object_obs=True, **kwargs):
        # Everything _load_model needs must exist BEFORE super().__init__
        self.kind = kind
        self.spec = load_tasks(kind, task_file)
        self.tasks = {t["id"]: t for t in self.spec["tasks"]}
        self.slots = kind_slots(kind)
        if kind == "stacking":
            names = [o["name"] for o in self.spec["scene"]["objects"]]
            assert names == self.slots, f"task file objects {names} != slots {self.slots}"
            region = self.spec["scene"]["workspace"]
        else:
            region = OBJECT_REGION[kind]
        self.xlim = [v * workspace_scale for v in region["xlim"]]
        self.ylim = [v * workspace_scale for v in region["ylim"]]
        self.min_sep = min_sep if min_sep is not None else (0.10 if kind == "stacking" else 0.12)
        self.margin, self.random_yaw = margin, random_yaw
        self.table_full_size = (0.8, 0.8, 0.05)
        self.table_offset = np.array((0, 0, 0.8))
        self.task = None
        self.present = list(self.slots)       # every slot until a task is set
        self.goals, self.constraints = [], []
        self.use_object_obs = use_object_obs
        kwargs.setdefault("robots", "Sawyer")
        kwargs.setdefault("hard_reset", True)  # rebuild the scene each reset (object set changes per episode)
        kwargs.setdefault("camera_heights", IMG_SIZE)
        kwargs.setdefault("camera_widths", IMG_SIZE)
        super().__init__(**kwargs)

    # Task selection (call BEFORE reset; uses the global np.random, so seed it first)
    def set_task(self, task):
        self.task = self.tasks[task] if isinstance(task, str) else task
        self.present = sample_present(self.kind, self.task)
        self.goals, self.constraints = episode_goals(self.kind, self.task, self.present)

    @property
    def slot_valid(self):
        """(len(slots),) bool: which slots hold an object this episode."""
        return np.array([s in self.present for s in self.slots])

    # Model
    def _make_object(self, name):
        t = OBJECT_TYPES[obj_type(name)]
        idx = int(name.rsplit("_", 1)[1]) if name[-1].isdigit() else 0
        if t["shape"] == "bin":
            rgba = TRAY_RGBA[idx % len(TRAY_RGBA)] if obj_type(name) == "tray" else t["rgba"]
            return Bin(name, bin_size=t["size"], wall_thickness=t["wall"], transparent_walls=False,
                       use_texture=False, rgba=rgba, density=5000.0, friction=(1.0, 0.005, 0.0001))
        rgba = t["rgba"] or PALETTE[idx % len(PALETTE)]
        cls = BoxObject if t["shape"] == "box" else CylinderObject
        return cls(name=name, size=list(t["size"]), rgba=rgba, density=t.get("density", 500),
                   friction=(2.0, 0.005, 0.0001))

    def _load_model(self):
        super()._load_model()
        xpos = self.robots[0].robot_model.base_xpos_offset["table"](self.table_full_size[0])
        self.robots[0].robot_model.set_base_xpos(xpos)
        arena = TableArena(table_full_size=self.table_full_size,
                           table_friction=(1, 5e-3, 1e-4), table_offset=self.table_offset)
        arena.set_origin([0, 0, 0])
        self.objs = {n: self._make_object(n) for n in self.slots if n in self.present}
        self.model = ManipulationTask(
            mujoco_arena=arena, mujoco_robots=[r.robot_model for r in self.robots],
            mujoco_objects=list(self.objs.values()))

    def _setup_references(self):
        super()._setup_references()
        self.body_id = {n: self.sim.model.body_name2id(o.root_body) for n, o in self.objs.items()}

    def _setup_observables(self):
        observables = super()._setup_observables()
        if not self.use_object_obs:
            return observables
        for name in self.slots:
            def make(nm):
                @sensor(modality="object")
                def fn(obs_cache):
                    return self.object_pos(nm) if nm in self.objs else np.zeros(3)
                fn.__name__ = f"{nm}_pos"
                return fn
            s = make(name)
            observables[s.__name__] = Observable(
                name=s.__name__, sensor=s, sampling_rate=self.control_freq)
        return observables

    # Reset
    def _reset_internal(self):
        super()._reset_internal()
        graspable = [n for n in self.objs if not is_container(n)]
        for attempt in range(20):
            try:
                xy = sample_layout(graspable, self.xlim, self.ylim, self.min_sep, self.margin)  # global np.random
                break
            except RuntimeError:
                if attempt == 19:
                    raise
        xy.update({n: np.array(CONTAINER_XY[n]) for n in self.objs if is_container(n)})
        for n, obj in self.objs.items():
            yaw = np.random.uniform(-np.pi, np.pi) if self.random_yaw and not is_container(n) else 0.0
            quat = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
            z = self.table_offset[2] + half_height(n) + 0.001
            self.sim.data.set_joint_qpos(obj.joints[0], np.concatenate([[xy[n][0], xy[n][1], z], quat]))
        self.sim.forward()

    # State
    def object_pos(self, name):
        return np.array(self.sim.data.body_xpos[self.body_id[name]])

    def positions(self):
        return {n: self.object_pos(n) for n in self.objs}

    def is_grasping(self, name):
        """Both fingerpads touch `name` (used for the per-call `ok` flag of grip / pick)."""
        return bool(self._check_grasp(gripper=self.robots[0].gripper, object_geoms=self.objs[name]))

    def _top_over(self, target, exclude=None):
        """Height (relative to `target`'s centre) of the highest surface over its footprint: for a container,
        the rim or anything inside it; for an object, its top or anything already piled on it."""
        c = self.object_pos(target)
        if is_container(target):
            (hx, hy), top = inner_half(target), container_levels(target)[1]
        else:
            t = OBJECT_TYPES[obj_type(target)]
            r = t["size"][0] if t["shape"] == "cylinder" else max(t["size"][:2])
            hx = hy = r + PILE_MARGIN
            top = half_height(target)
        for n in self.objs:
            if n in (exclude, target) or is_container(n):
                continue
            d = self.object_pos(n) - c
            if abs(d[0]) <= hx and abs(d[1]) <= hy and (is_container(target) or d[2] > 0):
                top = max(top, d[2] + half_height(n))
        return top

    def mode_dz(self, target, mode, held=None):
        """Height of the end effector above `target`'s centre for move_to(target, mode), before the held-object
        offset is applied. above/at: grasp approach; stack: held object rests on target (or a container's
        floor); over: held object hangs DROP_GAP above target's top (or the highest thing in a container)."""
        hh = half_height(held) if held else 0.0
        if mode == "above":
            return ABOVE_DZ
        if mode == "at":   # centre, raised for short objects so the fingertips stay above the object's bottom
            return max(0.0, FINGER_REACH + GRASP_CLEAR - half_height(target))
        if mode == "stack":
            base = container_levels(target)[0] if is_container(target) else half_height(target)
            return base + hh + STACK_GAP
        if mode == "over":
            gap = DROP_GAP if is_container(target) else ONTO_GAP
            return self._top_over(target, exclude=held) + hh + gap
        raise ValueError(f"unknown move_to mode {mode!r}")

    # Success
    def src_ok(self, src):
        """Every constraint on `src` holds (True if it has none)."""
        pos = self.positions()
        return all(constraint_ok(c, pos) for c in self.constraints if c["src"] == src)

    def _check_success(self):
        if self.task is None:
            return False
        pos = self.positions()
        return all(constraint_ok(c, pos) for c in self.constraints)

    def reward(self, action=None):
        return float(self._check_success())
