"""
memory_env.py: robosuite (MuJoCo) environment for the three VLA-REPLICA memory/counting tasks,
with the same Sawyer + table setup as the NTP block-stacking environment.

    env = MemoryTaskEnv(task=VARIANTS[72], robots="Sawyer", ...)
    env.set_task(VARIANTS[77]); env.reset()       # change task (scene is rebuilt on reset)

Counting (presses / lifts / shakes) happens inside the env after every control step. The counts are
NOT observations: a policy has to remember them, which is the point of these tasks.

Object slots are fixed per task so every episode logs the same object keys (the NTP loader needs a
fixed N). Absent distractor slots report position (0, 0, 0).
"""
import os

import numpy as np

from robosuite_compat import suite as _suite
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.models.arenas import TableArena
from robosuite.models.objects import BoxObject, CylinderObject, MujocoXMLObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.observables import Observable, sensor

from sawyer_fix import SawyerShoulderFix
from memory_tasks import COLORS, DISTRACTOR_COLORS, TARGET_KIND, HysteresisCounter, MemoryTask

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
MAX_DISTRACTORS = 2

# Geometry (metres). Cylinder sizes are (radius, half-height).
PLATE = (0.07, 0.005)
SHAKER = (0.018, 0.04)
BOWL = (0.02, 0.02)
CLUTTER = 0.022            # clutter box half-size
BUTTON_R, BUTTON_CAP_TOP = 0.057, 0.040   # button base (0.08 m square) half-diagonal, cap top height above the table
LEFT_DY = 0.15             # "left of the plate" drop spot (+y = robot's left = top camera's left)

# Counter thresholds
PRESS_LO, PRESS_HI = 0.003, 0.007          # cap depression (m)
LIFT_LO, LIFT_HI = 0.015, 0.06             # bowl height above its rest height (m)
SHAKE_LO, SHAKE_HI = 0.115, 0.09           # shaker centre height above plate centre (m): dip below
                                           # SHAKE_HI counts a shake, rising above SHAKE_LO re-arms

# Where move_to(obj, mode) sends the end effector, relative to the object's anchor (its position at
# reset). The end effector point is between the fingertips, so "at" grasps an object at its centre.
TARGETS = {
    "button": {"above": (0, 0, BUTTON_CAP_TOP + 0.08), "press": (0, 0, BUTTON_CAP_TOP + 0.002)},
    "bowl": {"above": (0, 0, 0.10), "at": (0, 0, 0.0), "up": (0, 0, 0.12)},
    "shaker": {"above": (0, 0, 0.12), "at": (0, 0, 0.0)},
    "plate": {"over": (0, 0, 0.14), "shake": (0, 0, 0.065),
              "left_above": (0, LEFT_DY, 0.14), "left_at": (0, LEFT_DY, SHAKER[1] - PLATE[1] + 0.002)},
}


def slot_names(task_name):
    """Fixed object slots for a task: target object(s) first, then distractor slots."""
    if task_name == "pour_pepper":
        return ["shaker", "plate"] + [f"plate_d{i}" for i in range(MAX_DISTRACTORS)]
    if task_name == "lift_bowl":
        return ["bowl"] + [f"bowl_d{i}" for i in range(MAX_DISTRACTORS)]
    return ["button"] + [f"clutter_d{i}" for i in range(MAX_DISTRACTORS)]


class MemoryTaskEnv(SawyerShoulderFix, ManipulationEnv):
    def __init__(self, task=None, xlim=(-0.25, 0.25), ylim=(-0.3, 0.3), use_object_obs=True, **kwargs):
        self.task = task or MemoryTask("press_button", n=1)
        self.use_object_obs = use_object_obs
        self.xlim, self.ylim = xlim, ylim
        self.table_full_size = (0.8, 0.8, 0.05)
        self.table_offset = np.array((0, 0, 0.8))
        self.objs, self.radius, self.anchor, self.home = {}, {}, {}, None
        kwargs.setdefault("robots", "Sawyer")
        kwargs.setdefault("hard_reset", True)     # rebuild the scene on every reset
        super().__init__(**kwargs)

    # ------------------------------------------------------------------------------------------
    # Task
    # ------------------------------------------------------------------------------------------
    def set_task(self, task):
        """Takes effect at the next reset()."""
        self.task = task

    @property
    def slots(self):
        return slot_names(self.task.task)

    @property
    def slot_valid(self):
        """Boolean mask over self.slots (False for absent distractor slots)."""
        return np.array([name in self.objs for name in self.slots], dtype=bool)

    # ------------------------------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------------------------------
    def _load_model(self):
        super()._load_model()
        xpos = self.robots[0].robot_model.base_xpos_offset["table"](self.table_full_size[0])
        self.robots[0].robot_model.set_base_xpos(xpos)
        arena = TableArena(table_full_size=self.table_full_size, table_friction=(1, 5e-3, 1e-4),
                           table_offset=self.table_offset)
        arena.set_origin([0, 0, 0])

        t, objs, radius = self.task, {}, {}
        kind = TARGET_KIND[t.task]
        others = [c for c in DISTRACTOR_COLORS.get(kind, ()) if c != t.color]
        dcols = list(np.random.permutation(others)[:t.distractors]) if kind else \
            list(np.random.choice(["orange", "purple", "yellow", "green"], t.distractors, replace=False))
        t.distractor_colors = [str(c) for c in dcols]

        if t.task == "pour_pepper":
            objs["shaker"] = CylinderObject("shaker", size=list(SHAKER), rgba=(0.45, 0.45, 0.5, 1),
                                            density=400, friction=(2.0, 0.005, 0.0001))
            radius["shaker"] = SHAKER[0]
            for name, col in [("plate", t.color)] + [(f"plate_d{i}", c) for i, c in enumerate(dcols)]:
                objs[name] = CylinderObject(name, size=list(PLATE), rgba=COLORS[col], density=5000,
                                            friction=(1.0, 0.005, 0.0001))
                radius[name] = PLATE[0]
        elif t.task == "lift_bowl":
            for name, col in [("bowl", t.color)] + [(f"bowl_d{i}", c) for i, c in enumerate(dcols)]:
                objs[name] = CylinderObject(name, size=list(BOWL), rgba=COLORS[col], density=300,
                                            friction=(2.0, 0.005, 0.0001))
                radius[name] = BOWL[0]
        else:
            objs["button"] = MujocoXMLObject(os.path.join(ASSETS, "button.xml"), name="button",
                                             joints="default", obj_type="all",
                                             duplicate_collision_geoms=True)
            radius["button"] = BUTTON_R
            for i, c in enumerate(dcols):
                objs[f"clutter_d{i}"] = BoxObject(f"clutter_d{i}", size=[CLUTTER] * 3, rgba=COLORS[c],
                                                  density=300)
                radius[f"clutter_d{i}"] = CLUTTER * 1.4

        self.objs, self.radius = objs, radius
        self.model = ManipulationTask(mujoco_arena=arena,
                                      mujoco_robots=[r.robot_model for r in self.robots],
                                      mujoco_objects=list(objs.values()))

    def _setup_references(self):
        super()._setup_references()
        self.body_id = {n: self.sim.model.body_name2id(o.root_body) for n, o in self.objs.items()}
        if "button" in self.objs:
            self.cap_body = self.sim.model.body_name2id("button_cap")
            self.press_joint = "button_press"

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
            observables[s.__name__] = Observable(name=s.__name__, sensor=s,
                                                 sampling_rate=self.control_freq)
        return observables

    # ------------------------------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------------------------------
    def _reset_internal(self):
        super()._reset_internal()
        table_z = self.table_offset[2]
        rest_z = {"shaker": SHAKER[1], "button": 0.0, **{n: PLATE[1] for n in self.objs if "plate" in n},
                  **{n: BOWL[1] for n in self.objs if "bowl" in n},
                  **{n: CLUTTER for n in self.objs if "clutter" in n}}
        xy = self._sample_layout()
        for n, obj in self.objs.items():
            free = next(j for j in obj.joints if j.endswith("joint0"))
            self.sim.data.set_joint_qpos(free, np.r_[xy[n], table_z + rest_z[n] + 0.001,
                                                             1, 0, 0, 0])
        self.sim.forward()
        self.anchor = {n: self.object_pos(n) for n in self.objs}
        if "button" in self.objs:   # anchor the button at its base, not its (moving) cap
            self.anchor["button"] = np.array(self.sim.data.body_xpos[self.body_id["button"]])
        self.rest_z = {n: self.anchor[n][2] for n in self.objs}
        self.home = self.eef_pos()

        self.press_counter = HysteresisCounter(PRESS_LO, PRESS_HI)
        self.lift_counters = {n: HysteresisCounter(LIFT_LO, LIFT_HI) for n in self.objs if "bowl" in n}
        self.shake_counters = {n: HysteresisCounter(-SHAKE_LO, -SHAKE_HI) for n in self.objs if "plate" in n}

    def _sample_layout(self, tries=5000):
        """Rejection-sample non-overlapping xy positions (uses global np.random, like NTPStackEnv)."""
        lo, hi = np.array([self.xlim[0], self.ylim[0]]), np.array([self.xlim[1], self.ylim[1]])
        names = list(self.objs)
        for _ in range(tries):
            pos, ok = {}, True
            for n in names:
                r = self.radius[n] + 0.02
                p = np.random.uniform(lo + r, hi - r)
                if n == "plate":   # leave room for the drop spot on the plate's left
                    p[1] = np.random.uniform(lo[1] + r, hi[1] - LEFT_DY - SHAKER[0] - 0.02)
                if any(np.linalg.norm(p - q) < r + self.radius[m] + 0.04 for m, q in pos.items()):
                    ok = False
                    break
                pos[n] = p
            if ok and "plate" in pos:    # nothing may sit on the drop spot
                spot = pos["plate"] + [0, LEFT_DY]
                ok = all(np.linalg.norm(spot - q) > SHAKER[0] + self.radius[m] + 0.04
                         for m, q in pos.items() if m != "plate")
            if ok:
                return pos
        raise RuntimeError("could not sample a layout; enlarge the workspace")

    # ------------------------------------------------------------------------------------------
    # State helpers
    # ------------------------------------------------------------------------------------------
    def object_pos(self, name):
        if name == "button":
            return np.array(self.sim.data.body_xpos[self.cap_body])
        return np.array(self.sim.data.body_xpos[self.body_id[name]])

    def eef_pos(self):
        return np.array(self.sim.data.site_xpos[self.robots[0].eef_site_id["right"]])

    def button_depression(self):
        return float(-self.sim.data.get_joint_qpos(self.press_joint))

    def is_grasping(self, name):
        if name not in self.objs or name == "button":
            return False
        return bool(self._check_grasp(gripper=self.robots[0].gripper, object_geoms=self.objs[name]))

    def target_pos(self, obj, mode):
        """World position for move_to(obj, mode): the object's anchor plus a fixed offset."""
        kind = "plate" if obj.startswith("plate") else "bowl" if obj.startswith("bowl") else obj
        return self.anchor[obj] + np.array(TARGETS[kind][mode], dtype=float)

    # ------------------------------------------------------------------------------------------
    # Counting (every control step)
    # ------------------------------------------------------------------------------------------
    def _post_action(self, action):
        reward, done, info = super()._post_action(action)
        if "button" in self.objs:
            self.press_counter.update(self.button_depression())
        for n, c in self.lift_counters.items():
            c.update(self.object_pos(n)[2] - self.rest_z[n])
        if "shaker" in self.objs:
            s = self.object_pos("shaker")
            for n, c in self.shake_counters.items():
                p = self.object_pos(n)
                over = np.linalg.norm(s[:2] - p[:2]) < PLATE[0]
                c.update(-(s[2] - p[2]), gate=over)
        info.update(self.counts())
        return reward, done, info

    def counts(self):
        """Achieved counts: target count plus counts on wrong objects."""
        t = self.task.task
        if t == "press_button":
            return {"count": self.press_counter.count, "wrong": 0}
        if t == "lift_bowl":
            return {"count": self.lift_counters["bowl"].count,
                    "wrong": sum(c.count for n, c in self.lift_counters.items() if n != "bowl")}
        return {"count": self.shake_counters["plate"].count,
                "wrong": sum(c.count for n, c in self.shake_counters.items() if n != "plate")}

    # ------------------------------------------------------------------------------------------
    # Success (VLA-REPLICA Table C.1 criteria)
    # ------------------------------------------------------------------------------------------
    def success_terms(self):
        c = self.counts()
        terms = {"count_ok": c["count"] == self.task.n and c["wrong"] == 0,
                 "home_ok": bool(np.linalg.norm(self.eef_pos() - self.home) < 0.05)}
        if self.task.task == "lift_bowl":
            terms["bowl_down"] = bool(abs(self.object_pos("bowl")[2] - self.rest_z["bowl"]) < 0.01)
        if self.task.task == "pour_pepper":
            s, p = self.object_pos("shaker"), self.object_pos("plate")
            up = self.sim.data.body_xmat[self.body_id["shaker"]].reshape(3, 3)[2, 2]
            terms["pepper_left"] = bool(s[1] - p[1] > PLATE[0] and abs(s[0] - p[0]) < PLATE[0])
            terms["pepper_upright"] = bool(up > 0.95 and abs(s[2] - self.rest_z["shaker"]) < 0.01)
        return terms

    def _check_success(self):
        return all(self.success_terms().values()) if self.home is not None else False

    def reward(self, action=None):
        return float(self._check_success())