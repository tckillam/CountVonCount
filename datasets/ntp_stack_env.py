"""
ntp_stack_env.py: 8-cube NTP block-stacking environment for robosuite + Sawyer.

Scene layout (cube size, workspace) and tasks come from stack_2000.json.
Call env.set_task("stack_17") BEFORE env.reset().
Success = every end_constraint (src on_top target) holds.
Default camera frames are 512x512 (the raw-trace image size used for the DeltaTok memory tokens).
"""
import numpy as np

from robosuite_compat import suite as _suite
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.models.arenas import TableArena
from robosuite.models.objects import BoxObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.observables import Observable, sensor

from sawyer_fix import SawyerShoulderFix

from ntp_stack_tasks import load_task_file, sample_layout, check_constraints

PALETTE = [(0.9, 0.1, 0.1, 1), (0.1, 0.3, 0.9, 1), (0.1, 0.7, 0.2, 1), (0.95, 0.85, 0.1, 1),
           (0.6, 0.2, 0.8, 1), (0.95, 0.5, 0.1, 1), (0.1, 0.8, 0.8, 1), (0.9, 0.4, 0.7, 1)]
IMG_SIZE = 512


class NTPStackEnv(SawyerShoulderFix, ManipulationEnv):
    def __init__(self, task_file, min_sep=0.10, margin=0.03, workspace_scale=1.0,
                 random_yaw=False, use_object_obs=True, **kwargs):
        # Everything _load_model needs must exist BEFORE super().__init__
        self.spec = load_task_file(task_file)
        self.tasks = {t["id"]: t for t in self.spec["tasks"]}
        objs = self.spec["scene"]["objects"]
        self.cube_names = [o["name"] for o in objs]
        self.cube_half = objs[0]["scale"][0] / 2.0  # 0.05 m cubes -> 0.025 half-extent
        ws = self.spec["scene"]["workspace"]
        self.xlim = [v * workspace_scale for v in ws["xlim"]]
        self.ylim = [v * workspace_scale for v in ws["ylim"]]
        self.min_sep, self.margin, self.random_yaw = min_sep, margin, random_yaw
        self.table_full_size = (0.8, 0.8, 0.05)
        self.table_offset = np.array((0, 0, 0.8))
        self.task = None
        self.use_object_obs = use_object_obs
        kwargs.setdefault("robots", "Sawyer")
        kwargs.setdefault("camera_heights", IMG_SIZE)
        kwargs.setdefault("camera_widths", IMG_SIZE)
        super().__init__(**kwargs)

    # Task selection (call BEFORE reset)
    def set_task(self, task):
        self.task = self.tasks[task] if isinstance(task, str) else task

    # Model
    def _load_model(self):
        super()._load_model()
        xpos = self.robots[0].robot_model.base_xpos_offset["table"](self.table_full_size[0])
        self.robots[0].robot_model.set_base_xpos(xpos)
        arena = TableArena(table_full_size=self.table_full_size,
                           table_friction=(1, 5e-3, 1e-4), table_offset=self.table_offset)
        arena.set_origin([0, 0, 0])
        h = self.cube_half
        self.cubes = {
            n: BoxObject(name=n, size=[h, h, h], rgba=PALETTE[i % len(PALETTE)],
                         density=500, friction=(2.0, 0.005, 0.0001))
            for i, n in enumerate(self.cube_names)}
        self.model = ManipulationTask(
            mujoco_arena=arena, mujoco_robots=[r.robot_model for r in self.robots],
            mujoco_objects=list(self.cubes.values()))

    def _setup_references(self):
        super()._setup_references()
        self.body_id = {n: self.sim.model.body_name2id(o.root_body)
                        for n, o in self.cubes.items()}

    def _setup_observables(self):
        observables = super()._setup_observables()
        if not self.use_object_obs:
            return observables
        for name in self.cubes:
            def make(nm):
                @sensor(modality="object")
                def fn(obs_cache):
                    return np.array(self.sim.data.body_xpos[self.body_id[nm]])
                fn.__name__ = f"{nm}_pos"
                return fn
            s = make(name)
            observables[s.__name__] = Observable(
                name=s.__name__, sensor=s, sampling_rate=self.control_freq)
        return observables

    # Reset
    def _reset_internal(self):
        super()._reset_internal()
        xy = sample_layout(self.cube_names, self.xlim, self.ylim,
                           self.min_sep, self.margin)          # uses global np.random
        z = self.table_offset[2] + self.cube_half + 0.001
        for n, obj in self.cubes.items():
            yaw = np.random.uniform(-np.pi, np.pi) if self.random_yaw else 0.0
            quat = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
            self.sim.data.set_joint_qpos(
                obj.joints[0], np.concatenate([[xy[n][0], xy[n][1], z], quat]))
        self.sim.forward()

    # Success
    def cube_positions(self):
        return {n: np.array(self.sim.data.body_xpos[self.body_id[n]]) for n in self.cubes}

    def is_grasping(self, name):
        """Both fingerpads touch cube `name` (used for the per-call `ok` flag of grip / pick)."""
        return bool(self._check_grasp(gripper=self.robots[0].gripper, object_geoms=self.cubes[name]))

    def _check_success(self):
        if self.task is None:
            return False
        return check_constraints(self.cube_positions(), self.task["end_constraints"],
                                 cube=2 * self.cube_half)

    def reward(self, action=None):
        return float(self._check_success())
