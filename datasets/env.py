import numpy as np
from robosuite_compat import suite
from robosuite.environments.base import REGISTERED_ENVS

from sawyer_fix import SawyerShoulderFix


# Set up simulation environment with MuJoCo and Sawyer arm
def make_env(env_name="Stack", render=False, cameras=("agentview",), img_size=256):
    ctrl = suite.load_composite_controller_config(controller="BASIC")
    # Built-in robosuite env with the Sawyer shoulder fix mixed in (see sawyer_fix.py)
    env_cls = type(f"{env_name}ShoulderFix", (SawyerShoulderFix, REGISTERED_ENVS[env_name]), {})
    env = env_cls(
        robots="Sawyer",
        controller_configs=ctrl,
        has_renderer=render,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names=list(cameras),
        camera_heights=img_size,
        camera_widths=img_size,
        control_freq=20,
        horizon=10_000,
        ignore_done=True,
        reward_shaping=False,
    )
    return env


# Robot primitive APIs
class Primitives:
    POS_SCALE = 0.05  # Meters per unit action

    def __init__(self, env, render=False, on_step=None):
        self.env = env
        self.render = render
        self.on_step = on_step
        self.grip = -1.0  # Current gripper command (-1 open, +1 closed)
        self.obs = env.reset()

    def reset(self):
        self.obs = self.env.reset()
        self.grip = -1.0
        return self.obs

    def _step(self, pos_delta=(0, 0, 0)):
        # OSC_POSE action is 7D: [dx, dy, dz, droll, dpitch, dyaw, gripper]
        a = np.zeros(7)
        a[:3] = pos_delta
        a[6] = self.grip
        self.obs, _, _, _ = self.env.step(a)
        if self.render:
            self.env.render()
        if self.on_step:
            self.on_step(self.obs, a)

    @property
    def eef_pos(self):
        return self.obs["robot0_eef_pos"]

    # Primitives
    def move_to(self, target, tol=0.01, max_steps=150, kp=1.5, speed=1.0):
        """speed scales both the gain and the per-step action limit (0.5 = half speed)."""
        target = np.asarray(target, dtype=float)
        for _ in range(max_steps):
            err = target - self.eef_pos
            if np.linalg.norm(err) < tol:
                return True
            # Position deltas are in [-1, 1], 1.0 corresponds to 0.05m by default
            self._step(np.clip(speed * kp * err / self.POS_SCALE, -speed, speed))
        return False  # Timed out

    def grasp(self, steps=15):
        self.grip = 1.0
        for _ in range(steps):
            self._step()

    def release(self, steps=15):
        self.grip = -1.0
        for _ in range(steps):
            self._step()

    # Composite primitives
    def pick(self, obj_pos, hover=0.12):
        self.release()
        self.move_to(obj_pos + [0, 0, hover])
        self.move_to(obj_pos, tol=0.005)
        self.grasp()
        self.move_to(obj_pos + [0, 0, hover])

    def place(self, target_pos, hover=0.12):
        self.move_to(target_pos + [0, 0, hover])
        self.move_to(target_pos, tol=0.005)
        self.release()
        self.move_to(target_pos + [0, 0, hover])


# Test stacking cube A on cube B
if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Scripted pick-and-stack of cube A onto cube B.")
    ap.add_argument("--render", action="store_true", help="open the MuJoCo viewer")
    args = ap.parse_args()

    env = make_env("Stack", render=args.render)
    p = Primitives(env, render=args.render)

    obs = p.reset()
    a_pos = np.array(obs["cubeA_pos"])
    b_pos = np.array(obs["cubeB_pos"])

    p.pick(a_pos)
    p.place(b_pos + [0, 0, 0.045])  # Cube height above B's center

    print("Success:", env._check_success())
    if args.render:
        input("Press Enter to close the viewer...")
