"""
collect_memory.py: scripted expert demos for the VLA-REPLICA memory/counting tasks, recorded with an
NTP-style program trace in the same HDF5 format as collect.py.

  # watch one VLA-REPLICA variant (51-80) in the viewer
  python collect_memory.py --variants 77 --render

  # training demos (ID distribution), 50 per task as in the paper
  python collect_memory.py --task press_button --demos 50 --out button_train.h5
  python collect_memory.py --task lift_bowl    --demos 50 --out bowl_train.h5
  python collect_memory.py --task pour_pepper  --demos 50 --out pepper_train.h5

  # one demo of every OOD variant of a task (e.g. as one-shot task specs for evaluation)
  python collect_memory.py --variants 76-80 --out button_ood.h5

Program hierarchies (leaves are robot APIs move_to(obj, mode) / grip / release / home):

  press_button(n): grip, move_to(button, above), press x n, home
      press:       move_to(button, press), move_to(button, above)
  lift_bowl(n):    grasp(bowl), lift x n, release, move_to(bowl, above), home
      grasp:       move_to(bowl, above), move_to(bowl, at), grip
      lift:        move_to(bowl, up), move_to(bowl, at)
  pour_pepper(n):  pick(shaker), move_to(plate, over), shake x n, place_left, home
      pick:        move_to(shaker, above), move_to(shaker, at), grip, move_to(shaker, above)
      shake:       move_to(plate, shake), move_to(plate, over)
      place_left:  move_to(plate, left_above), move_to(plate, left_at), release, move_to(plate, left_above)

Each repeated sub-program (press / lift / shake) starts and ends in the same state, so a memory-less
policy cannot tell how many it has done. That is what these tasks test.
"""
import argparse
import json

import h5py
import numpy as np

from collect import TracedPrimitives, save_episode
from env import Primitives
from memory_env import MemoryTaskEnv, slot_names
from memory_tasks import TASKS, VARIANTS, count_error, parse_variant_ids, sample_training_task


class MemoryPrimitives(TracedPrimitives):
    """TracedPrimitives whose move_to targets come from the env's task geometry, plus home()."""

    def move_to(self, target, mode="above", **kw):
        pos = self.env.target_pos(target, mode)
        with self.program("move_to", obj=target, mode=mode):
            ok = Primitives.move_to(self, pos, **kw)
        if not ok:
            self.timeouts += 1
        return ok

    def home(self, **kw):
        with self.program("home"):
            ok = Primitives.move_to(self, self.env.home, **kw)
        if not ok:
            self.timeouts += 1
        return ok


# ------------------------------------------------------------------------------------------------
# Experts
# ------------------------------------------------------------------------------------------------

COUNT_SPEED = 0.5   # the counted motions (press / lift / shake) run at half speed so they read clearly


def expert_press_button(p, task):
    with p.program("press_button", n=task.n):
        p.close_gripper()                        # press with closed fingertips
        p.move_to("button", "above")
        for _ in range(task.n):
            with p.program("press"):
                p.move_to("button", "press", tol=0.004, max_steps=120, speed=COUNT_SPEED)
                p.move_to("button", "above", speed=COUNT_SPEED)
        p.home()


def expert_lift_bowl(p, task):
    with p.program("lift_bowl", color=task.color, n=task.n):
        with p.program("grasp", obj="bowl"):
            p.move_to("bowl", "above")
            p.move_to("bowl", "at", tol=0.005)
            p.close_gripper()
        for _ in range(task.n):
            with p.program("lift", obj="bowl"):
                p.move_to("bowl", "up", speed=COUNT_SPEED)
                p.move_to("bowl", "at", tol=0.005, speed=COUNT_SPEED)
        p.release()
        p.move_to("bowl", "above")
        p.home()


def expert_pour_pepper(p, task):
    with p.program("pour_pepper", color=task.color, n=task.n):
        with p.program("pick", obj="shaker"):
            p.move_to("shaker", "above")
            p.move_to("shaker", "at", tol=0.005)
            p.close_gripper()
            p.move_to("shaker", "above")
        p.move_to("plate", "over")
        for _ in range(task.n):
            with p.program("shake"):
                p.move_to("plate", "shake", speed=COUNT_SPEED)
                p.move_to("plate", "over", speed=COUNT_SPEED)
        with p.program("place_left"):
            p.move_to("plate", "left_above")
            p.move_to("plate", "left_at", tol=0.005)
            p.release()
            p.move_to("plate", "left_above")
        p.home()


EXPERTS = {"press_button": expert_press_button, "lift_bowl": expert_lift_bowl,
           "pour_pepper": expert_pour_pepper}


# ------------------------------------------------------------------------------------------------
# Collection
# ------------------------------------------------------------------------------------------------

def make_env(task, render=False, images=False, img_size=128, cameras=("agentview",)):
    from robosuite_compat import suite
    ctrl = suite.load_composite_controller_config(controller="BASIC")
    return MemoryTaskEnv(task=task, robots="Sawyer", controller_configs=ctrl,
                         has_renderer=render, has_offscreen_renderer=images, use_camera_obs=images,
                         camera_names=list(cameras), camera_heights=img_size, camera_widths=img_size,
                         control_freq=20, horizon=100_000, ignore_done=True)


def run_episode(env, p, task, seed):
    np.random.seed(seed)
    env.set_task(task)
    p.reset()
    EXPERTS[task.task](p, task)
    p.finalize()
    return env._check_success(), env.counts(), env.success_terms()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--task", choices=TASKS, help="sample tasks from the training (ID) distribution")
    g.add_argument("--variants", help="VLA-REPLICA variant ids, e.g. 71-75 or 51,56,60")
    ap.add_argument("--demos", type=int, default=1,
                    help="demos in total (--task) or per variant (--variants)")
    ap.add_argument("--out", help="HDF5 output path (omit to just run / watch)")
    ap.add_argument("--images", action="store_true", help="also record agentview RGB frames")
    ap.add_argument("--render", action="store_true", help="open the MuJoCo viewer")
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--max-tries", type=int, default=5, help="attempts per demo before giving up")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed0)
    if args.variants:
        jobs = [VARIANTS[v] for v in parse_variant_ids(args.variants) for _ in range(args.demos)]
    else:
        jobs = [sample_training_task(args.task, rng) for _ in range(args.demos)]
    kinds = {j.task for j in jobs}
    if args.out and len(kinds) > 1:
        ap.error("one task per output file (object slots differ between tasks)")

    env = make_env(jobs[0], render=args.render, images=args.images)
    p = MemoryPrimitives(env, obj_keys=slot_names(jobs[0].task), save_images=args.images)
    p.render = args.render
    f = h5py.File(args.out, "w") if args.out else None
    kept, tried, seed = 0, 0, args.seed0
    try:
        for job in jobs:
            if job.task != env.task.task:          # object slots / observables differ per task kind
                env.close()
                env = make_env(job, render=args.render, images=args.images)
                p = MemoryPrimitives(env, obj_keys=slot_names(job.task), save_images=args.images)
                p.render = args.render
            for _ in range(args.max_tries):
                ok, counts, terms = run_episode(env, p, job, seed)
                tried += 1
                err = count_error(job, counts["count"])
                tag = f"variant {job.vid}" if job.vid > 0 else job.split
                print(f"[{tag}] {job.instruction}: count={counts['count']} (err {err:+d}) "
                      f"wrong={counts['wrong']} success={ok} {'' if ok else terms}")
                if ok and f is not None:
                    save_episode(f, kept, p, job.to_dict(), seed, ok)
                    f[f"ep_{kept:05d}"].attrs.update(
                        task=job.task, n=job.n, color=job.color, split=job.split, variant=job.vid,
                        instruction=job.instruction, count=counts["count"],
                        task_id=f"{job.task}_{job.color or 'button'}_{job.n}",
                        terms=json.dumps(terms))
                seed += 1
                if ok:
                    kept += 1
                    break
        print(f"kept {kept} / {tried} attempts")
        if args.render:
            input("Press Enter to close the viewer...")
    finally:
        if f is not None:
            f.close()


if __name__ == "__main__":
    main()
