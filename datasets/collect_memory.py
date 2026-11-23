"""
collect_memory.py: scripted expert demos for the VLA-REPLICA memory/counting tasks, recorded as
RAW TRACES in the same unified HDF5 format as collect_ntp.py.

  # watch one VLA-REPLICA variant (51-80) in the viewer
  python collect_memory.py --variants 77 --render

  # training demos (ID distribution), 50 per task as in the paper (512x512 images ON by default)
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
from contextlib import contextmanager
import json
import logging

import h5py
import numpy as np

from collect import TracedPrimitives
from seeding import SCHEMES, SeedSchedule
from collect_ntp import FORMAT, LIFT_DZ, save_raw_trace
from env import Primitives
from memory_env import MemoryTaskEnv, slot_names
from memory_tasks import TASKS, VARIANTS, count_error, parse_variant_ids, sample_training_task
from ntp_env import IMG_SIZE
from ntp_samples import MODES, PROG_ID, PROGRAMS
from ntp_tasks import N_SLOTS


class MemoryPrimitives(TracedPrimitives):
    """TracedPrimitives for the VLA-REPLICA counting tasks in raw_trace_v1 format.

    Adds:
    - move_to targets from the env's task geometry + home(),
    - per-call success flag `ok` on every event,
    - per-step program-vocabulary ids (`prog_id`) next to the event index (`event_id`).
    """

    @contextmanager
    def program(self, name, **args):
        if name not in PROG_ID:
            raise KeyError(f"program {name!r} is not in ntp_samples.PROGRAMS")
        with super().program(name, **args):
            eid = len(self.events) - 1
            ev = self.events[eid]
            ev["ok"] = None
            raised = True
            try:
                yield
                raised = False
            finally:
                if raised:
                    ev["ok"] = False
                elif ev["ok"] is None:
                    ev["ok"] = all(c["ok"] for c in self.events[eid + 1:] if c["parent"] == eid)

    def _set_ok(self, eid, ok):
        self.events[eid]["ok"] = bool(ok)
        return ok

    # Per-step logging: split base prog_id (event index) into event_id + vocabulary prog_id
    def _reset_trace(self):
        super()._reset_trace()
        self.log["event_id"] = []

    def _record(self, action):
        super()._record(action)
        eid = self.log["prog_id"][-1]
        self.log["event_id"].append(eid)
        self.log["prog_id"][-1] = PROG_ID[self.events[eid]["name"]] if eid >= 0 else -1

    # Leaf APIs
    def move_to(self, target, mode="above", **kw):
        pos = self.env.target_pos(target, mode)
        eid = len(self.events)
        pressing = target == "button" and mode == "press"
        c0 = self.env.press_counter.count if pressing else 0
        with self.program("move_to", obj=target, mode=mode):
            ok = Primitives.move_to(self, pos, **kw)
        if pressing:
            # The press target sits just inside the cap, so the arm stalls against it and never "reaches" it.
            # The move succeeded if the button registered the press.
            ok = ok or self.env.press_counter.count > c0
        if not ok:
            self.timeouts += 1
        return self._set_ok(eid, ok)

    def home(self, **kw):
        eid = len(self.events)
        with self.program("home"):
            ok = Primitives.move_to(self, self.env.home, **kw)
        if not ok:
            self.timeouts += 1
        return self._set_ok(eid, ok)

    def close_gripper(self, obj=None, **kw):
        eid = len(self.events)
        super().close_gripper(**kw)
        ok = self.env.is_grasping(obj) if obj is not None else True
        return self._set_ok(eid, ok)

    grasp = close_gripper

    def release(self, **kw):
        eid, held = len(self.events), self.held
        super().release(**kw)
        ok = held is None or not self.env.is_grasping(held)
        return self._set_ok(eid, ok)


# ------------------------------------------------------------------------------------------------
# Experts
# ------------------------------------------------------------------------------------------------

COUNT_SPEED = 0.5   # the counted motions (press / lift / shake) run at half speed so they read clearly


def expert_press_button(p, task):
    with p.program("press_button", n=task.n):
        p.close_gripper()                        # press with closed fingertips
        p.move_to("button", "above")
        for _ in range(task.n):
            c0 = p.env.press_counter.count
            eid = len(p.events)
            with p.program("press"):
                p.move_to("button", "press", tol=0.004, max_steps=120, speed=COUNT_SPEED)
                p.move_to("button", "above", speed=COUNT_SPEED)
            p._set_ok(eid, p.env.press_counter.count == c0 + 1)
        p.home()


def expert_lift_bowl(p, task):
    with p.program("lift_bowl", color=task.color, n=task.n):
        eid_grasp = len(p.events)
        with p.program("grasp", obj="bowl"):
            p.move_to("bowl", "above")
            p.move_to("bowl", "at", tol=0.005)
            p.close_gripper(obj="bowl")
        p._set_ok(eid_grasp, p.env.is_grasping("bowl"))

        for _ in range(task.n):
            c0 = p.env.lift_counters["bowl"].count
            eid_lift = len(p.events)
            with p.program("lift", obj="bowl"):
                p.move_to("bowl", "up", speed=COUNT_SPEED)
                p.move_to("bowl", "at", tol=0.005, speed=COUNT_SPEED)
            p._set_ok(eid_lift, p.env.lift_counters["bowl"].count == c0 + 1)

        p.release()
        p.move_to("bowl", "above")
        p.home()


def expert_pour_pepper(p, task):
    with p.program("pour_pepper", color=task.color, n=task.n):
        z0 = float(p.env.object_pos("shaker")[2])
        eid_pick = len(p.events)
        with p.program("pick", obj="shaker"):
            p.move_to("shaker", "above")
            p.move_to("shaker", "at", tol=0.005)
            p.close_gripper(obj="shaker")
            p.move_to("shaker", "above")
        lifted = float(p.env.object_pos("shaker")[2]) - z0 > LIFT_DZ
        p._set_ok(eid_pick, p.env.is_grasping("shaker") and lifted)

        p.move_to("plate", "over")
        for _ in range(task.n):
            c0 = p.env.shake_counters["plate"].count
            eid_shake = len(p.events)
            with p.program("shake"):
                p.move_to("plate", "shake", speed=COUNT_SPEED)
                p.move_to("plate", "over", speed=COUNT_SPEED)
            p._set_ok(eid_shake, p.env.shake_counters["plate"].count == c0 + 1)

        eid_place = len(p.events)
        with p.program("place_left"):
            p.move_to("plate", "left_above")
            p.move_to("plate", "left_at", tol=0.005)
            p.release()
            p.move_to("plate", "left_above")
        terms = p.env.success_terms()
        p._set_ok(eid_place, terms["pepper_left"] and terms["pepper_upright"])

        p.home()


EXPERTS = {"press_button": expert_press_button, "lift_bowl": expert_lift_bowl,
           "pour_pepper": expert_pour_pepper}


# ------------------------------------------------------------------------------------------------
# Collection
# ------------------------------------------------------------------------------------------------

def make_env(task, render=False, use_images=True, img_size=IMG_SIZE, cameras=("agentview",)):
    from robosuite_compat import suite
    ctrl = suite.load_composite_controller_config(controller="BASIC")
    return MemoryTaskEnv(task=task, robots="Sawyer", controller_configs=ctrl,
                         has_renderer=render, has_offscreen_renderer=use_images, use_camera_obs=use_images,
                         camera_names=list(cameras), camera_heights=img_size, camera_widths=img_size,
                         control_freq=20, horizon=100_000, ignore_done=True)


def run_episode(env, p, task, seed):
    np.random.seed(seed)
    env.set_task(task)
    p.reset()
    EXPERTS[task.task](p, task)
    ok = bool(env._check_success())
    p.events[0]["ok"] = ok  # root call
    p.finalize()
    return ok, env.counts(), env.success_terms()


def main():
    logging.getLogger("robosuite_logs").setLevel(logging.ERROR)

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--task", choices=TASKS, help="sample tasks from the training (ID) distribution")
    g.add_argument("--variants", help="VLA-REPLICA variant ids, e.g. 71-75 or 51,56,60")
    ap.add_argument("--demos", type=int, default=1,
                    help="demos in total (--task) or per variant (--variants)")
    ap.add_argument("--out", help="HDF5 output path (omit to just run / watch)")
    img_g = ap.add_mutually_exclusive_group()
    img_g.add_argument("--no-images", action="store_true", help="skip agentview frames (state-only trace)")
    img_g.add_argument("--images", action="store_true", help="record agentview RGB frames (on by default)")
    ap.add_argument("--img-size", type=int, default=IMG_SIZE)
    ap.add_argument("--n-slots", type=int, default=N_SLOTS, help="object slots (padded with obj_valid=0)")
    ap.add_argument("--render", action="store_true", help="open the MuJoCo viewer")
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--max-tries", type=int, default=5, help="attempts per demo before giving up")
    ap.add_argument("--seed-scheme", choices=SCHEMES, default="counter",
                    help="counter: one running seed counter (how the current datasets were made); task_block: "
                         "seeds per demo job, the same however the job list is split (datasets/seeding.py)")
    args = ap.parse_args()

    use_images = (not args.no_images) and (args.out is not None)

    rng = np.random.default_rng(args.seed0)
    if args.variants:
        jobs = [VARIANTS[v] for v in parse_variant_ids(args.variants) for _ in range(args.demos)]
    else:
        jobs = [sample_training_task(args.task, rng) for _ in range(args.demos)]
    kinds = {j.task for j in jobs}
    if args.out and len(kinds) > 1:
        ap.error("one task per output file (object slots differ between tasks)")

    env = make_env(jobs[0], render=args.render, use_images=use_images, img_size=args.img_size)
    p = MemoryPrimitives(env, obj_keys=slot_names(jobs[0].task), save_images=use_images)
    p.render = args.render

    f = h5py.File(args.out, "w") if args.out else None
    if f is not None:
        kind0 = jobs[0].task
        f.attrs.update(format=FORMAT, task_kind=kind0, root_program=kind0,
                       programs=json.dumps(PROGRAMS), modes=json.dumps(MODES), n_slots=args.n_slots,
                       camera=p.camera, img_size=args.img_size if use_images else 0,
                       task_file="", seed_scheme=args.seed_scheme, seed0=args.seed0)

    kept, tried = 0, 0
    seeds = SeedSchedule(args.seed_scheme, args.seed0)
    try:
        for j, job in enumerate(jobs):
            if job.task != env.task.task:          # object slots / observables differ per task kind
                env.close()
                env = make_env(job, render=args.render, use_images=use_images, img_size=args.img_size)
                p = MemoryPrimitives(env, obj_keys=slot_names(job.task), save_images=use_images)
                p.render = args.render
            seeds.start_task(j, max_attempts=args.max_tries)
            while seeds.has_next():
                seed = seeds.next()
                ok, counts, terms = run_episode(env, p, job, seed)
                tried += 1
                err = count_error(job, counts["count"])
                tag = f"variant {job.vid}" if job.vid > 0 else job.split
                print(f"[{tag}] {job.instruction}: count={counts['count']} (err {err:+d}) "
                      f"wrong={counts['wrong']} success={ok} {'' if ok else terms}", flush=True)
                if ok and f is not None:
                    ep_g = save_raw_trace(f, kept, p, job.to_dict(), seed, ok,
                                          valid=env.slot_valid, n_slots=args.n_slots)
                    ep_g.attrs.update(
                        task=job.task, task_kind=job.task, n=job.n, color=job.color,
                        split=job.split, variant=job.vid, instruction=job.instruction,
                        count=counts["count"],
                        task_id=f"{job.task}_{job.color or 'button'}_{job.n}",
                        terms=json.dumps(terms))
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