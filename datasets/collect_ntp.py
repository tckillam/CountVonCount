"""
collect_ntp.py: generate expert demos for the three NTP tasks (stacking, sorting, cleanup) as RAW TRACES.

  python collect_ntp.py --task stacking --split train --out stack_train.h5
  python collect_ntp.py --task stacking --split test  --out stack_test.h5   --max-tasks 50
  python collect_ntp.py --task sorting  --split train --out sort_train.h5          # 4 tasks x 125 demos
  python collect_ntp.py --task sorting  --split test  --out sort_test.h5    --max-tasks 100 --demos-per-task 1
  python collect_ntp.py --task cleanup  --split train --out cleanup_train.h5

  # watch one demo in the MuJoCo viewer (nothing saved)
  python collect_ntp.py --task sorting --max-tasks 1 --demos-per-task 1 --no-images --render

Program hierarchies (leaf APIs: move_to(obj, mode), grip, release):
  block_stacking -> pick_and_place(obj, dest) -> pick(obj) + place(dest)
  object_sorting -> pick_and_drop(obj, tray)  -> pick(obj) + drop(tray)
  table_cleanup  -> pick_and_place(bowl, bin | previous bowl) ..., then pick_and_drop(fork, top bowl) ...
    pick  = [release if closed], move_to(obj, safe), move_to(obj, above), move_to(obj, at), grip, move_to(obj, safe)
    place = move_to(dest, safe), move_to(dest, stack), release, move_to(dest, safe)
    drop  = move_to(dest, safe), move_to(dest, over),  release, move_to(dest, safe)

The raw trace is the single source of truth (see docs/datasets.md). Baseline NTP and
CountVonCount each derive their own training samples from it (ntp_samples.py). One group `ep_XXXXX` per kept
episode, T = n_steps, every per-step array has T+1 rows (the last row is the terminal obs with a zero action):

  action     (T+1, 7)            float32
  obj_pos    (T+1, N, 3)         float32  world frame, N = --n-slots (16), ordered as attrs obj_keys
  obj_valid  (T+1, N)            bool     False for padded slots and objects absent from this episode
  eef_pos    (T+1, 3)            float32
  grip       (T+1,)              float32  gripper command in effect before step t (-1 open, +1 closed)
  prog_id    (T+1,)              int64    program-vocabulary id of the innermost active call (-1 = none)
  event_id   (T+1,)              int64    index into events/ of the innermost active call (-1 = none)
  image      (T+1, S, S, 3)      uint8    agentview RGB, S = --img-size (512); omitted with --no-images
  events/{name, args, parent, depth, start, end, ok, prog_id}   one row per call, in call order

The program vocabulary (`programs`) and the move_to mode vocabulary (`modes`) are stored as JSON file attrs.

Images are ON by default because the CountVonCount memory (DeltaTok) needs them. At 512x512 a frame is
786 KB raw, about 475 MB per ~600-step episode before gzip; use --no-images for state-only runs.
"""
import argparse
import json
import os
from contextlib import contextmanager, nullcontext

import numpy as np
import h5py

from collect import TracedPrimitives, _jsonable
from seeding import SCHEMES, SeedSchedule
from env import Primitives
from ntp_samples import PROGRAMS, PROG_ID, MODES
from ntp_env import NTPEnv, IMG_SIZE
from ntp_tasks import DEFAULTS, N_SLOTS, ROOT_PROGRAM, TASK_KINDS, default_split, is_container, \
    load_tasks, pad_slots, slot_names

TABLE_Z = 0.8
# Transit height is DYNAMIC: tallest other object + SAFE_CLEARANCE, floored at SAFE_Z.
# A fixed height can't work for 8 cubes: a 7-cube tower's top cube centre is at TABLE_Z + 0.325
# (~1.125), above the old fixed SAFE_Z of 1.08, so the arm drove straight into tall towers.
# Clearance 0.09 => carried cube bottom is ~4 cm above the tallest tower top.
SAFE_Z = TABLE_Z + 0.15
SAFE_CLEARANCE = 0.09
LIFT_DZ = 0.02    # pick counts as ok if the grasped object rose at least this much
ABOVE_TOL = 0.004  # sorting / clean-up: xy alignment over the object before descending (stacking keeps 1 cm)
FORMAT = "raw_trace_v1"


def make_env(kind, use_images, task_file=None, img_size=IMG_SIZE, cameras=("agentview",), min_sep=None,
             render=False):
    from robosuite_compat import suite
    ctrl = suite.load_composite_controller_config(controller="BASIC")
    return NTPEnv(kind=kind, task_file=task_file, min_sep=min_sep, robots="Sawyer", controller_configs=ctrl,
                  has_renderer=render, has_offscreen_renderer=use_images,
                  use_camera_obs=use_images, camera_names=list(cameras),
                  camera_heights=img_size, camera_widths=img_size,
                  control_freq=20, horizon=100_000, ignore_done=True)


class NTPPrimitives(TracedPrimitives):
    """TracedPrimitives for the NTP tasks. Adds
    - move_to heights from the env's geometry (objects of different sizes, containers),
    - drop / pick_and_drop (sorting and clean-up),
    - a per-call success flag `ok` on every event,
    - per-step program-vocabulary ids (`prog_id`) next to the event index (`event_id`).

    ok semantics: move_to = reached the target within tolerance; grip = both fingerpads on the held object;
    release = held object no longer grasped; pick = object grasped and lifted; place / drop / pick_and_place /
    pick_and_drop = the object's success constraint holds (on_top / in); root = every constraint holds (set by
    the caller after the episode). A call without an explicit rule is ok iff all of its children are ok;
    a call that raised is not ok.

    above_tol: tolerance of move_to(obj, "above") before the grasp descent (None = default 1 cm). The open
    fingers leave only a few mm around a 4 cm object, so sorting / clean-up use ABOVE_TOL."""

    def __init__(self, env, *args, above_tol=None, **kwargs):
        self.above_tol = above_tol
        super().__init__(env, *args, **kwargs)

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

    # Per-step logging: base logs the innermost event index under prog_id; split it into event_id + prog_id
    def _reset_trace(self):
        super()._reset_trace()
        self.log["event_id"] = []

    def _record(self, action):
        super()._record(action)
        eid = self.log["prog_id"][-1]
        self.log["event_id"].append(eid)
        self.log["prog_id"][-1] = PROG_ID[self.events[eid]["name"]] if eid >= 0 else -1

    # Leaf API. Each method's own event is the first one appended during the call.
    def move_to(self, target, mode="above", **kw):
        obj = np.array(self.obs[f"{target}_pos"])
        if mode == "safe":  # same xy as the target, at the dynamic safe height
            pos = np.array([obj[0], obj[1], self._safe_height()])
            pos[:2] -= self.held_offset[:2]       # put the held object (not the eef) over the target
            kw.setdefault("max_steps", 300)       # long lateral / vertical transits
        else:
            pos = obj + [0, 0, self.env.mode_dz(target, mode, self.held)]
            if mode in ("stack", "over"):
                pos = pos - self.held_offset      # held object's centre lands where intended
            if mode == "above" and self.above_tol is not None:
                kw.setdefault("tol", self.above_tol)  # align in xy before descending between the fingers
        eid = len(self.events)
        with self.program("move_to", obj=target, mode=mode):
            ok = Primitives.move_to(self, pos, **kw)
        if not ok:
            self.timeouts += 1
        return self._set_ok(eid, ok)

    def close_gripper(self, **kw):
        eid = len(self.events)
        super().close_gripper(**kw)
        self._set_ok(eid, self.held is not None and self.env.is_grasping(self.held))

    grasp = close_gripper

    def release(self, **kw):
        eid, held = len(self.events), self.held
        super().release(**kw)
        self._set_ok(eid, held is None or not self.env.is_grasping(held))

    # Composite programs
    def pick(self, obj):
        eid, z0 = len(self.events), float(self.obs[f"{obj}_pos"][2])
        super().pick(obj)
        lifted = float(self.obs[f"{obj}_pos"][2]) - z0 > LIFT_DZ
        self._set_ok(eid, self.env.is_grasping(obj) and lifted)

    def place(self, dest):
        eid, held = len(self.events), self.held
        super().place(dest)
        self._set_ok(eid, held is not None and self.env.src_ok(held))

    def pick_and_place(self, obj, dest):
        eid = len(self.events)
        super().pick_and_place(obj, dest)
        self._set_ok(eid, self.env.src_ok(obj))

    def drop(self, dest):
        eid, held = len(self.events), self.held
        with self.program("drop", dest=dest):
            self.move_to(dest, "safe")       # lateral transit with the object
            self._measure_held_offset()      # re-measure: the object may have shifted in the hand
            self.move_to(dest, "over")       # down to just above the target / container contents
            self.release()
            self.held, self.held_offset = None, np.zeros(3)
            self.move_to(dest, "safe")       # straight up
        self._set_ok(eid, held is not None and self.env.src_ok(held))

    def pick_and_drop(self, obj, dest):
        eid = len(self.events)
        with self.program("pick_and_drop", obj=obj, dest=dest):
            self.pick(obj)
            self.drop(dest)
        self._set_ok(eid, self.env.src_ok(obj))


def run_expert(p, kind, goals, check=None):
    """Root program. goals = [(program, src, dest), ...] executed in order. check(src) -> bool is called after
    each goal; if it returns False the episode is abandoned early (it can't succeed)."""
    with p.program(ROOT_PROGRAM[kind], goals=[list(g) for g in goals]):
        for prog, src, dest in goals:
            getattr(p, prog)(src, dest)
            if check is not None and not check(src):
                break


def save_raw_trace(f, idx, p, spec, seed, success, valid=None, n_slots=N_SLOTS):
    """Write one episode in the raw-trace format (module docstring). `valid` (len(obj_keys),) marks the slots
    present this episode. Returns the new group."""
    log, T1 = p.log, p.n_steps + 1
    for k, v in log.items():
        if k == "image_sparse":                # decision capture: sparse dict, see below
            continue
        assert len(v) == T1, f"{k}: {len(v)} rows, expected n_steps + 1 = {T1}"
    obj_pos, obj_valid = pad_slots(np.asarray(log["obj_pos"]), n_slots, valid)

    g = f.create_group(f"ep_{idx:05d}")
    g.attrs.update(seed=seed, success=bool(success), spec=json.dumps(spec, default=_jsonable),
                   n_steps=p.n_steps, obj_keys=",".join(slot_names(p.obj_keys, n_slots)),
                   n_objs=int(obj_valid[0].sum()), move_timeouts=p.timeouts)
    z = dict(compression="gzip")
    g.create_dataset("action", data=np.asarray(log["action"], np.float32), **z)
    g.create_dataset("obj_pos", data=obj_pos, **z)
    g.create_dataset("obj_valid", data=obj_valid, **z)
    g.create_dataset("eef_pos", data=np.asarray(log["eef_pos"], np.float32), **z)
    g.create_dataset("grip", data=np.asarray(log["grip"], np.float32), **z)
    g.create_dataset("prog_id", data=np.asarray(log["prog_id"], np.int64), **z)
    g.create_dataset("event_id", data=np.asarray(log["event_id"], np.int64), **z)
    if "image" in log:
        img = np.asarray(log["image"], np.uint8)
        g.create_dataset("image", data=img, chunks=(1, *img.shape[1:]),  # one frame per chunk
                         compression="gzip", compression_opts=4)
    if "image_sparse" in log:                      # --capture decision: blanks at uncaptured steps,
        S = log["image_sparse"][next(iter(log["image_sparse"]))].shape  # image_captured says which
        img = np.zeros((T1, *S), np.uint8)         # frames are real; the rest compress to ~nothing
        mask = np.zeros(T1, bool)
        for step, fr in log["image_sparse"].items():
            img[step], mask[step] = fr, True
        g.create_dataset("image", data=img, chunks=(1, *img.shape[1:]),
                         compression="gzip", compression_opts=4)
        g.create_dataset("image_captured", data=mask, compression="gzip")

    ev, E = g.create_group("events"), p.events
    ev.create_dataset("name", data=np.array([e["name"] for e in E], dtype="S"))
    ev.create_dataset("args", data=np.array([json.dumps(e["args"], default=_jsonable) for e in E], dtype="S"))
    for k in ("parent", "depth", "start", "end"):
        ev.create_dataset(k, data=np.array([e[k] for e in E], np.int64))
    ev.create_dataset("ok", data=np.array([e["ok"] for e in E], bool))
    ev.create_dataset("prog_id", data=np.array([PROG_ID[e["name"]] for e in E], np.int64))
    return g


def main():
    import logging
    logging.getLogger("robosuite_logs").setLevel(logging.ERROR)  # hide the per-reset warnings

    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="stacking", choices=TASK_KINDS)
    ap.add_argument("--tasks", default=None, help="stacking task file (default: stack_2000.json)")
    ap.add_argument("--split", default="train", choices=["train", "test"])
    ap.add_argument("--split-file", default=None, help="default: stack_split.json / sort_split.json / ...")
    ap.add_argument("--n-train", type=int, default=None, help="tasks in the train split (not for sorting)")
    ap.add_argument("--demos-per-task", type=int, default=None)
    ap.add_argument("--max-tasks", type=int, default=None)
    ap.add_argument("--task-id", action="append", help="run only these task ids (repeatable), e.g. cleanup_150")
    ap.add_argument("--min-sep", type=float, default=None,
                    help="min object-centre spacing (default 0.10 stacking, 0.12 otherwise: open fingers reach ~5 cm sideways)")
    ap.add_argument("--verbose", action="store_true", help="print every failed attempt")
    ap.add_argument("--no-images", action="store_true", help="skip agentview frames (state-only trace)")
    ap.add_argument("--capture", choices=["all", "decision"], default="all",
                    help="decision: store frames only at call starts/ends + lags 5..45 (5-step grid) — "
                         "~5x smaller; every (t-k, t) pair for k in 5..45 stays tokenizable. "
                         "Ignored with --no-images.")
    ap.add_argument("--img-size", type=int, default=IMG_SIZE)
    ap.add_argument("--n-slots", type=int, default=N_SLOTS, help="object slots (padded with obj_valid=0)")
    ap.add_argument("--out", help="HDF5 output path (required unless --render)")
    ap.add_argument("--render", action="store_true", help="open the MuJoCo viewer (--out optional)")
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--seed-scheme", choices=SCHEMES, default="counter",
                    help="counter: one running seed counter (how the current datasets were made); task_block: "
                         "seeds per task, the same however the run is split (datasets/seeding.py)")
    args = ap.parse_args()
    if not args.out and not args.render:
        ap.error("--out is required unless --render is given")
    kind, defaults = args.task, DEFAULTS[args.task]
    use_images = not args.no_images
    split_file = args.split_file or defaults["split_file"]
    demos_per_task = args.demos_per_task or defaults["demos_per_task"]

    spec = load_tasks(kind, args.tasks)
    if os.path.exists(split_file):  # Reuse so the whole team shares one split
        split = json.load(open(split_file))
    else:
        split = default_split(kind, spec, n_train=args.n_train)
        json.dump(split, open(split_file, "w"))
        print(f"wrote {split_file}")
    ids = args.task_id or split[args.split][: args.max_tasks]

    env = make_env(kind, use_images, task_file=args.tasks, img_size=args.img_size, min_sep=args.min_sep,
                   render=args.render)
    p = NTPPrimitives(env, obj_keys=env.slots, save_images=use_images, capture=args.capture,
                      safe_z=SAFE_Z, safe_clearance=SAFE_CLEARANCE,
                      above_tol=None if kind == "stacking" else ABOVE_TOL)
    p.render = args.render

    kept, tried = 0, 0
    seeds = SeedSchedule(args.seed_scheme, args.seed0, limit=args.seed0 + 50 * len(ids) * demos_per_task)
    task_index = {t: i for i, t in enumerate(split["train"] + split["test"])}   # fixed, shared split file
    fail_by_len = {}
    fail_at = {}          # (n_goals, index of first failed goal) -> count; "final" = all done, last check failed
    state = {}

    def check(src):
        ok = env.src_ok(src)
        if not ok:
            state["failed"] = src
        return ok
    with (h5py.File(args.out, "w") if args.out else nullcontext()) as f:
        # File-level metadata as attrs only: readers iterate the top-level groups as episodes.
        if f is not None:
            f.attrs.update(format=FORMAT, task_kind=kind, root_program=ROOT_PROGRAM[kind],
                           programs=json.dumps(PROGRAMS), modes=json.dumps(MODES), n_slots=args.n_slots,
                           camera=p.camera, img_size=args.img_size if use_images else 0,
                           task_file=os.path.basename(args.tasks) if args.tasks else "",
                           seed_scheme=args.seed_scheme, seed0=args.seed0)
        for tid in ids:
            got = 0
            if args.seed_scheme == "task_block" and tid not in task_index:
                raise SystemExit(f"{tid} is not in {split_file}: task_block seeds need its position there")
            seeds.start_task(task_index.get(tid, 0))
            while got < demos_per_task and seeds.has_next():
                seed = seeds.next()
                np.random.seed(seed)
                env.set_task(tid)        # samples present objects, goal order and constraints
                p.reset()
                state.clear()
                goals = list(env.goals)
                run_expert(p, kind, goals, check=check)
                ok = bool(env._check_success())
                p.events[0]["ok"] = ok  # root call
                p.finalize()
                tried += 1
                fail_by_len.setdefault(len(goals), [0, 0])[1] += 1
                print(f"{tid} seed {seed}: success={ok} goals={len(goals)} steps={p.n_steps} "
                      f"timeouts={p.timeouts}", flush=True)
                if ok:
                    if f is not None:
                        ep_spec = dict(task_id=tid, goals=goals, constraints=env.constraints, present=env.present)
                        g = save_raw_trace(f, kept, p, ep_spec, seed, ok, valid=env.slot_valid,
                                           n_slots=args.n_slots)
                        g.attrs.update(task_id=tid, split=args.split, n_goals=len(goals), task_kind=kind,
                                       n_graspable=sum(not is_container(n) for n in env.present))
                    fail_by_len[len(goals)][0] += 1
                    kept += 1
                    got += 1
                else:
                    srcs = [s for _, s, _ in goals]
                    gi = srcs.index(state["failed"]) if "failed" in state else "final"
                    fail_at[(len(goals), gi)] = fail_at.get((len(goals), gi), 0) + 1
                    if args.verbose:
                        print(f"  FAIL {tid}: {len(goals)} goals, first bad goal idx={gi}, "
                              f"move timeouts={p.timeouts}")
            if got and kept % 20 == 0:
                print(f"  {kept} demos kept / {tried} attempts")
    print(f"kept {kept} / {tried} attempts ({kept / max(tried, 1):.0%} expert success)")
    for n, (ok, tot) in sorted(fail_by_len.items()):
        print(f"  {n} goals: {ok}/{tot} succeeded")
    print("failures by (n_goals, first failed goal idx):", dict(sorted(fail_at.items(), key=str)))
    if args.render:
        input("Press Enter to close the viewer...")


if __name__ == "__main__":
    main()
