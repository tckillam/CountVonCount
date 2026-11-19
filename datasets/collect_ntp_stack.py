"""
collect_ntp_stack.py: generate NTP block-stacking demos from stack_2000.json as RAW TRACES.

  python collect_ntp_stack.py --tasks stack_2000.json --split train --out stack_train.h5
  python collect_ntp_stack.py --tasks stack_2000.json --split test  --out stack_test.h5 --max-tasks 50

The raw trace is the single source of truth (see DatasetFormatSuggestion.md). Baseline NTP and
CountVonCount each derive their own training samples from it. One group `ep_XXXXX` per kept episode,
T = n_steps, every per-step array has T+1 rows (the last row is the terminal obs with a zero action):

  action     (T+1, 7)            float32
  obj_pos    (T+1, N, 3)         float32  world frame, N = --n-slots (8), ordered as attrs obj_keys
  obj_valid  (T+1, N)            bool     False for padded (absent) slots
  eef_pos    (T+1, 3)            float32
  grip       (T+1,)              float32  gripper command (-1 open, +1 closed)
  prog_id    (T+1,)              int64    program-vocabulary id of the innermost active call (-1 = none)
  event_id   (T+1,)              int64    index into events/ of the innermost active call (-1 = none)
  image      (T+1, S, S, 3)      uint8    agentview RGB, S = --img-size (512); omitted with --no-images
  events/{name, args, parent, depth, start, end, ok, prog_id}   one row per call, in call order

The program vocabulary (`programs`) and the move_to mode vocabulary (`modes`) are stored as JSON file attrs.

Images are ON by default because the CountVonCount memory (DeltaTok) needs them. At 512x512 a frame is
786 KB raw, about 475 MB per average (~600-step) episode before gzip; use --no-images for state-only runs.
"""
import argparse
import json
import os
from contextlib import contextmanager

import numpy as np
import h5py

from collect import TracedPrimitives, expert_stack, _jsonable
from ntp_samples import PROGRAMS, PROG_ID, MODES
from ntp_stack_env import NTPStackEnv, IMG_SIZE
from ntp_stack_tasks import (N_SLOTS, load_task_file, make_split, task_to_expert_spec, is_on_top,
                             pad_slots, slot_names)

TABLE_Z = 0.8
# Transit height is DYNAMIC: tallest other cube centre + SAFE_CLEARANCE, floored at SAFE_Z.
# A fixed height can't work for 8 cubes: a 7-cube tower's top cube centre is at TABLE_Z + 0.325
# (~1.125), above the old fixed SAFE_Z of 1.08, so the arm drove straight into tall towers.
# Clearance 0.09 => carried cube bottom is ~4 cm above the tallest tower top.
SAFE_Z = TABLE_Z + 0.15
SAFE_CLEARANCE = 0.09
STACK_DZ = 0.053  # Held-cube center above the target cube's center (0.05 + 3 mm)
LIFT_DZ = 0.02    # pick counts as ok if the grasped cube rose at least this much
FORMAT = "raw_trace_v1"


def make_env(task_file, use_images, img_size=IMG_SIZE, cameras=("agentview",), min_sep=0.10):
    from robosuite_compat import suite
    ctrl = suite.load_composite_controller_config(controller="BASIC")
    return NTPStackEnv(task_file=task_file, min_sep=min_sep, robots="Sawyer", controller_configs=ctrl,
                       has_renderer=False, has_offscreen_renderer=use_images,
                       use_camera_obs=use_images, camera_names=list(cameras),
                       camera_heights=img_size, camera_widths=img_size,
                       control_freq=20, horizon=100_000, ignore_done=True)


class NTPStackPrimitives(TracedPrimitives):
    """TracedPrimitives that also records
    - a per-call success flag `ok` on every event,
    - per-step program-vocabulary ids (`prog_id`) next to the event index (`event_id`).

    ok semantics: move_to = reached the target within tolerance; grip = both fingerpads on the held cube;
    release = held cube no longer grasped; pick = cube grasped and lifted; place / pick_and_place = cube
    rests on dest; block_stacking = every end constraint holds (set by the caller after the episode).
    A call without an explicit rule is ok iff all of its children are ok; a call that raised is not ok."""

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

    # Explicit ok rules. Each method's own event is the first one appended during the call.
    def move_to(self, target, mode="above", **kw):
        eid = len(self.events)
        return self._set_ok(eid, super().move_to(target, mode, **kw))

    def close_gripper(self, **kw):
        eid = len(self.events)
        super().close_gripper(**kw)
        self._set_ok(eid, self.held is not None and self.env.is_grasping(self.held))

    grasp = close_gripper

    def release(self, **kw):
        eid, held = len(self.events), self.held
        super().release(**kw)
        self._set_ok(eid, held is None or not self.env.is_grasping(held))

    def pick(self, obj):
        eid, z0 = len(self.events), float(self.obs[f"{obj}_pos"][2])
        super().pick(obj)
        lifted = float(self.obs[f"{obj}_pos"][2]) - z0 > LIFT_DZ
        self._set_ok(eid, self.env.is_grasping(obj) and lifted)

    def _on_top(self, top, bottom):
        pos = self.env.cube_positions()
        return is_on_top(pos[top], pos[bottom], cube=2 * self.env.cube_half)

    def place(self, dest):
        eid, held = len(self.events), self.held
        super().place(dest)
        self._set_ok(eid, held is not None and self._on_top(held, dest))

    def pick_and_place(self, obj, dest):
        eid = len(self.events)
        super().pick_and_place(obj, dest)
        self._set_ok(eid, self._on_top(obj, dest))


def save_raw_trace(f, idx, p, spec, seed, success, n_slots=N_SLOTS):
    """Write one episode in the raw-trace format (module docstring). Returns the new group."""
    log, T1 = p.log, p.n_steps + 1
    for k, v in log.items():
        assert len(v) == T1, f"{k}: {len(v)} rows, expected n_steps + 1 = {T1}"
    obj_pos, obj_valid = pad_slots(np.asarray(log["obj_pos"]), n_slots)

    g = f.create_group(f"ep_{idx:05d}")
    g.attrs.update(seed=seed, success=bool(success), spec=json.dumps(spec, default=_jsonable),
                   n_steps=p.n_steps, obj_keys=",".join(slot_names(p.obj_keys, n_slots)),
                   n_objs=len(p.obj_keys), move_timeouts=p.timeouts)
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
    ap.add_argument("--tasks", required=True, help="path to stack_2000.json")
    ap.add_argument("--split", default="train", choices=["train", "test"])
    ap.add_argument("--split-file", default="stack_split.json")
    ap.add_argument("--n-train", type=int, default=1000)
    ap.add_argument("--demos-per-task", type=int, default=1)
    ap.add_argument("--max-tasks", type=int, default=None)
    ap.add_argument("--min-sep", type=float, default=0.10,
                    help="min cube-centre spacing; raise (e.g. 0.12) if fingers clip neighbours")
    ap.add_argument("--verbose", action="store_true", help="print every failed attempt")
    ap.add_argument("--no-images", action="store_true", help="skip agentview frames (state-only trace)")
    ap.add_argument("--img-size", type=int, default=IMG_SIZE)
    ap.add_argument("--n-slots", type=int, default=N_SLOTS, help="object slots (padded with obj_valid=0)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed0", type=int, default=0)
    args = ap.parse_args()
    use_images = not args.no_images

    spec = load_task_file(args.tasks)
    if os.path.exists(args.split_file):  # Reuse so the whole team shares one split
        split = json.load(open(args.split_file))
    else:
        split = make_split(spec, n_train=args.n_train, seed=0)
        json.dump(split, open(args.split_file, "w"))
        print(f"wrote {args.split_file}")
    ids = split[args.split][: args.max_tasks]

    env = make_env(args.tasks, use_images, img_size=args.img_size, min_sep=args.min_sep)
    p = NTPStackPrimitives(env, obj_keys=env.cube_names, save_images=use_images,
                           safe_z=SAFE_Z, safe_clearance=SAFE_CLEARANCE,
                           mode_offsets={"stack": STACK_DZ})

    kept, tried, seed = 0, 0, args.seed0
    fail_by_len = {}
    fail_at = {}          # (n_goals, index of first failed goal) -> count; "final" = all placed, last check failed
    state = {}

    def check(top, bottom):
        ok = p._on_top(top, bottom)
        if not ok:
            state["failed"] = (top, bottom)
        return ok
    with h5py.File(args.out, "w") as f:
        # File-level metadata as attrs only: readers iterate the top-level groups as episodes.
        f.attrs.update(format=FORMAT, task_kind="ntp_stack", programs=json.dumps(PROGRAMS),
                       modes=json.dumps(MODES), n_slots=args.n_slots, camera=p.camera,
                       img_size=args.img_size if use_images else 0, task_file=os.path.basename(args.tasks))
        for tid in ids:
            task = env.tasks[tid]
            goals = task_to_expert_spec(task)
            got = 0
            while got < args.demos_per_task and seed < args.seed0 + 50 * len(ids) * args.demos_per_task:
                np.random.seed(seed)
                env.set_task(task)
                p.reset()
                state.clear()
                expert_stack(p, goals, check=check)
                ok = bool(env._check_success())
                p.events[0]["ok"] = ok  # root block_stacking call
                p.finalize()
                tried += 1
                fail_by_len.setdefault(len(goals), [0, 0])[1] += 1
                print(f"seed {seed}: success={ok} steps={p.n_steps} timeouts={p.timeouts}", flush=True)
                if ok:
                    g = save_raw_trace(f, kept, p, dict(task_id=tid, goals=goals), seed, ok, args.n_slots)
                    g.attrs.update(task_id=tid, split=args.split, n_goals=len(goals))
                    fail_by_len[len(goals)][0] += 1
                    kept += 1
                    got += 1
                else:
                    gi = goals.index(state["failed"]) if "failed" in state else "final"
                    fail_at[(len(goals), gi)] = fail_at.get((len(goals), gi), 0) + 1
                    if args.verbose:
                        print(f"  FAIL {tid}: {len(goals)} goals, first bad goal idx={gi}, "
                              f"move timeouts={p.timeouts}")
                seed += 1
            if got and kept % 20 == 0:
                print(f"  {kept} demos kept / {tried} attempts")
    print(f"kept {kept} / {tried} attempts ({kept / max(tried, 1):.0%} expert success)")
    for n, (ok, tot) in sorted(fail_by_len.items()):
        print(f"  {n} goals: {ok}/{tot} succeeded")
    print("failures by (n_goals, first failed goal idx):", dict(sorted(fail_at.items(), key=str)))


if __name__ == "__main__":
    main()
