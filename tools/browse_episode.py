#!/usr/bin/env python3
"""Browse episodes of a dataset trace (collect_ntp.py / collect.py HDF5).

    python tools/browse_episode.py tmp/visual_stack.h5                  # list episodes
    python tools/browse_episode.py tmp/visual_stack.h5 --events          # call tree
    python tools/browse_episode.py tmp/visual_stack.h5 --step 403        # one timestep's arrays
    python tools/browse_episode.py tmp/visual_stack.h5 --frames 0 200 403 418  # save PNGs

`--frames` writes upright PNGs (the collector stores frames flipped, collect.py:83) to
`browse/` next to the trace. Run inside the repo venv; the trace lives on the machine
that recorded it (RS1: ~/marcb/CountVonCount/tmp/...).
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def decode(v) -> str:
    return v.decode() if isinstance(v, bytes) else str(v)


def list_episodes(f) -> None:
    print(f"{len(f.keys())} episodes:")
    for key in sorted(f.keys()):
        g = f[key]
        attrs = {k: decode(v) for k, v in g.attrs.items()
                 if isinstance(v, (str, int, float, bool, np.bool_))}
        shapes = {k: g[k].shape for k in g if k != "events"}
        print(f"  {key}: {attrs.get('task_kind', '?')}/{attrs.get('task_id', '?')}"
              f"  success={attrs.get('success')}  steps={attrs.get('n_steps')}"
              f"  objects={attrs.get('obj_keys')}")
        print(f"    datasets: {shapes}")


def print_events(g) -> None:
    """The program call tree of one episode, children ordered by start time."""
    ev = g["events"]
    names = [decode(n) for n in ev["name"][()]]
    args = [json.loads(decode(a)) for a in ev["args"][()]]
    parent, depth = ev["parent"][()], ev["depth"][()]
    start, end = ev["start"][()], ev["end"][()]
    ok = ev["ok"][()] if "ok" in ev else None
    kids, roots = defaultdict(list), []
    for i, p in enumerate(parent):
        (kids[int(p)] if p >= 0 else roots).append(i)

    def rec(i, indent):
        call = " ".join(f"{k}={v}" for k, v in args[i].items())
        flag = "" if ok is None else f"  ok={bool(ok[i])}"
        print(f"{'    ' * indent}{names[i]}({call})  [{start[i]}:{end[i]}) "
              f"{end[i] - start[i]:>3} steps{flag}")
        for c in sorted(kids[i], key=lambda j: start[j]):
            rec(c, indent + 1)

    for r in roots:
        rec(r, 0)


def print_step(g, t: int) -> None:
    n = g["obj_pos"].shape[0]
    if not 0 <= t < n:
        raise SystemExit(f"t={t} out of range [0, {n})")
    keys = str(g.attrs["obj_keys"]).split(",")
    valid = g["obj_valid"][t] if "obj_valid" in g else np.ones(len(keys), bool)
    print(f"step {t} of [0, {n})")
    if "prog_id" in g:
        print(f"  prog_id   = {g['prog_id'][t]}")
    if "action" in g:
        print(f"  action    = {np.round(g['action'][t], 3)}")
    print(f"  eef_pos   = {np.round(g['eef_pos'][t], 3)}")
    print(f"  grip      = {g['grip'][t]:.0f}")
    for i, name in enumerate(keys):
        mark = " " if valid[i] else "x"          # x = absent / padded slot
        print(f"  obj[{mark}] {name:<10} {np.round(g['obj_pos'][t, i], 3)}")


def save_frames(g, ts, out: Path) -> None:
    if "image" not in g:
        raise SystemExit("this trace has no `image` dataset (collect with images enabled)")
    out.mkdir(exist_ok=True)
    from PIL import Image
    for t in ts:
        img = g["image"][t][::-1]                # un-flip (collect.py:83 stores [::-1])
        path = out / f"frame_{t:05d}.png"
        Image.fromarray(img).save(path)
        print(f"wrote {path}")


def write_mp4(g, out: Path, fps: int = 20) -> None:
    """All frames of the episode as one MP4 (control rate 20 Hz, upright)."""
    if "image" not in g:
        raise SystemExit("this trace has no `image` dataset (collect with images enabled)")
    out.mkdir(exist_ok=True)
    import cv2
    vid = out / f"{g.name.split('/')[-1]}.mp4"
    wr = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                         (g["image"].shape[2], g["image"].shape[1]))
    for t in range(g["image"].shape[0]):
        wr.write(cv2.cvtColor(g["image"][t][::-1], cv2.COLOR_RGB2BGR))
    wr.release()
    print(f"wrote {vid} ({g['image'].shape[0]} frames @ {fps} Hz)")


def play(g, delay: float) -> None:
    """Step through the episode's timesteps, redrawing the arrays in place every `delay` seconds.
    Ctrl-C stops; 'q' then Enter also quits."""
    import time
    n = g["obj_pos"].shape[0]
    keys = str(g.attrs["obj_keys"]).split(",")
    prog, action = (g["prog_id"][()] if "prog_id" in g else None,
                    g["action"][()] if "action" in g else None)
    obj_pos, eef, grip = g["obj_pos"][()], g["eef_pos"][()], g["grip"][()]
    valid = g["obj_valid"][()] if "obj_valid" in g else np.ones((n, len(keys)), bool)
    CLEAR = "\033[2J\033[H"                      # clear screen + cursor home
    print(f"{CLEAR}playing {g.name.split('/')[-1]}: {n} steps, {delay:.2f}s/step "
          f"(Ctrl-C to stop)", flush=True)
    t = 0
    try:
        while True:
            lines = [f"step {t} of [0, {n})", f"  prog_id   = {prog[t] if prog is not None else '-'}"]
            if action is not None:
                lines.append(f"  action    = {np.round(action[t], 3)}")
            lines += [f"  eef_pos   = {np.round(eef[t], 3)}",
                      f"  grip      = {grip[t]:.0f}"]
            lines += [f"  obj[{' ' if valid[t][i] else 'x'}] {name:<10} {np.round(obj_pos[t, i], 3)}"
                      for i, name in enumerate(keys)]
            print(CLEAR + "\n".join(lines), flush=True)
            time.sleep(delay)
            t = (t + 1) % n                     # loop so the end is observable too
    except KeyboardInterrupt:
        print(f"\nstopped at step {t}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace", help="episode HDF5 from datasets/collect*.py")
    ap.add_argument("--ep", default=None, help="episode key (default: first)")
    ap.add_argument("--events", action="store_true", help="print the program call tree")
    ap.add_argument("--step", type=int, default=None, help="print one timestep's arrays")
    ap.add_argument("--frames", type=int, nargs="*", default=None,
                    help="save these timesteps as PNGs (upright)")
    ap.add_argument("--play", action="store_true",
                    help="step through the timesteps in the terminal, redrawing in place")
    ap.add_argument("--delay", type=float, default=0.5,
                    help="seconds per step with --play (default 0.5)")
    ap.add_argument("--mp4", action="store_true",
                    help="write all frames of the episode as an MP4 (20 Hz)")
    ap.add_argument("--out", default="browse", help="frame PNG directory (default ./browse)")
    args = ap.parse_args(argv)

    import h5py
    with h5py.File(args.trace, "r") as f:
        needs_ep = args.events or args.step is not None or args.frames or args.play or args.mp4
        if args.ep is None and not needs_ep:
            list_episodes(f)
            return
        key = args.ep or sorted(f.keys())[0]
        if key not in f:
            raise SystemExit(f"no episode {key!r}; available: {sorted(f.keys())}")
        g = f[key]
        if args.events:
            print(f"== {key} call tree ==")
            print_events(g)
        if args.step is not None:
            print_step(g, args.step)
        if args.frames:
            save_frames(g, args.frames, Path(args.out))
        if args.mp4:
            write_mp4(g, Path(args.out))
        if args.play:
            play(g, args.delay)


if __name__ == "__main__":
    raise SystemExit(main())