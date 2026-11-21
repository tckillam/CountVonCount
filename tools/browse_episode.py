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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace", help="episode HDF5 from datasets/collect*.py")
    ap.add_argument("--ep", default=None, help="episode key (default: first)")
    ap.add_argument("--events", action="store_true", help="print the program call tree")
    ap.add_argument("--step", type=int, default=None, help="print one timestep's arrays")
    ap.add_argument("--frames", type=int, nargs="*", default=None,
                    help="save these timesteps as PNGs (upright)")
    ap.add_argument("--out", default="browse", help="frame PNG directory (default ./browse)")
    args = ap.parse_args(argv)

    import h5py
    with h5py.File(args.trace, "r") as f:
        if args.ep is None and not (args.events or args.step is not None or args.frames):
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


if __name__ == "__main__":
    raise SystemExit(main())