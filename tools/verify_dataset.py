"""verify_dataset.py: integrity + provenance check for the collected raw-trace dataset.

For every stack_*.h5 in the output directory: opens the file (catching truncation), deep-reads
every episode's state/action/event arrays and spot-reads its first and last image frames, and
checks the seed bookkeeping (unique, strictly increasing — the deterministic running counter).
Also checks task coverage against the shared split file.

Usage: python tools/verify_dataset.py [data_dir] [split_file]
"""
import glob
import json
import os
import sys

import h5py

data_dir = sys.argv[1] if len(sys.argv) > 1 else "/mnt/data/ramy/cvc"
split_file = sys.argv[2] if len(sys.argv) > 2 else \
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "datasets", "stack_split.json")

total = 0
for path in sorted(glob.glob(os.path.join(data_dir, "stack_*.h5"))):
    name = os.path.basename(path)
    try:
        f = h5py.File(path)
        keys = sorted(f.keys())
        issues = []
        seeds = []
        for k in keys:
            g = f[k]
            seeds.append(int(g.attrs["seed"]))
            op, ac = g["obj_pos"][()], g["action"][()]
            ev_ok, pid = g["events/ok"][()], g["prog_id"][()]
            if not (op.shape[0] == ac.shape[0] == pid.shape[0]):
                issues.append(f"{k}: row counts {op.shape[0]}/{ac.shape[0]}/{pid.shape[0]}")
            if ev_ok.shape[0] == 0:
                issues.append(f"{k}: no events")
            _ = g["image"][0]                                  # spot-read first + last image chunk
            _ = g["image"][-1]
        if len(set(seeds)) != len(seeds):
            issues.append("duplicate seeds")
        if any(b <= a for a, b in zip(seeds, seeds[1:])):
            issues.append("seeds not increasing")
        total += len(keys)
        srange = f"{seeds[0]}..{seeds[-1]}"
        print(f"{name:<22}{len(keys):>5}{srange:>20}  {'; '.join(issues) if issues else 'ok'}")
        f.close()
    except Exception as e:
        print(f"{name:<22} CORRUPT ({type(e).__name__})")
print(f"total episodes: {total}")

if os.path.exists(split_file):
    split = json.load(open(split_file))
    kind = [k for k in ("train", "test") if os.path.basename(data_dir)]
    covered = {}
    for path in sorted(glob.glob(os.path.join(data_dir, "stack_*.h5"))):
        try:
            with h5py.File(path) as f:
                for k in f:
                    covered.setdefault(str(f[k].attrs.get("task_id", "?")), set()).add(
                        str(f[k].attrs.get("seed")))
        except Exception:
            pass
    for part in ("train", "test"):
        tasks = set(split.get(part, []))
        have = set(covered) & tasks
        dup = sum(1 for t in have if len(covered[t]) > 1)
        print(f"{part} split: {len(tasks)} tasks, {len(have)} covered, {dup} with extra demos, "
              f"{len(tasks - have)} missing")
