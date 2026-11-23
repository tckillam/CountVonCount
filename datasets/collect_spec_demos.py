"""Second demos of existing episodes' tasks, for paper-style task specs (`--pair task` in ntp.train / ntp.rollout).

In the NTP paper the task spec is another demonstration of the same task: same goals, different random layout.
For each successful episode of --src this records one new demo with the episode's own objects (`present`),
goal order and constraints, but objects placed from a new seed. --src is never modified.

  uv run python collect_spec_demos.py --src stack_test.h5 --out stack_test_spec.h5 --seed0 100000000
  uv run python collect_spec_demos.py --src stack_train.h5 --out stack_train_spec_0.h5 --seed0 20000000 --shard 0/8

Shards are merged (episodes keep their names, which are unique across shards) with
  uv run python collect_spec_demos.py --merge stack_train_spec.h5 stack_train_spec_0.h5 stack_train_spec_1.h5 ...

Seeds: attempt j of source episode i uses seed0 + i * 50 + j (i = index among the source's successful episodes,
in key order), so a shard reproduces exactly whatever the other shards do. Output episodes keep the source
episode's index in their name (ep_<i>) and store `spec_of_episode` (the source key) and `seed`.
"""
import argparse
import json
import logging

import h5py
import numpy as np

import collect_ntp as C

TRIES = 50


def merge(out, pieces):
    with h5py.File(out, "w") as f:
        for i, path in enumerate(pieces):
            with h5py.File(path, "r") as src:
                if i == 0:
                    f.attrs.update({k: v for k, v in src.attrs.items() if k != "shard"})
                for key in src:
                    if key in f:
                        raise SystemExit(f"{path}: {key} already merged from another piece")
                    src.copy(src[key], f, name=key)
        print(f"merged {len(f)} episodes from {len(pieces)} pieces into {out}")


def main():
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--merge":
        return merge(sys.argv[2], sys.argv[3:])
    logging.getLogger("robosuite_logs").setLevel(logging.ERROR)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="collect_ntp.py HDF5 file whose episodes' tasks to re-demo")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed0", type=int, required=True)
    ap.add_argument("--shard", default="0/1", help="k/n: only source episodes i with i %% n == k")
    ap.add_argument("--max-episodes", type=int, default=None)
    args = ap.parse_args()
    k, n = map(int, args.shard.split("/"))

    with h5py.File(args.src, "r") as src:
        fattrs = dict(src.attrs)
        keys = [key for key in sorted(src.keys()) if src[key].attrs.get("success", True)]
        eps = [(i, key, json.loads(src[key].attrs["spec"]), dict(src[key].attrs))
               for i, key in enumerate(keys[: args.max_episodes]) if i % n == k]
    kind = str(fattrs["task_kind"])
    task_file = str(fattrs.get("task_file", "")) or None

    env = C.make_env(kind, False, task_file=task_file)
    p = C.NTPPrimitives(env, obj_keys=env.slots, save_images=False, safe_z=C.SAFE_Z,
                        safe_clearance=C.SAFE_CLEARANCE, above_tol=None if kind == "stacking" else C.ABOVE_TOL)
    kept = missing = 0
    with h5py.File(args.out, "w") as f:
        f.attrs.update(fattrs)
        f.attrs.update(spec_of=args.src.rsplit("/", 1)[-1], spec_seed0=args.seed0, shard=args.shard)
        for i, key, spec, a in eps:
            tid = spec["task_id"]
            for j in range(TRIES):
                seed = args.seed0 + i * TRIES + j
                np.random.seed(seed)
                env.set_task(tid)
                # Same task instance as the source episode; only the layout (drawn in reset) differs
                env.present = list(spec["present"])
                env.goals = [tuple(g) for g in spec["goals"]]
                env.constraints = spec["constraints"]
                p.reset()
                goals = list(env.goals)
                C.run_expert(p, kind, goals, check=env.src_ok)
                ok = bool(env._check_success())
                p.events[0]["ok"] = ok
                p.finalize()
                print(f"{key} {tid} seed {seed}: success={ok} steps={p.n_steps}", flush=True)
                if ok:
                    g = C.save_raw_trace(f, i, p, dict(spec, goals=goals), seed, ok, valid=env.slot_valid,
                                         n_slots=int(fattrs["n_slots"]))
                    g.attrs.update(task_id=tid, split=str(a.get("split", "")), task_kind=kind,
                                   n_goals=len(goals), spec_of_episode=key,
                                   n_graspable=sum(not C.is_container(o) for o in env.present))
                    kept += 1
                    break
            else:
                missing += 1
                print(f"{key} {tid}: no successful demo in {TRIES} tries", flush=True)
    env.close()
    print(f"saved {kept} spec demos to {args.out} ({missing} source episodes without one)")


if __name__ == "__main__":
    main()
