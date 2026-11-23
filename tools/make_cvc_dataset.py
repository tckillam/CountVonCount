#!/usr/bin/env python3
"""make_cvc_dataset.py: build `cvc_v1` CVC training datasets from raw traces + the token cache.

Adopted format (docs/datasets.md, section B): the NTP `raw_trace_v1` episode schema minus the
`image` dataset, plus per-episode `delta_pairs` / `delta_tokens` and `delta_lag` /
encoder-provenance attrs. All input traces are merged into ONE output file (one train, one
test for pushing to HF), episodes re-keyed sequentially in the canonical order (sorted files x
sorted episode names — the same order `load_h5_episodes` produces), each stamped with its
source file. Episodes are matched to the cache by their unique (task_id, seed).

    python tools/make_cvc_dataset.py \
        --traces "/mnt/data/ramy/cvc/stack_train_*.h5" --out /mnt/data/ramy/cvc/cvc_dataset/stack_train.h5 \
        --traces /mnt/data/ramy/cvc/stack_test.h5      --out /mnt/data/ramy/cvc/cvc_dataset/stack_test.h5 \
        --cache /mnt/data/ramy/cvc/delta_tokens.h5
"""
import argparse
import glob
import json
import os
import sys

import h5py
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from ntp.delta_cache import DeltaTokenCache  # noqa: E402
from ntp.data import load_h5_episodes  # noqa: E402

DROP_KEYS = ("image",)                       # never carried into cvc_v1
DROP_ATTRS = ("camera", "img_size")          # meaningless without images


def convert(traces: list[str], out_path: str, cache: DeltaTokenCache, lag: int,
            merge_moves_flag: bool = False) -> dict:
    with h5py.File(out_path, "w") as dst:
        with h5py.File(traces[0], "r") as first:          # shared root metadata
            for k, v in first.attrs.items():
                if k not in DROP_ATTRS:
                    dst.attrs[k] = v
        dst.attrs["format"] = "cvc_v1"
        dst.attrs["delta_lag"] = lag
        dst.attrs["dino_revision"] = cache.f.attrs["dino"]
        dst.attrs["deltatok_revision"] = cache.f.attrs["deltatok"]
        dst.attrs["token_created"] = cache.f.attrs["created"]
        dst.attrs["source"] = "raw_trace_v1 " + ", ".join(os.path.basename(p) for p in traces)
        if merge_moves_flag:
            dst.attrs["merge_moves"] = True

        n_eps = n_tokens = 0
        for path in traces:
            with h5py.File(path, "r") as src:
                eps_loaded = {k: e for k, e in zip(sorted(src.keys()),
                                                   load_h5_episodes(path, want_images=False,
                                                                    merge=True)[0])}
                for key in sorted(src.keys()):
                    g_src = src[key]
                    g = dst.create_group(f"ep_{n_eps:05d}")
                    for k, v in g_src.attrs.items():      # episode attrs (seed, task_id, ...)
                        g.attrs[k] = v
                    g.attrs["source_file"] = os.path.basename(path)

                    if merge_moves_flag:
                        # merged call tree: write the merged events (name/args/parent/start/end/ok/
                        # depth), with the per-step prog_id rows remapped to the merged indices
                        # (they index the event list). ep_loaded comes from the per-file load above.
                        ep = eps_loaded[key]
                        ne = len(ep.events)
                        depth = [0] * ne
                        for i, e in enumerate(ep.events):   # parents are always earlier-kept
                            depth[i] = 0 if e.parent < 0 else depth[e.parent] + 1
                        # old-index -> new-index map via spans: the innermost merged event covering it
                        old_spans = [(int(s), int(e2)) for s, e2 in
                                     zip(g_src["events/start"][:], g_src["events/end"][:])]
                        old_to_new = {}
                        for oi, (os_, oe_) in enumerate(old_spans):
                            best, best_start = None, -1
                            for ni, me in enumerate(ep.events):
                                if me.start <= os_ and oe_ <= me.end and me.start >= best_start:
                                    best, best_start = ni, me.start
                            old_to_new[oi] = best if best is not None else -1
                        prog_new = np.array([old_to_new.get(int(v), -1)
                                             for v in g_src["prog_id"][:]], np.int64)
                        # old-index -> new-index map via spans: the innermost merged event covering it
                        old_spans = [(int(s), int(e2)) for s, e2 in
                                     zip(g_src["events/start"][:], g_src["events/end"][:])]
                        old_to_new = {}
                        for oi, (os_, oe_) in enumerate(old_spans):
                            best, best_start = None, -1
                            for ni, me in enumerate(ep.events):
                                if me.start <= os_ and oe_ <= me.end and me.start >= best_start:
                                    best, best_start = ni, me.start
                            old_to_new[oi] = best if best is not None else -1
                        prog_new = np.array([old_to_new.get(int(v), -1)
                                             for v in g_src["prog_id"][:]], np.int64)
                        ev = g.create_group("events")
                        ev.create_dataset("name", data=np.array([e.name for e in ep.events], "S"),
                                          compression="gzip")
                        ev.create_dataset("args", data=np.array([json.dumps(e.args) for e in ep.events], "S"),
                                          compression="gzip")
                        ev.create_dataset("parent", data=np.array([e.parent for e in ep.events], np.int64),
                                          compression="gzip")
                        ev.create_dataset("depth", data=np.array(depth, np.int64), compression="gzip")
                        ev.create_dataset("start", data=np.array([e.start for e in ep.events], np.int64),
                                          compression="gzip")
                        ev.create_dataset("end", data=np.array([e.end for e in ep.events], np.int64),
                                          compression="gzip")
                        ev.create_dataset("ok", data=np.array([e.ok for e in ep.events], bool),
                                          compression="gzip")
                        g.create_dataset("prog_id", data=prog_new, compression="gzip")
                        for name in g_src:            # state datasets: copied verbatim
                            if name in DROP_KEYS or name in ("events", "prog_id"):
                                continue
                            g.create_dataset(name, data=g_src[name][()],
                                             **({"compression": "gzip"} if g_src[name].compression else {}))
                    else:
                        for name in g_src:                # every dataset except the dropped ones
                            if name in DROP_KEYS:
                                continue
                            if name == "events":              # call tree: keep compression
                                ev = g.create_group("events")
                                for en, ed in g_src["events"].items():
                                    ev.create_dataset(en, data=ed[()],
                                                      **({"compression": "gzip"} if ed.compression else {}))
                                for ek, ev_attr in g_src["events"].attrs.items():
                                    ev.attrs[ek] = ev_attr
                            else:
                                g.create_dataset(name, data=g_src[name][()],
                                                 **({"compression": "gzip"} if g_src[name].compression else {}))
                    # the tokens, keyed by the episode's unique identity
                    pairs, tokens = cache.pairs_for(g.attrs)
                    g.create_dataset("delta_pairs", data=pairs.astype(np.int32))
                    g.create_dataset("delta_tokens", data=tokens.astype(np.float32))
                    n_tokens += len(pairs)
                    n_eps += 1
    return dict(episodes=n_eps, tokens=n_tokens)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traces", action="append", required=True,
                    help="raw-trace file or glob (repeatable; every match is merged into --out)")
    ap.add_argument("--out", required=True, help="output cvc_v1 file (one per split)")
    ap.add_argument("--cache", required=True, help="delta_tokens_v1 cache from compute_delta_tokens.py")
    ap.add_argument("--lag", type=int, default=15)
    ap.add_argument("--merge-moves", action="store_true",
                    help="embed a MERGED call tree (ntp.data.merge_moves) instead of the raw one; "
                         "per-step prog_id rows are remapped to the merged event indices")
    args = ap.parse_args()

    cache = DeltaTokenCache(args.cache, lag=args.lag)
    if not cache.has_lag(args.lag):
        raise SystemExit(f"cache has no tokens for lag {args.lag}")
    print(f"cache: {len(cache)} groups, lag {args.lag}, created {cache.f.attrs['created']}")

    traces = sorted({f for pat in args.traces for f in glob.glob(pat)})
    if not traces:
        raise SystemExit("no trace files matched")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    all_eps = []
    for path in traces:                                  # validate + collect identities
        eps, _ = load_h5_episodes(path, want_images=False)
        all_eps += eps
    cache.resolve_all(all_eps)                           # fail early on missing tokens
    stats = convert(traces, args.out, cache, args.lag, merge_moves_flag=args.merge_moves)
    size = os.path.getsize(args.out) / 1e6
    print(f"{os.path.basename(args.out)}: {stats['episodes']} episodes, {stats['tokens']} pairs "
          f"from {len(traces)} traces -> {args.out} ({size:.0f} MB)", flush=True)
    cache.close()


if __name__ == "__main__":
    main()
