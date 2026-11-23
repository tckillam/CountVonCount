#!/usr/bin/env python3
"""make_cvc_dataset.py: build `cvc_v1` CVC training datasets from raw traces + the token cache.

Adopted format (docs/datasets.md, section B): the NTP `raw_trace_v1` episode schema minus the
`image` dataset, plus per-episode `delta_pairs` / `delta_tokens` and `delta_lag` /
encoder-provenance attrs. Episodes are matched to the cache by their unique (task_id, seed);
each output file mirrors one raw trace (same episode order, same group names), ready to push
to HF `CSC2626/cvc`.

    python tools/make_cvc_dataset.py --traces "/mnt/data/ramy/cvc/stack_train_*.h5" \
        --traces /mnt/data/ramy/cvc/stack_test.h5 \
        --cache /mnt/data/ramy/cvc/delta_tokens.h5 --out-dir /mnt/data/ramy/cvc/cvc_dataset
"""
import argparse
import glob
import os
import sys

import h5py
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from ntp.delta_cache import DeltaTokenCache  # noqa: E402
from ntp.data import load_h5_episodes  # noqa: E402

DROP_KEYS = ("image",)                       # never carried into cvc_v1


def convert_file(trace_path: str, out_path: str, cache: DeltaTokenCache, lag: int) -> dict:
    with h5py.File(trace_path, "r") as src, h5py.File(out_path, "w") as dst:
        for k, v in src.attrs.items():       # root metadata (programs, modes, task_kind, ...)
            dst.attrs[k] = v
        dst.attrs["format"] = "cvc_v1"
        dst.attrs["delta_lag"] = lag
        dst.attrs["dino_revision"] = cache.f.attrs["dino"]
        dst.attrs["deltatok_revision"] = cache.f.attrs["deltatok"]
        dst.attrs["token_created"] = cache.f.attrs["created"]
        dst.attrs["source"] = f"raw_trace_v1 {os.path.basename(trace_path)}"
        n_tokens = n_eps = 0
        for key in sorted(src.keys()):
            g_src = src[key]
            g = dst.create_group(key)
            for k, v in g_src.attrs.items():  # episode attrs (seed, task_id, success, ...)
                g.attrs[k] = v
            for name in g_src:                # every dataset except the dropped ones
                if name in DROP_KEYS:
                    continue
                if name == "events":          # call tree: copy datasets, keep compression
                    ev = g.create_group("events")
                    for en, ed in g_src["events"].items():
                        ev.create_dataset(en, data=ed[()], **({"compression": "gzip"} if ed.compression else {}))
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
                    help="raw-trace file or glob (repeatable)")
    ap.add_argument("--cache", required=True, help="delta_tokens_v1 cache from compute_delta_tokens.py")
    ap.add_argument("--lag", type=int, default=15)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    cache = DeltaTokenCache(args.cache, lag=args.lag)
    if not cache.has_lag(args.lag):
        raise SystemExit(f"cache has no tokens for lag {args.lag}")
    print(f"cache: {len(cache)} groups, lag {args.lag}, "
          f"dino {str(cache.f.attrs['dino'])[:40]}..., created {cache.f.attrs['created']}")

    files = []
    for pat in args.traces:
        files += sorted(glob.glob(pat))
    os.makedirs(args.out_dir, exist_ok=True)
    for path in files:
        stem = os.path.basename(path)
        eps, _ = load_h5_episodes(path, want_images=False)   # validates + gives episodes for identity
        cache.resolve_all(eps)                               # fail early if any episode is missing
        out = os.path.join(args.out_dir, stem)
        stats = convert_file(path, out, cache, args.lag)
        size = os.path.getsize(out) / 1e6
        print(f"{stem}: {stats['episodes']} episodes, {stats['tokens']} pairs -> "
              f"{out} ({size:.0f} MB)", flush=True)
    cache.close()


if __name__ == "__main__":
    main()
