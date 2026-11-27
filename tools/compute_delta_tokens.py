"""compute_delta_tokens.py: cache DINOv3+DeltaTok tokens for exactly the (u, v) frame pairs the
memory queries (todo item 5).

For every episode the script drives `ntp.data._replay_memory` with a *recording* memory —
`token_fn` logs each (u, v) query and returns None — so the cached pair set is exactly what
training will ask for at the given lag(s): three rolling-window pairs per decision point plus
one keyframe pair per primitive call end. The frozen encoders (gated DINOv3 ViT-B/16 + released
DeltaTok gDelta, same revisions as the smoke test) then encode the pairs in batches and the
tokens go to an HDF5 cache keyed by episode and lag.

Cache format (delta_tokens_v1): one group per episode ("<file_stem>/<ep_name>", canonical order
= sorted files x sorted episode names, mirrored by ntp/delta_cache.py), with
  pairs_l<lag>  (P, 2) int32   frame indices (u, v), u < v, unique
  tokens_l<lag> (P, 768) f32   one DeltaTok token per pair
plus a file-level "keys" dataset with the canonical episode order.

Usage: python tools/compute_delta_tokens.py --data /mnt/data/ramy/cvc --lag 15 [--lag 10 ...]
"""
import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from ntp.data import _replay_memory, build_samples, load_h5_episodes  # noqa: E402
from ntp.evomem import DELTA_DIM, StateEvolutionMemory, history_arg_ids  # noqa: E402
from ntp.memory import NullMemory  # noqa: E402
from ntp.programs import programs_from_episodes  # noqa: E402

RES = (512, 512)


def load_encoder(device):
    """Released DINOv3 ViT-B/16 + DeltaTok gDelta, frozen (same flow as tools/smoke_test_deltatok)."""
    repo, weights = Path(REPO, "tools", "deltatok"), Path(REPO, "weights", "deltatok-kinetics")
    ckpt = weights / "pytorch_model.bin"
    if not repo.is_dir() or not ckpt.is_file():
        raise SystemExit(f"missing {repo} or {ckpt}")
    sys.path.insert(0, str(repo))
    import torch.nn.modules.module as _tmm
    if not hasattr(torch._C, "_IncompatibleKeys"):
        torch._C._IncompatibleKeys = _tmm._IncompatibleKeys
    from models.deltatok import DeltaTok
    from models.dinov3 import DINOv3
    phi = DINOv3().to(device)
    tok = DeltaTok(backbone=phi, ckpt_path=str(ckpt)).to(device).eval()
    for p in (*phi.parameters(), *tok.parameters()):
        p.requires_grad_(False)
    return tok


def to_tensor(img, device):
    """uint8 (H, W, 3) -> float (3, H, W) in 0..255 (the HF processor normalizes inside)."""
    return torch.from_numpy(np.ascontiguousarray(img)).to(device).permute(2, 0, 1).float()


@torch.no_grad()
def encode_pairs(tok, frames, pairs, batch, device):
    """frames: {idx: uint8 (H, W, 3)}; pairs: [(u, v)] -> (P, 768) f32 tokens."""
    out = np.empty((len(pairs), DELTA_DIM), np.float32)
    for i in range(0, len(pairs), batch):
        chunk = pairs[i:i + batch]
        x = torch.stack([torch.stack([to_tensor(frames[u], device), to_tensor(frames[v], device)])
                         for u, v in chunk])                       # (B, 2, 3, H, W)
        rope = tok._rope(x)
        y = tok.backbone(x)                                        # (B, 2, P, 768)
        z = tok.encode(y[:, 0], y[:, 1], rope)                     # (B, 1, 768)
        out[i:i + len(chunk)] = z.reshape(len(chunk), DELTA_DIM).float().cpu().numpy()
    return out


def record_pairs(ep, samples, programs, arg_fn, lag):
    """Drive one episode with a recording memory -> the exact set of (u, v) pairs training queries."""
    pairs: set = set()
    mem = StateEvolutionMemory(n_objects=len(ep.states[0]), program_ids=programs.id, arg_fn=arg_fn,
                               lag=lag, token_fn=lambda u, v: (pairs.add((min(u, v), max(u, v))), None)[1])
    _replay_memory(ep, programs, samples, mem)
    return sorted(pairs)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="directory with the raw-trace .h5 files")
    ap.add_argument("--pattern", default="stack_*.h5")
    ap.add_argument("--out", help="cache path (default <data>/delta_tokens.h5)")
    ap.add_argument("--lag", type=int, action="append", default=[],
                    help="lag(s) to generate (default 15; repeatable, appended to the cache)")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    lags = args.lag or [15]

    os.environ.setdefault("HF_HOME", str(Path(REPO, "hf_cache")))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")           # weights are cached; ignore stray/expired tokens
    os.environ.pop("HF_TOKEN", None)

    files = sorted(glob.glob(os.path.join(args.data, args.pattern)))
    out = args.out or os.path.join(args.data, "delta_tokens.h5")
    print(f"{len(files)} trace files -> {out}, lags {lags}, batch {args.batch}, device {args.device}")
    tok = load_encoder(args.device)

    with h5py.File(out, "a") as cache:
        done = set()                                       # resume: keep only fully readable groups
        for stem in list(cache.keys()):
            if stem == "keys":
                continue
            for ep in list(cache[stem].keys()):
                k = f"{stem}/{ep}"
                try:
                    g = cache[k]
                    if not all(f"tokens_l{lag}" in g for lag in lags):
                        raise KeyError("missing a lag")
                    for lag in lags:
                        _ = g[f"tokens_l{lag}"][0]
                    done.add(k)
                except Exception:
                    print(f"dropping partial cache group {k}", flush=True)
                    del cache[k]
        keys = [k.decode() if isinstance(k, bytes) else str(k)
                for k in (cache["keys"][()] if "keys" in cache else [])]
        for path in files:
            stem = os.path.splitext(os.path.basename(path))[0]
            t0 = time.perf_counter()
            with h5py.File(path) as tf:
                ep_names = sorted(tf.keys())
                episodes, obj_names = load_h5_episodes(path, want_images=False)
                # the recorder never reads pixels — availability comes from dummy frames, the
                # real ones are read per pair straight from disk at encode time (~200 MB/file RAM)
                for ep in episodes:
                    ep.memory_frames = np.zeros((len(ep.states), 1, 1, 3), np.uint8)
                programs = programs_from_episodes(episodes, obj_names)
                arg_fn, _ = history_arg_ids(programs)
                samples = build_samples(episodes, programs, memory_factory=NullMemory)
                by_ep: dict[int, list] = {}
                for s in samples:
                    by_ep.setdefault(s.exec_ep, []).append(s)
                n_pairs = 0
                for ei, ep in enumerate(episodes):
                    key = f"{stem}/{ep_names[ei]}"
                    if key not in keys:
                        keys.append(key)
                    if key in done:
                        continue
                    try:
                        g = cache.create_group(key)
                        g.attrs.update(task_id=ep.task_id,
                                       seed=-1 if ep.seed is None else int(ep.seed))
                        for lag in lags:
                            pairs = record_pairs(ep, by_ep.get(ei, []), programs, arg_fn, lag)
                            if not pairs:
                                continue
                            idxs = sorted({i for uv in pairs for i in uv})
                            pos = {idx: k for k, idx in enumerate(idxs)}
                            imgs = tf[ep_names[ei]]["image"][idxs]     # only needed frames leave disk
                            frames = {idx: imgs[pos[idx]] for idx in idxs}
                            tokens = encode_pairs(tok, frames, pairs, args.batch, args.device)
                            g.create_dataset(f"pairs_l{lag}", data=np.asarray(pairs, np.int32))
                            g.create_dataset(f"tokens_l{lag}", data=tokens)
                            n_pairs += len(pairs)
                    except Exception as e:
                        raise RuntimeError(f"{key}: {type(e).__name__}: {e}; "
                                           f"{len(by_ep.get(ei, []))} samples") from e
                    done.add(key)
                print(f"{stem}: {len(episodes)} episodes, {n_pairs} pairs x {len(lags)} lag(s), "
                      f"{time.perf_counter() - t0:.0f}s", flush=True)
                del episodes
        if "keys" in cache:
            del cache["keys"]
        cache.create_dataset("keys", data=np.asarray(keys, "S"))
        cache.attrs.update(format="delta_tokens_v1", lags=json.dumps(lags),
                           dino="facebook/dinov3-vitb16-pretrain-lvd1689m",
                           deltatok="Amazon-FAR/deltatok-kinetics", created=time.strftime("%F %T"))
    print("done")


if __name__ == "__main__":
    main()
