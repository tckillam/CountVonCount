"""validate_delta_cache.py: two checks on the token cache (todo item 5).

1. batch invariance: the same pairs encoded at batch=1 vs batch=8 give the same tokens.
2. cache == encoder: for one episode, a memory driven with token_fn=cache produces identical
   contexts to one driven with delta_fn=live DINOv3+DeltaTok encoders.

Usage: python tools/validate_delta_cache.py <trace.h5> <cache.h5> [ep_index]
"""
import os
import sys

import h5py
import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from tools.compute_delta_tokens import encode_pairs, load_encoder, record_pairs, to_tensor  # noqa: E402
from ntp.data import build_samples, load_h5_episodes  # noqa: E402
from ntp.delta_cache import DeltaTokenCache  # noqa: E402
from ntp.evomem import VALID_COL, StateEvolutionMemory, history_arg_ids  # noqa: E402
from ntp.memory import NullMemory  # noqa: E402
from ntp.programs import programs_from_episodes  # noqa: E402

LAG = 15


def drive(ep, states, imgs, programs, arg_fn, samples, token_fn=None, delta_fn=None):
    """Replay one episode; return {t: memory.read()} at every sample decision point.
    `imgs` may be None (pixel-free replay — the exact training configuration with a cache)."""
    mem = StateEvolutionMemory(n_objects=len(states[0]), program_ids=programs.id,
                               arg_fn=arg_fn, lag=LAG, token_fn=token_fn, delta_fn=delta_fn)
    mem.reset(states[0], None if imgs is None else imgs[0])
    ts = sorted({s.state_t for s in samples})
    order = sorted(range(len(ep.events)), key=lambda i: (ep.events[i].end, -i))
    ptr, last = 0, 0
    snaps = {}
    for t in ts:
        for u in range(last + 1, t + 1):
            mem.step(states[u], None if imgs is None else imgs[u])
            while ptr < len(order) and ep.events[order[ptr]].end <= u:
                e = ep.events[order[ptr]]
                mem.update_call(e.name, e.args, ok=e.ok,
                                is_primitive=programs.is_primitive(e.name))
                ptr += 1
        last = t
        snaps[t] = mem.read().copy()
    return snaps


def main():
    trace_path, cache_path = sys.argv[1], sys.argv[2]
    ei = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.environ.setdefault("HF_HOME", os.path.join(REPO, "hf_cache"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.pop("HF_TOKEN", None)

    tok = load_encoder(device)
    episodes, obj_names = load_h5_episodes(trace_path, want_images=False)
    programs = programs_from_episodes(episodes, obj_names)
    arg_fn, _ = history_arg_ids(programs)
    samples = build_samples(episodes, programs, memory_factory=NullMemory)
    by_ep = {}
    for s in samples:
        by_ep.setdefault(s.exec_ep, []).append(s)
    ep = episodes[ei]

    # -- check 1: batch invariance -------------------------------------------------------------
    pairs = record_pairs(ep, by_ep[ei], programs, arg_fn, LAG)[:8]
    idxs = sorted({i for uv in pairs for i in uv})
    with h5py.File(trace_path) as tf:
        imgs_needed = tf[sorted(tf.keys())[ei]]["image"][idxs]
    frames = {idx: imgs_needed[k] for k, idx in enumerate(idxs)}
    t1 = encode_pairs(tok, frames, pairs, 1, device)
    t8 = encode_pairs(tok, frames, pairs, 8, device)
    d = np.abs(t1 - t8).max()
    print(f"1. batch invariance (8 pairs, batch 1 vs 8): max diff {d:.2e} -> "
          f"{'OK' if d < 1e-3 else 'FAIL'}", flush=True)

    # -- check 2: cache-driven memory == encoder-driven memory ---------------------------------
    with h5py.File(trace_path) as tf:                    # only this episode's images (~0.6 GB)
        imgs = tf[sorted(tf.keys())[ei]]["image"][:]
    states = np.asarray(ep.states, np.float32)

    def live_delta(fu, fv):
        x = torch.stack([to_tensor(fu, device), to_tensor(fv, device)])[None]   # (1, 2, 3, H, W)
        rope = tok._rope(x)
        y = tok.backbone(x)
        return tok.encode(y[:, 0], y[:, 1], rope).reshape(-1).cpu().numpy()

    snaps_enc = drive(ep, states, imgs, programs, arg_fn, by_ep[ei], delta_fn=live_delta)
    cache = DeltaTokenCache(cache_path, lag=LAG)
    # the cache is indexed GLOBALLY (sorted files x sorted names); map this single-file episode
    with h5py.File(trace_path) as tf:
        stem = os.path.splitext(os.path.basename(trace_path))[0]
        ep_name = sorted(tf.keys())[ei]
    gi = cache.keys.index(f"{stem}/{ep_name}")
    # the cache-driven memory runs exactly as training will: no pixels loaded at all
    snaps_cache = drive(ep, states, None, programs, arg_fn, by_ep[ei], token_fn=cache.token_fn(gi))
    worst = max((np.abs(snaps_enc[t] - snaps_cache[t]).max(), t) for t in snaps_enc)
    n_valid = sum(snaps_cache[t][:, VALID_COL].sum() > 0 for t in snaps_cache)
    print(f"2. cache (pixel-free replay) vs live encoder, {len(snaps_enc)} decision points: "
          f"max diff {worst[0]:.2e} @t={worst[1]} -> {'OK' if worst[0] < 1e-3 else 'FAIL'}; "
          f"cache misses {cache.misses}; "
          f"{n_valid}/{len(snaps_enc)} snapshots carry valid delta rows")


if __name__ == "__main__":
    main()
