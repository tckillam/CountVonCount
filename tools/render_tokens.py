"""render_tokens.py: build delta_tokens_v1 caches from the published NTP traces (state-only).

The published traces have no frames; frames are re-rendered by replaying each episode's logged
`action` rows through the collector env (verified: frame-0 exact, ~0.03 mm mean obj_pos error).
Frames are rendered per episode, tokenized for every candidate lag in the same pass, and discarded
immediately — peak RAM is one episode's frames (~250 MB), never a full image-bearing trace.

The pair sets are exactly the memory's training-time queries: `record_pairs` drives
`ntp.data._replay_memory` with a recording memory, identical to tools/compute_delta_tokens.py.
Cache format = delta_tokens_v1, one file per task covering all its splits (groups "<stem>/<ep>"),
episodes identified by (task_id, seed) — DeltaTokenCache-compatible.

Usage: python tools/render_tokens.py --task button --data /mnt/data/ramy/cvc/ntp_published \
          --files button_train.h5 button_val.h5 --lags 15 20 25 30 \
          --out /mnt/data/ramy/cvc/render_tokens/button.h5 [--episodes N] [--batch 8]
"""
import argparse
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

from ntp.data import build_samples, load_h5_episodes  # noqa: E402
from ntp.evomem import history_arg_ids  # noqa: E402
from ntp.memory import NullMemory  # noqa: E402
from ntp.programs import programs_from_episodes  # noqa: E402
from ntp.rollout import make_sim, reset_episode, episode_kind  # noqa: E402
from tools.compute_delta_tokens import encode_pairs, load_encoder, record_pairs  # noqa: E402


def render_episode(env, p, actions):
    """Replay the logged actions; return T+1 uint8 frames aligned with the stored timeline
    (frame t = the observation matching stored state row t; frame 0 = the reset obs)."""
    frames = [np.asarray(p.obs["agentview_image"][::-1], np.uint8)]
    for t in range(1, len(actions)):
        obs_dict, _, _, _ = env.step(np.asarray(actions[t], np.float64))
        frames.append(np.asarray(obs_dict["agentview_image"][::-1], np.uint8))
    return frames


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, help="cache label (e.g. button)")
    ap.add_argument("--data", required=True, help="directory with the published raw-trace .h5 files")
    ap.add_argument("--files", nargs="+", required=True, help="raw-trace files, sorted load order")
    ap.add_argument("--lags", type=int, nargs="+", required=True)
    ap.add_argument("--out", required=True, help="output delta_tokens_v1 cache path")
    ap.add_argument("--episodes", type=int, default=None, help="limit (smoke tests)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    os.environ.setdefault("HF_HOME", str(Path(REPO, "hf_cache")))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.pop("HF_TOKEN", None)

    import logging
    logging.getLogger("robosuite_logs").setLevel(logging.ERROR)

    # ---- load all splits: flat list of (stem, ep_name, episode, spec, actions) -----------------
    items, obj_names = [], None
    task_file = None
    for fname in args.files:
        path = os.path.join(args.data, fname)
        stem = os.path.splitext(fname)[0]
        eps, obj_names = load_h5_episodes(path, want_images=False)
        hf = h5py.File(path, "r")
        names = sorted(hf.keys())
        if len(names) != len(eps):
            raise SystemExit(f"{path}: {len(eps)} episodes loaded but {len(names)} groups on disk "
                             f"(failed episodes on disk? renderer assumes loader keeps all)")
        if not task_file:
            task_file = str(hf.attrs.get("task_file", "")) or None
            if task_file:
                task_file = str(Path(REPO, "datasets") / os.path.basename(task_file))
        specs = [json.loads(hf[k].attrs["spec"]) for k in names]
        for name, ep, spec in zip(names, eps, specs):
            items.append((stem, name, ep, spec, hf))
    if args.episodes:
        items = items[:args.episodes]
        for stem, name, ep, spec, hf in items:
            pass
    print(f"{args.task}: {len(items)} episodes, {len(obj_names)} slots", flush=True)

    episodes = [it[2] for it in items]
    kind = episode_kind(items[0][4], items[0][4][items[0][1]])
    programs = programs_from_episodes(episodes, obj_names)
    arg_fn, _ = history_arg_ids(programs)
    samples = build_samples(episodes, programs, memory_factory=NullMemory)
    by_ep: dict[int, list] = {}
    for s in samples:
        by_ep.setdefault(s.exec_ep, []).append(s)

    # one env per task, re-tasked per episode (same as rollout.evaluate); frames need the camera
    env, p = make_sim(kind, task_file, False, items[0][3], use_images=True)
    tok = load_encoder(args.device)

    n_eps = n_pairs = 0
    t0 = time.perf_counter()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with h5py.File(args.out, "a") as cache:
        done = set()
        for k in list(cache.keys()):
            g = cache[k]
            if all(f"tokens_l{lag}" in g for lag in args.lags):
                done.add(k)
        keys = [k.decode() if isinstance(k, bytes) else str(k)
                for k in (cache["keys"][()] if "keys" in cache else [])]

        for ei, (stem, name, ep, spec, hf) in enumerate(items):
            key = f"{stem}/{name}"
            if key in done:
                continue
            actions = np.asarray(hf[name]["action"], np.float32)
            reset_episode(env, p, kind, spec, int(ep.seed))
            frames = render_episode(env, p, actions)
            assert len(frames) == len(ep.states), f"{key}: {len(frames)} frames vs {len(ep.states)} states"
            ep.memory_frames = np.zeros((len(ep.states), 1, 1, 3), np.uint8)
            g = cache.create_group(key)
            g.attrs.update(task_id=ep.task_id, seed=-1 if ep.seed is None else int(ep.seed))
            for lag in args.lags:
                pairs = record_pairs(ep, by_ep.get(ei, []), programs, arg_fn, lag)
                if not pairs:
                    continue
                idxs = sorted({i for uv in pairs for i in uv})
                pos = {idx: k for k, idx in enumerate(idxs)}
                fr = {idx: frames[idx] for idx in idxs}
                tokens = encode_pairs(tok, fr, pairs, args.batch, args.device)
                g.create_dataset(f"pairs_l{lag}", data=np.asarray(pairs, np.int32))
                g.create_dataset(f"tokens_l{lag}", data=tokens)
                n_pairs += len(pairs)
            del frames
            done.add(key)
            if key not in keys:
                keys.append(key)
            n_eps += 1
            if n_eps % 10 == 0:
                print(f"{args.task}: {n_eps} eps, {n_pairs} pairs, "
                      f"{time.perf_counter() - t0:.0f}s", flush=True)
        if "keys" in cache:
            del cache["keys"]
        cache.create_dataset("keys", data=np.asarray(keys, "S"))
        cache.attrs.update(format="delta_tokens_v1", lags=json.dumps(args.lags),
                           dino="facebook/dinov3-vitb16-pretrain-lvd1689m",
                           deltatok="Amazon-FAR/deltatok-kinetics", created=time.strftime("%F %T"))
    env.close()
    print(f"{args.task} DONE: {n_eps} episodes, {n_pairs} pairs, {time.perf_counter() - t0:.0f}s",
          flush=True)


if __name__ == "__main__":
    main()
