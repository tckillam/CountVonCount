"""Teacher-forced diagnosis of CVC checkpoints (inference only).

Builds the validation samples exactly like training (StateEvolutionMemory driven over the logged timeline,
delta tokens from the cvc_v1 file itself) and scores each checkpoint with one input changed at a time:

  full                  nothing changed (reproduces the checkpoint's stored val/* metrics)
  no_memory             all 33 memory slots zeroed (valid bits included)
  no_history            the 16 program-history slots zeroed
  no_deltas             the 8 delta-token slots zeroed
  no_states             the 9 state slots zeroed
  memory_from_other_ep  memory taken from a random sample of a different episode
  spec_from_other_ep    demo taken from a different episode with the same subsampled length

  --positions   object accuracy by decision index / history fill / calling program, and what the wrong
                objects of the first checkpoint are (a later demo target, an earlier one, or absent)
  --first-step  the program each model predicts at the first decision of every episode

Usage:
  python tools/diagnose_cvc.py --ckpt checkpoints/cvc/checkpoints/sort_cvc_r1.pt \
      checkpoints/cvc/checkpoints/sort_cvc_r2.pt --data cvc/sort_test.h5 --lag 15 \
      --ntp checkpoints/sort.pt --positions
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from ntp.data import NTPDataset, build_samples, collate, load_h5_files, subsample_index  # noqa: E402
from ntp.delta_cache import DeltaTokenCache  # noqa: E402
from ntp.evomem import (ALBUM_DELTA_SLOTS, ANCHOR_DELTA_SLOTS, HISTORY_SLOTS, STATE_SLOTS,  # noqa: E402
                        VALID_COL, StateEvolutionMemory, history_arg_ids)
from ntp.train import _accumulate, _finish, compute_losses, load_checkpoint  # noqa: E402

VARIANTS = ["full", "no_memory", "no_history", "no_deltas", "no_states",
            "no_anchor_deltas", "no_album_deltas", "memory_from_other_ep", "spec_from_other_ep"]
METRICS = ("acc/prog", "acc/arg_obj", "acc/scope", "acc/eop")


def ablate(samples, eps, stride, name, rng):
    """Copy of `samples` with one input changed. Returns (samples, n_changed)."""
    ep_of = np.array([s.exec_ep for s in samples])
    spec_len = [len(subsample_index(len(ep.frames), stride)) for ep in eps]
    out, changed = [], 0
    for s in samples:
        c, spec_ep = s.context.copy(), s.spec_ep
        if name == "no_memory":
            c[:] = 0
        elif name == "no_history":
            c[list(HISTORY_SLOTS)] = 0
        elif name == "no_deltas":
            c[list(ANCHOR_DELTA_SLOTS + ALBUM_DELTA_SLOTS)] = 0
        elif name == "no_anchor_deltas":
            # rolling lag pairs D(t-L,t), D(t-2L,t-L), D(t-3L,t-2L)
            c[list(ANCHOR_DELTA_SLOTS)] = 0
        elif name == "no_album_deltas":
            # one album pair D(k-L,k) per primitive call end
            c[list(ALBUM_DELTA_SLOTS)] = 0
        elif name == "no_states":
            c[list(STATE_SLOTS)] = 0
        elif name == "memory_from_other_ep":
            c = samples[rng.choice(np.flatnonzero(ep_of != s.exec_ep))].context.copy()
        elif name == "spec_from_other_ep":
            # same length, so every scope window stays valid
            cand = [e for e in range(len(eps)) if e != s.exec_ep and spec_len[e] == spec_len[s.spec_ep]]
            if cand:
                spec_ep = int(rng.choice(cand))
        changed += (spec_ep != s.spec_ep) if name == "spec_from_other_ep" else 1
        out.append(type(s)(**{**s.__dict__, "context": c, "spec_ep": spec_ep}))
    return out, changed


@torch.no_grad()
def forward_all(model, ds, device, batch_size=256):
    """Yields (batch, model output) over the whole dataset, in order."""
    model.to(device).eval()
    for b in DataLoader(ds, batch_size, collate_fn=collate):
        b = {k: v.to(device) for k, v in b.items()}
        o = model(b["program"], b["spec"], b["spec_mask"], b["state"],
                  b["context"] if model.context_encoder is not None else None)
        yield b, o


def score(model, programs, ds, device):
    agg = {}
    for b, o in forward_all(model, ds, device):
        _accumulate(agg, compute_losses(o, b, programs)[2])
    r = _finish(agg)
    return {k: r[k] for k in METRICS if k in r}


def fmt(r):
    return "  ".join(f"{k.split('/')[1]} {100 * v:5.1f}" for k, v in r.items())


def positions(models, programs, eps, samples, stride, device):
    ds = NTPDataset(eps, samples, programs, stride)
    pred = {k: torch.cat([o["arg_logits"]["obj"].argmax(-1).cpu() for _, o in forward_all(m, ds, device)]).numpy()
            for k, m in models.items()}
    has = np.array([bool(s.args["obj"][1]) for s in samples])
    tgt = np.array([int(s.args["obj"][0]) for s in samples])
    nhist = np.array([int(s.context[list(HISTORY_SLOTS), VALID_COL].sum()) for s in samples])
    parent = np.array([programs.name(s.program) for s in samples])
    rank, cnt = np.zeros(len(samples), int), collections.Counter()
    for i, s in enumerate(samples):                    # index of this object decision within its episode
        if has[i]:
            rank[i], cnt[s.exec_ep] = cnt[s.exec_ep], cnt[s.exec_ep] + 1

    def row(label, m):
        print(f"  {label:18s} n={m.sum():5d}", " ".join(f"{100 * (pred[k][m] == tgt[m]).mean():8.1f}" for k in pred))

    print("\nobject accuracy;", "  ".join(pred))
    print(" by object-decision index within the episode")
    for lo, hi in [(0, 4), (4, 8), (8, 12), (12, 16), (16, 20), (20, 30)]:
        row(f"{lo}-{hi - 1}", has & (rank >= lo) & (rank < hi))
    print(" by history-buffer fill")
    for lo, hi in [(0, 8), (8, 16), (16, 17)]:
        row(f"hist {lo}-{hi - 1}", has & (nhist >= lo) & (nhist < hi))
    print(" by calling program")
    for pr in sorted(set(parent[has])):
        row(pr, has & (parent == pr))

    first = next(iter(pred))
    targets = collections.defaultdict(list)
    for i in np.flatnonzero(has):
        targets[samples[i].exec_ep].append((rank[i], tgt[i]))
    kinds = collections.Counter()
    for i in np.flatnonzero(has & (pred[first] != tgt)):
        seq = targets[samples[i].exec_ep]
        past = {o for r, o in seq if r < rank[i]}
        future = {o for r, o in seq if r > rank[i]}
        p = pred[first][i]
        kinds["a later demo target (skip ahead)" if p in future else
              "an earlier target (repeat)" if p in past else "not a target in this episode"] += 1
    print(f"\n{first}: the wrong object is", dict(kinds))


def first_step(models, programs, eps, samples, stride, device):
    """Program predicted at the first decision (state_t == 0) of every episode, per calling program."""
    idx = [i for i, s in enumerate(samples) if s.state_t == 0]
    ds = NTPDataset(eps, [samples[i] for i in idx], programs, stride)
    print("\nfirst-step program choice: (caller, target, predicted): count")
    for k, m in models.items():
        pred = torch.cat([o["prog_logits"].argmax(-1).cpu() for _, o in forward_all(m, ds, device)]).tolist()
        c = collections.Counter((programs.name(samples[i].program), programs.name(samples[i].target_prog),
                                 programs.name(p)) for i, p in zip(idx, pred))
        print(f"  {k}: {dict(c)}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", nargs="+", required=True, help="CVC checkpoints (same task)")
    ap.add_argument("--data", required=True, help="cvc_v1 validation file (its own delta-token source)")
    ap.add_argument("--lag", type=int, required=True, help="delta lag the checkpoints were trained with")
    ap.add_argument("--ntp", default=None, help="optional NTP checkpoint for comparison (full + spec swap)")
    ap.add_argument("--positions", action="store_true")
    ap.add_argument("--first-step", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--json-out", default=None,
                    help="also write the teacher-forced scores as structured JSON (for the component analysis)")
    ap.add_argument("--variants", nargs="+", default=None,
                    help="run only these variants (default: all of VARIANTS); keeps RAM/time low")
    args = ap.parse_args(argv)
    variants = args.variants or VARIANTS

    _, programs, extra = load_checkpoint(args.ckpt[0])
    stride = int(extra.get("spec_stride", 10))
    eps, names = load_h5_files(args.data, want_images=False, merge=bool(extra.get("merge_moves")))
    cache = DeltaTokenCache(args.data, lag=args.lag)
    arg_fn, _ = history_arg_ids(programs)

    def memory_for_episode(ep, ei):
        return StateEvolutionMemory(n_objects=len(names), program_ids=programs.id, arg_fn=arg_fn,
                                    lag=args.lag, token_fn=cache.token_fn(ep))

    samples = build_samples(eps, programs, stride, "self", memory_for_episode=memory_for_episode)
    print(f"{args.data}: {len(eps)} episodes, {len(samples)} samples, lag {args.lag}")

    rng = np.random.default_rng(args.seed)
    datasets = {}
    for v in variants:
        smp, n = (samples, len(samples)) if v == "full" else ablate(samples, eps, stride, v, rng)
        datasets[v] = NTPDataset(eps, smp, programs, stride)
        if v == "spec_from_other_ep":
            print(f"spec swapped for {n} of {len(samples)} samples (the rest have no same-length demo)")

    models = {os.path.basename(c): load_checkpoint(c)[0] for c in args.ckpt}
    out_scores = {"data": args.data, "lag": args.lag, "episodes": len(eps), "samples": len(samples),
                  "variants": variants, "models": {}}
    for k, m in models.items():
        print(f"== {k}")
        out_scores["models"][k] = {}
        for v in variants:
            r = score(m, programs, datasets[v], args.device)
            out_scores["models"][k][v] = {kk: float(vv) for kk, vv in r.items()}
            print(f"  {v:22s}", fmt(r))
    if args.ntp:
        m, p2, _ = load_checkpoint(args.ntp)
        if [p.name for p in p2.programs] != [p.name for p in programs.programs]:
            raise SystemExit(f"{args.ntp}: program set differs from the CVC checkpoints")
        k = os.path.basename(args.ntp)
        models[k] = m
        out_scores["models"][k] = {}
        print(f"== NTP {k}")
        for v in ("full", "spec_from_other_ep"):
            if v not in datasets:
                continue
            r = score(m, programs, datasets[v], args.device)
            out_scores["models"][k][v] = {kk: float(vv) for kk, vv in r.items()}
            print(f"  {v:22s}", fmt(r))

    if args.positions:
        positions(models, programs, eps, samples, stride, args.device)
    if args.first_step:
        first_step(models, programs, eps, samples, stride, args.device)
    if args.json_out:
        os.makedirs(os.path.dirname(args.json_out) or ".", exist_ok=True)
        tmp = args.json_out + ".tmp"
        with open(tmp, "w") as f:
            json.dump(out_scores, f, indent=1)
        os.replace(tmp, args.json_out)
        print(f"wrote {args.json_out}")


if __name__ == "__main__":
    main()
