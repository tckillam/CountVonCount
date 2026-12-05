"""Supervised training of NTP on expert execution traces.

    uv run python -m ntp.train --data stack_train.h5 --out checkpoints/ntp.pt

Loss = CE(next program) + BCE(EOP) + CE(scoping labels, per spec frame, non-primitive children only)
     + CE / MSE(API args, primitive children only, per present argument).
Minibatches follow NPI's adaptive curriculum: samples are drawn with probability proportional to
the running error of their input program.
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from .data import (MERGE_KINDS, NTPDataset, build_samples, collate, find_reactive_ambiguities,
                   load_h5_episodes, load_h5_files, pair_spec_episodes)
from .evomem import COMPONENTS, SlotProjection, StateEvolutionMemory, history_arg_ids
from .memory import NullMemory
from .model import END, NTP, START, FeatureEncoder, NTPConfig, ObjectStateEncoder
from .programs import ProgramSet, programs_from_episodes


ENCODERS = {"ObjectStateEncoder": ObjectStateEncoder, "FeatureEncoder": FeatureEncoder}
CONTEXT_ENCODERS = {"SlotProjection": SlotProjection}


def compute_losses(out: dict, batch: dict, programs: ProgramSet):
    """Returns (mean loss, per-sample loss for the curriculum, metrics).

    metrics maps name -> (sum, count) so callers can aggregate exactly across batches whose
    sub-populations (e.g. steps that have a scope target) differ in size.
    """
    ce = F.cross_entropy(out["prog_logits"], batch["target_prog"], reduction="none")
    eop = F.binary_cross_entropy_with_logits(out["eop_logit"], batch["eop"], reduction="none")

    scope_valid = batch["scope"] != -100
    scope_ce = F.cross_entropy(out["scope_logits"].flatten(0, 1), batch["scope"].flatten(),
                               reduction="none", ignore_index=-100).view_as(batch["scope"]).float()
    scope = scope_ce.sum(1) / scope_valid.sum(1).clamp(min=1)

    B = len(ce)
    arg = torch.zeros_like(ce)
    metrics: dict[str, tuple[float, int]] = {}
    for name, head in programs.arg_heads().items():
        m = batch[f"argmask/{name}"].float()
        logits, tgt = out["arg_logits"][name], batch[f"arg/{name}"]
        if head.kind == "cat":
            l = F.cross_entropy(logits, tgt.long(), reduction="none")
            hit = (logits.argmax(-1) == tgt).float()
            metrics[f"acc/arg_{name}"] = ((hit * m).sum().item(), int(m.sum().item()))
        else:
            l = F.mse_loss(logits, tgt.float(), reduction="none").mean(-1)
            metrics[f"mse/arg_{name}"] = ((l * m).sum().item(), int(m.sum().item()))
        arg = arg + l * m

    per_sample = ce + eop + scope + arg
    with torch.no_grad():
        metrics["acc/prog"] = ((out["prog_logits"].argmax(-1) == batch["target_prog"]).sum().item(), B)
        metrics["acc/eop"] = (((out["eop_logit"] > 0).float() == batch["eop"]).sum().item(), B)
        has = scope_valid.any(1)
        if has.any():
            st, ed = batch_decode_scope(out["scope_logits"][has], batch["spec_mask"][has])
            y = batch["scope"][has]
            st_t = (y == START).float().argmax(1)
            ed_t = torch.where((y == END).any(1), (y == END).float().argmax(1), st_t)
            metrics["acc/scope"] = (((st == st_t) & (ed == ed_t)).sum().item(), int(has.sum().item()))
        for k, v in (("loss_prog", ce), ("loss_eop", eop), ("loss_scope", scope), ("loss_arg", arg)):
            metrics[k] = (v.sum().item(), B)
    return per_sample.mean(), per_sample.detach(), metrics


def batch_decode_scope(scope_logits: torch.Tensor, mask: torch.Tensor):
    """Batched version of model.decode_scope (argmax P(Start), then argmax P(End) at or after it)."""
    pr = torch.softmax(scope_logits, -1)
    p_st = pr[..., START].masked_fill(~mask, -1)
    st = p_st.argmax(1)
    pos = torch.arange(mask.shape[1], device=mask.device)[None]
    p_ed = pr[..., END].masked_fill(~mask | (pos < st[:, None]), -1)
    return st, p_ed.argmax(1)


def _accumulate(agg: dict, metrics: dict):
    for k, (s, n) in metrics.items():
        a = agg.setdefault(k, [0.0, 0])
        a[0] += s
        a[1] += n


def _finish(agg: dict) -> dict:
    return {k: s / n for k, (s, n) in agg.items() if n}


@dataclass
class TrainConfig:
    epochs: int = 50
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 0.0
    curriculum: bool = True
    curriculum_momentum: float = 0.9
    fit_normalization: bool = True     # fit model input normalisation on the training frames
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 0
    log_every: int = 1
    context_dropout: float = 0.0      # per-sample prob of zeroing the whole 33-slot context
    history_dropout: float = 0.0      # per-sample prob of zeroing the 16 program-history slots
    clip_grad: float = 1.0            # gradient-norm clip (0 disables); guards late loss spikes


def train(model: NTP, programs: ProgramSet, train_ds: NTPDataset, cfg: TrainConfig,
          val_ds: NTPDataset | None = None, log=print,
          best_path: str | None = None, ckpt_extra: dict | None = None) -> list[dict]:
    torch.manual_seed(cfg.seed)
    if cfg.fit_normalization:
        model.set_normalization(torch.cat(train_ds.frames))
    model.to(cfg.device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    prog_of = np.array([s.program for s in train_ds.samples])
    err = np.ones(len(programs))         # running loss per input program
    history = []
    best = [float("inf")]                # best val total loss (for best-val checkpointing)
    for epoch in range(cfg.epochs):
        model.train()
        if cfg.curriculum:
            w = err[prog_of] / np.bincount(prog_of, minlength=len(programs))[prog_of]
            sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), len(train_ds))
            dl = DataLoader(train_ds, cfg.batch_size, sampler=sampler, collate_fn=collate)
        else:
            dl = DataLoader(train_ds, cfg.batch_size, shuffle=True, collate_fn=collate)
        agg = {}
        prog_loss, prog_cnt = np.zeros(len(programs)), np.zeros(len(programs))
        for batch in dl:
            batch = {k: v.to(cfg.device) for k, v in batch.items()}
            if model.context_encoder is not None and (cfg.context_dropout or cfg.history_dropout):
                ctx = batch["context"]
                if cfg.context_dropout:      # zero the whole context (fallback path stays trained)
                    drop = torch.rand(ctx.shape[0], device=ctx.device) < cfg.context_dropout
                    ctx[drop] = 0.0
                if cfg.history_dropout:      # zero the 16 program-history slots (17..32)
                    drop = torch.rand(ctx.shape[0], device=ctx.device) < cfg.history_dropout
                    ctx[drop, 17:33] = 0.0
            out = model(batch["program"], batch["spec"], batch["spec_mask"], batch["state"],
                        batch["context"] if model.context_encoder is not None else None)
            loss, per, m = compute_losses(out, batch, programs)
            opt.zero_grad()
            loss.backward()
            if cfg.clip_grad:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_grad)
            opt.step()
            np.add.at(prog_loss, batch["program"].cpu().numpy(), per.cpu().numpy())
            np.add.at(prog_cnt, batch["program"].cpu().numpy(), 1)
            _accumulate(agg, m)
        seen = prog_cnt > 0
        err[seen] = cfg.curriculum_momentum * err[seen] + (1 - cfg.curriculum_momentum) * (
            prog_loss[seen] / prog_cnt[seen])
        rec = {"epoch": epoch, **{f"train/{k}": v for k, v in _finish(agg).items()}}
        if val_ds is not None:
            rec.update({f"val/{k}": v for k, v in evaluate(model, programs, val_ds, cfg).items()})
            if best_path is not None:
                val_loss = sum(v for k, v in rec.items() if k.startswith("val/loss"))
                if val_loss < best[0]:
                    best[0] = val_loss
                    save_checkpoint(best_path, model, programs,
                                    {**(ckpt_extra or {}), "best_epoch": epoch,
                                     "best_val_loss": val_loss})
                    log(f"best val loss {val_loss:.4f} (epoch {epoch}) -> {best_path}")
        history.append(rec)
        if log and (epoch % cfg.log_every == 0 or epoch == cfg.epochs - 1):
            log(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()))
    return history


@torch.no_grad()
def evaluate(model: NTP, programs: ProgramSet, ds: NTPDataset, cfg: TrainConfig) -> dict:
    """Teacher-forced per-step metrics (not task success: that needs the simulator)."""
    model.eval()
    agg = {}
    for batch in DataLoader(ds, cfg.batch_size, collate_fn=collate):
        batch = {k: v.to(cfg.device) for k, v in batch.items()}
        out = model(batch["program"], batch["spec"], batch["spec_mask"], batch["state"],
                    batch["context"] if model.context_encoder is not None else None)
        _accumulate(agg, compute_losses(out, batch, programs)[2])
    return _finish(agg)


# ------------------------------------------------------------------------------------------------
# Checkpoints
# ------------------------------------------------------------------------------------------------

def save_checkpoint(path: str, model: NTP, programs: ProgramSet, extra: dict | None = None):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    enc = model.obs_encoder
    ce = model.context_encoder
    torch.save({
        "state_dict": model.state_dict(),
        "config": model.cfg.to_dict(),
        "programs": programs.to_dict(),
        "obs_encoder": {"type": type(enc).__name__, **getattr(enc, "init_kwargs", {})},
        "context_encoder": None if ce is None else
        {"type": type(ce).__name__, **getattr(ce, "init_kwargs", {})},
        "extra": extra or {},
    }, path)


def load_checkpoint(path: str, obs_encoder=None, context_encoder=None, map_location="cpu"):
    ck = torch.load(path, map_location=map_location, weights_only=True)  # tensors + plain dicts only
    programs = ProgramSet.from_dict(ck["programs"])
    if obs_encoder is None:
        spec = dict(ck["obs_encoder"])
        kind = spec.pop("type")
        if kind not in ENCODERS or not spec:
            raise ValueError(f"cannot rebuild obs encoder {kind!r}; pass obs_encoder= explicitly")
        obs_encoder = ENCODERS[kind](**spec)
    if context_encoder is None and ck.get("context_encoder"):
        spec = dict(ck["context_encoder"])
        kind = spec.pop("type")
        if kind not in CONTEXT_ENCODERS:
            raise ValueError(f"cannot rebuild context encoder {kind!r}; pass context_encoder= "
                             "explicitly (checkpoints made before the memory extension have none)")
        context_encoder = CONTEXT_ENCODERS[kind](**spec)
    model = NTP(NTPConfig.from_dict(ck["config"]), obs_encoder, context_encoder)
    model.load_state_dict(ck["state_dict"])
    return model, programs, ck["extra"]


# ------------------------------------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------------------------------------

def _file_kind(path: str) -> str:
    import h5py
    with h5py.File(path, "r") as f:
        g = f[sorted(f.keys())[0]]
        return str(f.attrs.get("task_kind") or g.attrs.get("task_kind") or g.attrs.get("task", ""))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, nargs="+", help="HDF5 file(s) from datasets/collect*.py")
    ap.add_argument("--val-data", nargs="+", help="optional held-out HDF5 file(s)")
    ap.add_argument("--out", default="checkpoints/ntp.pt")
    ap.add_argument("--spec-stride", type=int, default=10, help="demo subsampling stride")
    ap.add_argument("--pair", choices=["self", "task"], default="self")
    ap.add_argument("--memory", choices=["none", "evomem"], default="none",
                    help="evomem: state-evolution memory (33 slots) + SlotProjection context")
    ap.add_argument("--lag", type=int, default=15, help="control steps per delta-token pair")
    ap.add_argument("--delta-cache",
                    help="HDF5 from tools/compute_delta_tokens.py: replay uses cached DeltaTok "
                         "tokens instead of running the frozen encoders (todo 5)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--no-curriculum", action="store_true")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--device", default=TrainConfig.device)
    ap.add_argument("--seed", type=int, default=0, help="torch seed (init, batch order)")
    ap.add_argument("--context-dropout", type=float, default=0.0,
                    help="per-sample prob of zeroing the whole memory context (recipe-v2 shortcut fix)")
    ap.add_argument("--history-dropout", type=float, default=0.0,
                    help="per-sample prob of zeroing the 16 program-history slots")
    ap.add_argument("--components", choices=["all", *COMPONENTS], default="all",
                    help="keep one memory slot group active and zero the other two "
                         "(single-component study; default: all three)")
    ap.add_argument("--clip-grad", type=float, default=1.0,
                    help="gradient-norm clip; 0 disables")
    ap.add_argument("--merge-moves", choices=["auto", "on", "off"], default="auto",
                    help="fold consecutive same-object moves (ntp.data.merge_moves); auto = on for the NTP tasks")
    args = ap.parse_args(argv)

    merge = {"auto": None, "on": True, "off": False}[args.merge_moves]
    episodes, obj_names = load_h5_files(args.data, want_images=False, merge=merge)
    # ^ training never reads pixels (core frames come from the states; delta tokens come from
    #   the cache) - and a full image-bearing trace decompresses to ~65 GB, so never load eagerly
    merged = merge if merge is not None else _file_kind(args.data[0]) in MERGE_KINDS
    programs = programs_from_episodes(episodes, obj_names)
    print(f"{len(episodes)} episodes, objects={obj_names}")
    print(f"programs={[p.name for p in programs.programs]}, modes={list(programs['move_to'].args[1].choices)}")

    context_encoder, memory_factory, memory_for_episode = None, NullMemory, None
    if args.memory == "evomem":
        arg_fn, n_arg_ids = history_arg_ids(programs)
        context_encoder = SlotProjection(state_dim=3 * len(obj_names), n_programs=len(programs),
                                         n_arg_ids=n_arg_ids, components=args.components)
        memory_kwargs = dict(n_objects=len(obj_names), program_ids=programs.id, arg_fn=arg_fn,
                             lag=args.lag)
        if args.delta_cache:
            from .delta_cache import DeltaTokenCache
            paths = [p.strip() for p in args.delta_cache.split(",") if p.strip()]
            caches = [DeltaTokenCache(p, lag=args.lag) for p in paths]
            if not any(c.has_lag(args.lag) for c in caches):
                raise SystemExit(f"--delta-cache has no tokens for lag {args.lag}")

            def token_fn(ep):                        # first cache that carries this episode
                for c in caches:
                    try:
                        return c.token_fn(ep)
                    except KeyError:
                        continue
                raise KeyError(f"delta caches {args.delta_cache} have no episode for "
                               f"(task_id={ep.task_id!r}, seed={ep.seed})")

            missing = [ep for ep in episodes
                       if not any((ep.task_id, ep.seed) in c.index_keys() for c in caches)]
            if missing:
                raise SystemExit(f"--delta-cache: {len(missing)} train episodes missing tokens, "
                                 f"e.g. {(missing[0].task_id, missing[0].seed)}")
            v_missing = 0
            if args.val_data:
                v_eps_preview, _ = load_h5_files(args.val_data, want_images=False)
                v_missing = sum(1 for ep in v_eps_preview
                                if not any((ep.task_id, ep.seed) in c.index_keys() for c in caches))
            print(f"delta cache: {[os.path.basename(p) for p in args.delta_cache.split(',')]} "
                  f"lag {args.lag} ({v_missing} val episodes without tokens -> those delta rows "
                  f"stay invalid)")
            memory_for_episode = lambda ep, ei: StateEvolutionMemory(  # noqa: E731
                **memory_kwargs, token_fn=token_fn(ep))
        else:
            memory_factory = lambda: StateEvolutionMemory(**memory_kwargs)  # noqa: E731
            if all(ep.memory_frames is None for ep in episodes):
                print("NOTE: trace has no images; delta-token rows stay invalid until todo item 5 "
                      "(cache DINOv3+DeltaTok deltas, then pass them to the memory as delta_fn).")

    samples = build_samples(episodes, programs, args.spec_stride, args.pair,
                            memory_factory=memory_factory, memory_for_episode=memory_for_episode)
    if args.pair == "task":
        own = sum(i == j for i, j in enumerate(pair_spec_episodes(episodes, "task")))
        print(f"pair=task: {own} of {len(episodes)} episodes have no other same-task demo (use their own)")
    amb = find_reactive_ambiguities(episodes, samples)
    if amb:
        a, b = amb[0]
        print(f"WARNING: {len(amb)} reactively ambiguous steps (identical input, different target),"
              f" e.g. in {programs.name(a.program)}: {programs.name(a.target_prog)} then"
              f" {programs.name(b.target_prog)} from the same state. A memory-less core will loop"
              " there; see docs/ntp.md section 9 (reactive ambiguity).")
    train_ds = NTPDataset(episodes, samples, programs, args.spec_stride)
    val_ds = None
    if args.val_data:
        v_eps, v_names = load_h5_files(args.val_data, want_images=False, merge=merge)
        assert v_names == obj_names, "train/val object sets differ"
        v_prog = programs_from_episodes(v_eps, v_names)
        extra = ({p.name for p in v_prog.programs} - {p.name for p in programs.programs}) | (
            set(v_prog["move_to"].args[1].choices) - set(programs["move_to"].args[1].choices))
        if extra:
            raise SystemExit(f"val data uses programs / modes not in the training data: {sorted(extra)}")
        val_ds = NTPDataset(v_eps, build_samples(v_eps, programs, args.spec_stride, args.pair,
                                                 memory_factory=memory_factory,
                                                 memory_for_episode=memory_for_episode),
                            programs, args.spec_stride)
    print(f"{len(train_ds)} training samples" + (f", {len(val_ds)} val" if val_ds else ""))

    enc = ObjectStateEncoder(n_objects=len(obj_names), obj_dim=3, robot_dim=4, hidden=args.hidden)
    model = NTP(NTPConfig(len(programs), programs.arg_heads(), hidden=args.hidden), enc,
                context_encoder)
    if context_encoder is not None:                    # fit slot normalisation on the demo states
        context_encoder.set_normalization(
            np.concatenate([ep.states.reshape(-1, 3 * len(obj_names))
                            for ep in episodes if ep.states is not None]))
    cfg = TrainConfig(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                      curriculum=not args.no_curriculum, device=args.device, seed=args.seed,
                      context_dropout=args.context_dropout, history_dropout=args.history_dropout,
                      clip_grad=args.clip_grad or 0.0)
    ckpt_extra = {"spec_stride": args.spec_stride, "merge_moves": merged, "pair": args.pair,
                  "seed": args.seed, "lag": args.lag, "memory": args.memory,
                  "context_dropout": args.context_dropout, "history_dropout": args.history_dropout,
                  "components": args.components}
    hist = train(model, programs, train_ds, cfg, val_ds,
                 best_path=f"{args.out}.best" if val_ds is not None else None,
                 ckpt_extra=ckpt_extra)
    save_checkpoint(args.out, model.cpu(), programs, {**ckpt_extra, "history": hist})
    print(f"saved {args.out}")
    print(json.dumps(hist[-1], indent=1))


if __name__ == "__main__":
    main()
