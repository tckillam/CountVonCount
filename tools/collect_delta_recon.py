#!/usr/bin/env python3
"""Collect delta-token reconstruction figures for every task and both token families.

Two families of 768-d DeltaTok tokens are queried by the memory (ntp/evomem.py):
  * lag / rolling pairs   -- read() windows D(t-3L,t-2L), D(t-2L,t-L), D(t-L,t)
  * state / album pairs    -- update_call() keyframes D(k-L,k) at primitive call ends
The exact (u,v) pairs the model queries are cached in `delta_pairs` alongside
`delta_tokens` in the cvc_v1 datasets, so pair selection here is the cached set,
tagged by replaying the memory and split into rolling-only vs call-end pairs.

For each of 6 tasks x 2 families x 2 examples the collector:
  1. reads the two cached frames (u, v) from the image-bearing raw trace on RS1,
  2. recomputes f_u, f_v with frozen DINOv3, checks the cached token, decodes
     hDelta(f_u, z_cached) -> f_v_hat, maps all three to RGB with the released
     Amazon-FAR/rgb-head-imagenet RGBHead,
  3. writes a 3-panel PNG (start | ground truth | reconstruction) into demos/,
  4. saves every intermediate as a compressed .npz so a 5-panel figure (oracle
     RGB head + patch-similarity heatmap) can be rebuilt later with --render5
     on any machine, without re-running models or recollecting frames.

Runs on RS1; needs weights/{deltatok-kinetics,rgb-head-imagenet}, tools/deltatok,
the gated DINOv3 in hf_cache, and the image-bearing traces. No simulator is used.

Usage:
    python tools/collect_delta_recon.py --smoke
    python tools/collect_delta_recon.py --out demos/delta_recon
    python tools/collect_delta_recon.py --render5 --out demos/delta_recon
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
W = Path("/mnt/data/ramy/cvc")
RES = 512
EPS_PER_TASK = 6          # deterministic episode sample to choose examples from
PER_FAMILY = 2            # "a couple" of images per task per family

# token dataset (cached delta_pairs/tokens) | image-bearing raw trace | fixed lag
TASKS = {
    "button":  (W / "counting200/cvc_v3/button_val50.h5",  W / "counting200/button_val50.h5",  25),
    "bowl":    (W / "counting200/cvc_v3/bowl_val50.h5",    W / "counting200/bowl_val50.h5",    25),
    "pepper":  (W / "counting200/cvc_v3/pepper_val50.h5",  W / "counting200/pepper_val50.h5",  25),
    "stack":   (W / "cvc_v2/stack_test.h5",                 W / "delete_me/stack_test.h5",      15),
    "sort":    (W / "cvc_v2/sort_test.h5",                  W / "collect_11/sort_test.h5",     15),
    "cleanup": (W / "cvc_v2/cleanup_test.h5",               W / "collect_11/cleanup_test.h5",  15),
}


# ------------------------------------------------------------------------------------------------
# frozen stack (same as tools/visual_recon_test.py)
# ------------------------------------------------------------------------------------------------

def offline_env():
    os.environ.pop("HF_TOKEN", None)          # stray ~/.bashrc token is expired
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HOME", str(REPO / "hf_cache"))


def load_stack(device):
    import torch
    offline_env()
    sys.path.insert(0, str(REPO / "tools" / "deltatok"))
    import torch.nn.modules.module as _tmm
    if not hasattr(torch._C, "_IncompatibleKeys"):
        torch._C._IncompatibleKeys = _tmm._IncompatibleKeys
    from models.deltatok import DeltaTok
    from models.dinov3 import DINOv3
    from models.task_heads import RGBHead
    from training.base import load_sd

    weights = REPO / "weights"
    phi = DINOv3().to(device)
    tok = DeltaTok(backbone=phi,
                   ckpt_path=str(weights / "deltatok-kinetics" / "pytorch_model.bin")).to(device)
    ckpt = weights / "rgb-head-imagenet" / "pytorch_model.bin"
    if not ckpt.is_file():
        raise SystemExit(f"RGB head missing: {ckpt}")
    head = RGBHead(in_size=phi.hidden_size,
                   norm_weight=phi.backbone.norm.weight, norm_bias=phi.backbone.norm.bias,
                   img_mean=phi.processor.image_mean, img_std=phi.processor.image_std).to(device)
    load_sd(head, torch.load(str(ckpt), map_location="cpu"))
    for m in (phi, tok, head):
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
    return phi, tok, head


def reconstruct(phi, tok, head, u, v, z_cached, device):
    """Returns (rgb_u, rgb_v, rgb_v_hat, patch_sim, metrics) for one frame pair."""
    import torch
    import torch.nn.functional as F
    with torch.no_grad():
        return _reconstruct(torch, F, phi, tok, head, u, v, z_cached, device)


def _reconstruct(torch, F, phi, tok, head, u, v, z_cached, device):
    frames = torch.from_numpy(np.stack([u, v])).to(device).permute(0, 3, 1, 2)[None].float()
    rope = tok._rope(frames)
    y = tok.backbone(frames)                              # (1, 2, P, 768)
    f_u, f_v = y[:, 0], y[:, 1]
    z_new = tok.encode(f_u, f_v, rope)                    # (1, 1, 768)
    z = torch.from_numpy(np.asarray(z_cached, np.float32)).to(device).reshape(1, 1, -1)
    f_v_hat = tok.decode(z, f_u, rope)                    # (1, P, 768)

    def to_rgb(f):
        grid = f[0].transpose(0, 1).reshape(f.shape[-1], RES // phi.patch_size,
                                           RES // phi.patch_size)
        return head(grid[None])[0]

    rgb_u, rgb_v, rgb_v_hat = to_rgb(f_u), to_rgb(f_v), to_rgb(f_v_hat)
    sim = F.cosine_similarity(f_v_hat[0], f_v[0], dim=-1).detach().cpu().numpy()
    side = int(np.sqrt(len(sim)))
    patch_sim = sim.reshape(side, side)
    metrics = dict(
        token_mse=float((z_new - z).pow(2).mean()),
        patch_mse=float((f_v_hat - f_v).pow(2).mean()),
        patch_cos_mean=float(np.mean(sim)),
    )
    return (rgb_u, rgb_v, rgb_v_hat), patch_sim.astype(np.float32), metrics


def as_u8(x):
    """(3,H,W) float in 0..1 -> (H,W,3) uint8, un-flipped for display."""
    a = x.detach().cpu().numpy().transpose(1, 2, 0)
    return (np.clip(a, 0, 1) * 255).astype(np.uint8)[::-1].copy()


# ------------------------------------------------------------------------------------------------
# exact cached pairs, tagged by replaying the memory
# ------------------------------------------------------------------------------------------------

def tagged_pairs(ep, samples_ep, programs, arg_fn, lag):
    """Replay one episode; return (rolling, album) sets of clamped (u,v) pairs."""
    from ntp.data import _replay_memory
    from ntp.evomem import StateEvolutionMemory

    rolling, album = set(), set()
    state = {"tag": None}

    def token_fn(u, v):
        (rolling if state["tag"] == "rolling" else album).add((min(u, v), max(u, v)))
        return None

    mem = StateEvolutionMemory(n_objects=len(ep.states[0]), program_ids=programs.id,
                               arg_fn=arg_fn, lag=lag, token_fn=token_fn)
    orig_read, orig_update = mem.read, mem.update_call

    def read():
        state["tag"] = "rolling"
        try:
            return orig_read()
        finally:
            state["tag"] = None

    def update_call(*a, **kw):
        state["tag"] = "album"
        try:
            return orig_update(*a, **kw)
        finally:
            state["tag"] = None

    mem.read, mem.update_call = read, update_call
    _replay_memory(ep, programs, samples_ep, mem)
    return rolling, album


def load_task(task):
    from ntp.data import build_samples, load_h5_episodes
    from ntp.evomem import history_arg_ids
    from ntp.memory import NullMemory
    from ntp.programs import programs_from_episodes

    tok_path, img_path, lag = TASKS[task]
    eps, obj_names = load_h5_episodes(str(tok_path), want_images=False)
    programs = programs_from_episodes(eps, obj_names)
    arg_fn, _ = history_arg_ids(programs)
    samples = build_samples(eps, programs, memory_factory=NullMemory)
    by_ep = {}
    for s in samples:
        by_ep.setdefault(s.exec_ep, []).append(s)
    return dict(tok_path=tok_path, img_path=img_path, lag=lag, episodes=eps,
                programs=programs, arg_fn=arg_fn, by_ep=by_ep)


def candidates(task, info):
    """Cached (u,v) pairs split into rolling-only (lag) and call-end (state) families."""
    import h5py
    with h5py.File(str(info["tok_path"]), "r") as tf, h5py.File(str(info["img_path"]), "r") as imf:
        tok_keys = sorted(tf.keys())
        img_by_seed = {int(imf[k].attrs["seed"]): k for k in imf.keys()}
        out = {"lag": [], "state": []}
        for ei in range(min(EPS_PER_TASK, len(info["episodes"]))):
            tkey = tok_keys[ei]
            tg, ep = tf[tkey], info["episodes"][ei]
            seed = int(ep.seed) if ep.seed is not None else int(tg.attrs.get("seed", -1))
            ikey = img_by_seed.get(seed)
            if ikey is None:
                continue                                  # episodes must align by seed
            ig = imf[ikey]
            assert int(ig.attrs.get("n_steps", -1)) == ep.states.shape[0] - 1, \
                   f"{task}/{tkey}: n_steps mismatch"
            pairs = [tuple(map(int, p)) for p in tg["delta_pairs"][()]]
            tokens = tg["delta_tokens"][()]
            cached = {p: i for i, p in enumerate(pairs)}
            rolling, album = tagged_pairs(ep, info["by_ep"].get(ei, []),
                                          info["programs"], info["arg_fn"], info["lag"])
            for fam, ps in (("lag", rolling - album), ("state", album)):
                for p in ps:
                    if p in cached and p[0] != p[1]:          # skip degenerate zero-span pairs
                        out[fam].append(dict(task=task, family=fam, ep_key=tkey, img_key=ikey,
                                             seed=seed, u=p[0], v=p[1],
                                             token=tokens[cached[p]],
                                             lag=info["lag"]))
        return out


def motion_score(imf, img_key, u, v):
    """Cheap proxy for visible change: |obj_pos[v]-obj_pos[u]|, then true pixel change."""
    g = imf[img_key]
    pos = g["obj_pos"][[u, v]].astype(np.float32)
    return float(np.abs(pos[1] - pos[0]).sum())


def pixel_score(imf, img_key, u, v):
    g = imf[img_key]
    idx = sorted({u, v})
    fr = g["image"][idx].astype(np.float32)
    return float(np.abs(fr[1] - fr[0]).mean())


# ------------------------------------------------------------------------------------------------
# collect
# ------------------------------------------------------------------------------------------------

def collect(args):
    import h5py
    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    data_dir = out / "data"
    out.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    phi, tok, head = load_stack(device)
    manifest = []
    tasks = [args.task] if args.smoke else list(TASKS)
    per = 1 if args.smoke else PER_FAMILY

    for task in tasks:
        info = load_task(task)
        cands = candidates(task, info)
        with h5py.File(str(info["img_path"]), "r") as imf:
            for fam in ("lag", "state"):
                pool = cands[fam]
                # rank: state motion proxy, then true pixel change on the top 12
                pool.sort(key=lambda c: -motion_score(imf, c["img_key"], c["u"], c["v"]))
                short = pool[:12]
                short.sort(key=lambda c: -pixel_score(imf, c["img_key"], c["u"], c["v"]))
                chosen, seen_eps = [], set()
                for c in short:
                    if c["ep_key"] in seen_eps and len(chosen) < per:
                        continue
                    chosen.append(c)
                    seen_eps.add(c["ep_key"])
                    if len(chosen) >= per:
                        break
                if len(chosen) < per:
                    print(f"[warn] {task}/{fam}: only {len(chosen)} of {per} examples", flush=True)

                for c in chosen:
                    g = imf[c["img_key"]]
                    idx = [c["u"], c["v"]]                     # cached pairs are already ordered
                    fr = g["image"][idx]                      # stored [::-1] flipped
                    u, v = fr[0], fr[1]
                    rgbs, patch_sim, metrics = reconstruct(phi, tok, head, u, v, c["token"], device)
                    rgb_u, rgb_v, rgb_v_hat = rgbs

                    start, gt, oracle, recon = (u[::-1].copy(), v[::-1].copy(),
                                               as_u8(rgb_v), as_u8(rgb_v_hat))
                    oracle_u = as_u8(rgb_u)
                    name = f"{task}_{fam}_{c['ep_key']}_u{c['u']:04d}-v{c['v']:04d}"
                    meta = dict(name=name, task=task, family=fam, lag=c["lag"],
                                ep=c["ep_key"], img_ep=c["img_key"], seed=c["seed"],
                                u=c["u"], v=c["v"], **metrics,
                                tok_file=str(info["tok_path"]), img_file=str(info["img_path"]))
                    np.savez_compressed(
                        str(data_dir / f"{name}.npz"),
                        start=start, gt=gt, oracle_u=oracle_u, oracle=oracle, recon=recon,
                        patch_sim=patch_sim, token=np.asarray(c["token"], np.float32),
                        meta_json=json.dumps(meta),
                    )
                    manifest.append(meta)
                    save_triptych(out / f"{name}.png", start, gt, recon, meta)
                    print(f"  {name}: token_mse={metrics['token_mse']:.5f} "
                          f"patch_cos={metrics['patch_cos_mean']:.3f}", flush=True)

    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"wrote {len(manifest)} figures + data to {out}")


def save_triptych(path, start, gt, recon, meta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 5.4))
    panels = [(start, f"start frame (u={meta['u']})"),
              (gt, f"ground truth (v={meta['v']})"),
              (recon, "reconstructed from delta token")]
    for a, (img, title) in zip(ax, panels):
        a.imshow(img)
        a.set_title(title, fontsize=11)
        a.axis("off")
    fig.suptitle(f"{meta['task']} | {meta['family']} delta | lag {meta['lag']} | "
                 f"seed {meta['seed']} {meta['ep']}", fontsize=12)
    fig.tight_layout()
    fig.savefig(str(path), dpi=110)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------
# offline 5-panel re-render from saved data (no models, no RS1)
# ------------------------------------------------------------------------------------------------

def render5(args):
    """Rebuild 5-panel figures from saved .npz — numpy + Pillow only, no models or RS1."""
    from PIL import Image, ImageDraw, ImageFont

    out, data_dir = Path(args.out), Path(args.out) / "data"
    dst = out / "five_panel"
    dst.mkdir(parents=True, exist_ok=True)
    files = sorted(data_dir.glob("*.npz"))
    print(f"rendering {len(files)} five-panel figures from {data_dir}")

    font = None
    for fp in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
               "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"):
        if os.path.isfile(fp):
            font = ImageFont.truetype(fp, 17)
            break
    if font is None:
        font = ImageFont.load_default()

    def heat_rgb(sim):
        s = np.clip(sim, 0, 1)
        stops = np.array([[68, 1, 84], [59, 82, 139], [33, 145, 140],
                          [94, 201, 98], [253, 231, 37]], np.float32)
        x = s * (len(stops) - 1)
        i = np.clip(np.floor(x).astype(int), 0, len(stops) - 2)
        f = (x - i)[..., None]
        return np.clip(stops[i] * (1 - f) + stops[i + 1] * f, 0, 255).astype(np.uint8)

    bar = 34
    for p in files:
        d = np.load(str(p))
        meta = json.loads(str(d["meta_json"])) if "meta_json" in d else {}
        sim = d["patch_sim"]
        k = RES // sim.shape[0]
        heat = np.repeat(np.repeat(heat_rgb(sim), k, axis=0), k, axis=1)
        gt = d["gt"].astype(np.float32)
        overlay = (0.55 * gt + 0.45 * heat.astype(np.float32)).astype(np.uint8)
        panels = [(d["start"], f"start frame (u={meta.get('u', '?')})"),
                  (d["gt"], f"ground truth (v={meta.get('v', '?')})"),
                  (d["oracle"], "head(f_v)  [oracle]"),
                  (d["recon"], "head(f_v_hat)  [delta]"),
                  (overlay, "patch cosine similarity")]
        canvas = Image.new("RGB", (5 * RES, RES + 2 * bar), "white")
        draw = ImageDraw.Draw(canvas)
        title = (f"{meta.get('task', p.stem)} | {meta.get('family', '')} delta | "
                 f"lag {meta.get('lag', '')} | seed {meta.get('seed', '')} {meta.get('ep', '')}")
        draw.text((10, 8), title, fill="black", font=font)
        for j, (img, label) in enumerate(panels):
            x = j * RES
            draw.text((x + 8, bar + 8), label, fill="black", font=font)
            canvas.paste(Image.fromarray(np.asarray(img, np.uint8)), (x, 2 * bar))
        canvas.save(str(dst / f"{p.stem}_5panel.png"))
    print(f"wrote {len(files)} figures to {dst}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(REPO / "demos" / "delta_recon"))
    ap.add_argument("--device", default=None, help="cuda if available, else cpu")
    ap.add_argument("--task", choices=list(TASKS), help="single task (with --smoke)")
    ap.add_argument("--smoke", action="store_true", help="one example per family for one task")
    ap.add_argument("--render5", action="store_true", help="rebuild 5-panel figures from saved .npz")
    args = ap.parse_args()
    if args.render5:
        render5(args)
    else:
        collect(args)


if __name__ == "__main__":
    main()
