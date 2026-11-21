#!/usr/bin/env python3
"""Smoke test for the frozen DINOv3 + DeltaTok delta-token pipeline (todo items 2.8-2.17).

Two frames -> DINOv3 features -> one 768-d delta token -> decode -> reconstructed second frame.

    uv run python tools/smoke_test_deltatok.py --stub      # offline: pipeline logic with a stub
    uv run python tools/smoke_test_deltatok.py             # real weights (see below)

While the lab network is down, `--stub` exercises every pipeline step with a deterministic
frozen stand-in for DINOv3/DeltaTok. The real mode additionally needs (todo 2.6/2.7):

    weights/                     facebook/dinov3-vitb16-pretrain-lvd1689m   (gated; hf auth login)
                                 Amazon-FAR/deltatok-kinetics/pytorch_model.bin
    tools/deltatok/              github.com/amazon-far/deltatok (config: deltatok_vitb_dinov3_
                                 vitb_kinetics.yaml, frame_size 512)

Set HF_HOME inside the repo (e.g. weights/hf_cache) before `hf auth login` so the token and
the gated DINOv3 weights never leave the project folder. Frames come from a synthetic scene by
default (`--source png --frame-u/--frame-v` for real images, `--source mujoco` once MuJoCo is
installed). `--flip` applies the vertical flip of datasets/collect.py:80.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

RES = (512, 512)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ------------------------------------------------------------------------------------------------
# Frames (todo 2.8)
# ------------------------------------------------------------------------------------------------

def synthetic_pair(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic toy scene: a table, two blocks and a gripper; frame v moves one block."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:RES[0], 0:RES[1]]
    base = np.stack([(yy / RES[0]), (xx / RES[1]), np.full(RES, 0.4)], -1)
    blocks = {"a": (128, 256), "b": (384, 256)}

    def render(moved: bool) -> np.ndarray:
        img = base.copy()
        for color, (bx, by) in zip((0.8, 0.2), blocks.values()):
            if moved and color < 0.5:
                bx, by = bx - 60, by + 40            # frame v: block "b" moved
            img[(yy > by - 24) & (yy < by + 24) & (xx > bx - 24) & (xx < bx + 24)] = color
        gx = 256 + (40 if moved else 0)              # and the gripper travelled with it
        img[(yy > 40) & (yy < 90) & (xx > gx - 8) & (xx < gx + 8)] = 0.9
        img[::16] *= 0.98                           # light texture so features aren't constant
        return (img * 255).astype(np.uint8)

    return render(False), render(True)


def load_frames(args) -> tuple[np.ndarray, np.ndarray]:
    if args.source == "synthetic":
        u, v = synthetic_pair()
    elif args.source == "png":
        from PIL import Image
        u = np.asarray(Image.open(args.frame_u).convert("RGB").resize(RES))
        v = np.asarray(Image.open(args.frame_v).convert("RGB").resize(RES))
    elif args.source == "mujoco":
        raise SystemExit("--source mujoco needs the datasets env; run it once MuJoCo is "
                         "installed (network is down meanwhile).")
    if args.flip:                                   # collect.py:80 stores frames upside down
        u, v = u[::-1].copy(), v[::-1].copy()
    return u, v


# ------------------------------------------------------------------------------------------------
# Preprocess (todo 2.9)
# ------------------------------------------------------------------------------------------------

def preprocess(img: np.ndarray, device: str) -> torch.Tensor:
    """uint8 (H, W, 3) -> normalized float32 (1, 3, 512, 512) (todo 2.9)."""
    x = torch.from_numpy(np.ascontiguousarray(img)).to(device).permute(2, 0, 1)[None].float() / 255.0
    if x.shape[-2:] != RES:
        x = F.interpolate(x, size=RES, antialias=True)
    mean = torch.tensor(IMAGENET_MEAN, device=device)[:, None, None]
    std = torch.tensor(IMAGENET_STD, device=device)[:, None, None]
    return (x - mean) / std


# ------------------------------------------------------------------------------------------------
# Models (todo 2.10)
# ------------------------------------------------------------------------------------------------

class _StubBackbone(nn.Module):
    """Deterministic stand-in for DINOv3 ViT-B/16: 16x16 patch embedding + fixed projection."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.patch = nn.Conv2d(3, 64, 16, 16)        # (B, 64, 32, 32)
        self.proj = nn.Linear(64, 768)

    def forward(self, x):                            # -> (B, P, 768)
        h = self.patch(x).flatten(2).transpose(1, 2)
        return self.proj(h)


class _StubDeltaTok(nn.Module):
    """Deterministic stand-in for DeltaTok: gDelta compresses (f_u, f_v) to one token,
    hDelta reconstructs f_v from (f_u, token)."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(1)
        self.enc_pool, self.enc = nn.Linear(1536, 64), nn.Linear(64, 768)
        self.dec = nn.Linear(768 + 768, 768)
        self.q = nn.Parameter(torch.randn(768))      # the learned query qDelta

    def encode(self, f_u, f_v):                     # (B, P, 768) x 2 -> (B, 768)
        pooled = torch.cat([f_u.mean(1), f_v.mean(1)], -1)      # (B, 1536)
        z = self.enc(F.relu(self.enc_pool(pooled)))
        return z + self.q * 0.01

    def decode(self, f_u, z):                        # -> (B, P, 768)
        B, P, _ = f_u.shape
        return self.dec(torch.cat([f_u, z[:, None].expand(B, P, 768)], -1))


def _freeze(*modules):
    for m in modules:
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)


def load_stub(device):
    phi, tok = _StubBackbone(), _StubDeltaTok()
    _freeze(phi, tok)
    return phi, tok, "stub"


def load_real(args, device):
    """Load the released DINOv3 ViT-B/16 backbone and DeltaTok (encoder gDelta + decoder hDelta).

    Follows amazon-far/deltatok's configs/deltatok_vitb_dinov3_vitb_kinetics.yaml
    (backbone models.dinov3.DINOv3, frame_size 512). Written blind while the lab network was
    down: if the repo layout differs, adjust the two imports and the attribute names in the
    adapter below (todo 2.7) -- nothing else in this script changes.
    """
    import sys
    repo = Path(args.deltatok).resolve()
    weights = Path(args.weights).resolve()
    if not repo.is_dir():
        raise SystemExit(f"DeltaTok repo missing: {repo} (todo 2.7: git clone amazon-far/deltatok)")
    ckpt = weights / "deltatok-kinetics" / "pytorch_model.bin"
    if not ckpt.is_file():
        raise SystemExit(f"DeltaTok checkpoint missing: {ckpt} (todo 2.6: hf download "
                         "Amazon-FAR/deltatok-kinetics)")
    sys.path.insert(0, str(repo))
    try:
        from models import dinov3 as dinov3_mod          # noqa: F401 - names per the config
        from models.deltatok import DeltaTok
    except Exception as e:
        raise SystemExit(f"could not import DeltaTok from {repo}: {e!r}")

    phi = dinov3_mod.DINOv3()                            # gated HF weights; `hf auth login` first
    tok = DeltaTok(backbone=phi)                          # frozen-backbone wrapper, per the config
    missing = tok.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=False).missing_keys
    if missing:
        raise SystemExit(f"checkpoint does not match models.deltatok.DeltaTok: missing {missing}")
    _freeze(phi, tok)
    return phi, _RealAdapter(tok), "real"


class _RealAdapter:
    """Adapter to the released DeltaTok module: expose encode/decode like the stub."""

    def __init__(self, tok):
        self.tok = tok

    def encode(self, f_u, f_v):
        for name in ("encode", "encode_delta", "delta", "forward_encoder"):
            if hasattr(self.tok, name):
                return getattr(self.tok, name)(f_u, f_v)
        raise SystemExit("could not find the DeltaTok encoder method; adjust _RealAdapter "
                         "(todo 2.7) to match the repo")

    def decode(self, f_u, z):
        for name in ("decode", "reconstruct", "forward_decoder"):
            if hasattr(self.tok, name):
                return getattr(self.tok, name)(f_u, z)
        raise SystemExit("could not find the DeltaTok decoder method; adjust _RealAdapter "
                         "(todo 2.7) to match the repo")


# ------------------------------------------------------------------------------------------------
# Pipeline (todo 2.11-2.16)
# ------------------------------------------------------------------------------------------------

def logcosh(x):
    return (x + torch.expm1(-2 * x)).mean()          # numerically stable mean log-cosh


def run_pipeline(phi, tok, xu, xv, device):
    t0 = time.perf_counter()
    f_u, f_v = phi(xu), phi(xv)                       # (1, P, 768) each  (todo 2.11)
    z = tok.encode(f_u, f_v)                         # (1, 768)            (todo 2.12)
    f_v_hat = tok.decode(f_u, z)                     # (1, P, 768)         (todo 2.13)
    torch.cuda.synchronize() if device.startswith("cuda") else None
    ms = (time.perf_counter() - t0) * 1e3
    return f_u, f_v, z, f_v_hat, ms


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["synthetic", "png", "mujoco"], default="synthetic")
    ap.add_argument("--frame-u", help="first frame (png mode)")
    ap.add_argument("--frame-v", help="second frame (png mode)")
    ap.add_argument("--flip", action="store_true", help="vertical flip, collect.py:80 convention")
    ap.add_argument("--stub", action="store_true", help="frozen stub instead of DINOv3/DeltaTok")
    ap.add_argument("--weights", default="weights", help="downloaded weights directory")
    ap.add_argument("--deltatok", default="tools/deltatok", help="cloned amazon-far/deltatok")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="results/smoke_test.md", help="markdown summary to write")
    args = ap.parse_args(argv)
    report, fail = [], []

    def check(name, cond, detail=""):
        (report if cond else fail).append(f"- [{'PASS' if cond else 'FAIL'}] {name}"
                                          + (f" — {detail}" if detail else ""))

    # frames + preprocess (2.8, 2.9) ---------------------------------------------------------------
    Iu, Iv = load_frames(args)
    check("frames 512x512x3 uint8", Iu.shape == (*RES, 3) and Iu.dtype == np.uint8,
          f"{Iu.shape} {Iu.dtype}")
    xu, xv = preprocess(Iu, args.device), preprocess(Iv, args.device)
    check("preprocessed (1,3,512,512) normalized",
          tuple(xu.shape) == (1, 3, *RES) and float(xu.abs().mean()) < 5,
          f"{tuple(xu.shape)} |x|~{float(xu.abs().mean()):.3f}")

    # frozen models (2.10) ------------------------------------------------------------------------
    phi, tok, mode = load_stub(args.device) if args.stub else load_real(args, args.device)
    before = [p.detach().clone() for m in (phi, tok) for p in m.parameters()]
    check("models frozen (eval, requires_grad=False)",
          all(not p.requires_grad for m in (phi, tok) for p in m.parameters()) and
          not any(m.training for m in (phi, tok)))

    # features, delta, decode (2.11-2.13) --------------------------------------------------------
    f_u, f_v, z, f_v_hat, ms = run_pipeline(phi, tok, xu, xv, args.device)
    check("features (1, P, 768)", f_u.dim() == 3 and f_u.shape[:1] == (1,)
          and f_u.shape[-1] == 768, f"{tuple(f_u.shape)}")
    check("delta token 768-d finite", z.numel() == 768 and torch.isfinite(z).all().item(),
          f"{tuple(z.shape)} |z|~{float(z.abs().mean()):.4f}")
    recon_mse = float((f_v_hat - f_v).pow(2).mean())
    check("reconstruction finite", np.isfinite(recon_mse), f"mse={recon_mse:.5f}")
    report.append(f"- recon: mse(f_v_hat, f_v)={recon_mse:.5f} "
                  f"logcosh={float(logcosh(f_v_hat - f_v)):.5f}")

    # determinism (2.12) ---------------------------------------------------------------------------
    torch.manual_seed(12345)
    _, _, z2, f_v_hat2, _ = run_pipeline(phi, tok, xu, xv, args.device)
    det = torch.equal(z, z2) and torch.equal(f_v_hat, f_v_hat2)
    check("deterministic across runs", bool(det))

    # naive baseline (2.15) -------------------------------------------------------------------------
    z_naive = (f_v - f_u).mean(1)                     # pooled feature difference as the token
    f_naive = tok.decode(f_u, z_naive)
    mse_naive = float((f_naive - f_v).pow(2).mean())
    verdict = ("learned better" if recon_mse < mse_naive
               else "naive better (expected only for the stub)")
    report.append(f"- naive (pooled f_v - f_u) token: mse={mse_naive:.5f} ({verdict})")
    if mode == "real":                                # asserted only against the real tokenizer
        check("learned delta beats naive", recon_mse <= mse_naive,
              f"learned {recon_mse:.5f} vs naive {mse_naive:.5f}")

    # weights unchanged after the pass (2.10) ------------------------------------------------------
    after = [p.detach().clone() for m in (phi, tok) for p in m.parameters()]
    check("weights unchanged by the pass",
          all(torch.equal(a, b) for a, b in zip(before, after)))

    # timing + memory (2.16) -----------------------------------------------------------------------
    peak = (torch.cuda.max_memory_allocated() / 1e6 if args.device.startswith("cuda")
            else None)
    report.append(f"- timing: {ms:.1f} ms/frame-pair on {args.device}"
                  + (f", peak {peak:.0f} MB" if peak else ""))

    # visualization (2.14): patch cosine-similarity of the reconstruction --------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        sim = F.cosine_similarity(f_v_hat[0], f_v[0], dim=-1).detach().cpu().numpy()
        side = int(np.sqrt(len(sim)))
        Path("results").mkdir(exist_ok=True)
        plt.imsave("results/recon_similarity.png", sim.reshape(side, side), cmap="viridis",
                   vmin=0, vmax=1)
        report.append("- saved patch cosine-similarity map: results/recon_similarity.png "
                      "(1.0 = perfect reconstruction of frame v's features)")
    except Exception as e:                                   # noqa: BLE001 - viz is optional
        report.append(f"- [warn] similarity map not written: {e!r}")

    # summary (2.17) -------------------------------------------------------------------------------
    lines = ["# DINOv3 + DeltaTok smoke test", "",
             f"mode: {mode}, source: {args.source}, device: {args.device}", "", *report, ""]
    if fail:
        lines += ["## Failures", *fail, ""]
    text = "\n".join(lines)
    print(text)
    if args.out:
        Path(args.out).write_text(text)
        print(f"\nwrote {args.out}")
    return 1 if fail else 0


if __name__ == "__main__":
    raise SystemExit(main())