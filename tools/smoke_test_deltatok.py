#!/usr/bin/env python3
"""Smoke test for the frozen DINOv3 + DeltaTok delta-token pipeline (todo items 2.8-2.17).

Two frames -> DINOv3 features -> one 768-d delta token -> decode -> reconstructed second frame.

    python tools/smoke_test_deltatok.py --stub            # offline: pipeline logic with a stub
    python tools/smoke_test_deltatok.py                  # real weights (paths below)

`--stub` (validated offline, all checks PASS) exercises every pipeline step with a deterministic
frozen stand-in for DINOv3/DeltaTok. Real mode follows amazon-far/deltatok's
configs/deltatok_vitb_dinov3_vitb_kinetics.yaml (backbone models.dinov3.DINOv3, frame_size 512):
the backbone auto-loads the gated HF weights (set HF_HOME inside the repo before running), and
DeltaTok freezes it and loads the released pytorch_model.bin.

    weights/deltatok-kinetics/pytorch_model.bin      (hf download Amazon-FAR/deltatok-kinetics)
    tools/deltatok/                                  (git clone https://github.com/amazon-far/deltatok)

Frames come from a deterministic synthetic scene by default; `--source png --frame-u/--frame-v`
uses real images, `--source mujoco` once MuJoCo is installed. `--flip` applies the vertical flip
of datasets/collect.py:80. Real mode feeds *raw* (resized) frames: the DINOv3 image processor
does its own rescale/normalize, so pre-normalizing would double it.
"""
from __future__ import annotations

import argparse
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
        raise SystemExit("--source mujoco needs the datasets env; run it inside that environment.")
    if args.flip:                                   # collect.py:80 stores frames upside down
        u, v = u[::-1].copy(), v[::-1].copy()
    return u, v


# ------------------------------------------------------------------------------------------------
# Preprocess (todo 2.9)
# ------------------------------------------------------------------------------------------------

def _to_tensor(img: np.ndarray, device: str) -> torch.Tensor:
    """uint8 (H, W, 3) -> float (1, C, H, W) in 0..255, resized to RES."""
    x = torch.from_numpy(np.ascontiguousarray(img)).to(device).permute(2, 0, 1)[None].float()
    if x.shape[-2:] != RES:
        x = F.interpolate(x, size=RES, antialias=True)
    return x


def preprocess(img: np.ndarray, device: str) -> torch.Tensor:
    """Stub-mode input: 0..255 -> 0..1, ImageNet-normalized (1, 3, 512, 512) (todo 2.9)."""
    x = _to_tensor(img, device) / 255.0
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
        return self.enc(F.relu(self.enc_pool(pooled))) + self.q * 0.01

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
    """Released DINOv3 ViT-B/16 + DeltaTok (encoder gDelta + decoder hDelta), both frozen.

    Follows amazon-far/deltatok's configs/deltatok_vitb_dinov3_vitb_kinetics.yaml: the backbone
    auto-loads the gated HF weights (HF_HOME cache; `hf auth login` first), DeltaTok freezes it
    and loads pytorch_model.bin. See `_RealAdapter.pair` for the per-call flow.
    """
    import sys
    repo, weights = Path(args.deltatok).resolve(), Path(args.weights).resolve()
    if not repo.is_dir():
        raise SystemExit(f"DeltaTok repo missing: {repo} (todo 2.7: git clone amazon-far/deltatok)")
    ckpt = weights / "deltatok-kinetics" / "pytorch_model.bin"
    if not ckpt.is_file():
        raise SystemExit(f"DeltaTok checkpoint missing: {ckpt} (todo 2.6: hf download "
                         "Amazon-FAR/deltatok-kinetics)")
    sys.path.insert(0, str(repo))
    import torch.nn.modules.module as _tmm          # deltatok's training/base.py annotates
    if not hasattr(torch._C, "_IncompatibleKeys"):  # load_sd with torch._C._IncompatibleKeys,
        torch._C._IncompatibleKeys = _tmm._IncompatibleKeys   # removed in torch >= 2.6
    from models.deltatok import DeltaTok
    from models.dinov3 import DINOv3
    phi = DINOv3().to(device)                        # gated backbone, HF image processor inside
    tok = DeltaTok(backbone=phi, ckpt_path=str(ckpt)).to(device)
    _freeze(phi, tok)
    return phi, _RealAdapter(tok), "real"


class _RealAdapter:
    """Bridge to models.deltatok.DeltaTok: pair(raw_u, raw_v) -> (z, f_u, f_v, f_v_hat)."""

    def __init__(self, tok):
        self.tok = tok

    @property
    def training(self):
        return self.tok.training

    def parameters(self, recurse=True):
        return self.tok.parameters(recurse)

    def pair(self, xu: torch.Tensor, xv: torch.Tensor):
        frames = torch.stack([xu, xv], 1)             # (1, 2, C, H, W) raw frames
        rope = self.tok._rope(frames)
        y = self.tok.backbone(frames)                  # (1, 2, P, 768); processor normalizes
        f_u, f_v = y[:, 0], y[:, 1]
        z = self.tok.encode(f_u, f_v, rope)            # (1, 1, 768)
        f_v_hat = self.tok.decode(z, f_u, rope)        # (1, P, 768)
        self._rope, self._f_u = rope, f_u              # for the naive-baseline decode
        return z, f_u, f_v, f_v_hat

    def decode(self, f_u, z):                          # (f_u, z) like the stub
        return self.tok.decode(z, f_u, self._rope)


# ------------------------------------------------------------------------------------------------
# Pipeline (todo 2.11-2.16)
# ------------------------------------------------------------------------------------------------

def logcosh(x):
    return (x + torch.expm1(-2 * x)).mean()          # numerically stable mean log-cosh


def run_pipeline(phi, tok, xu, xv, device, mode):
    """One encode+decode pass. Returns (f_u, f_v, z, f_v_hat, ms)."""
    t0 = time.perf_counter()
    if mode == "stub":
        f_u, f_v = phi(xu), phi(xv)                   # (1, P, 768) each        (todo 2.11)
        z = tok.encode(f_u, f_v)                      # (1, 768)                (todo 2.12)
        f_v_hat = tok.decode(f_u, z)                  # (1, P, 768)             (todo 2.13)
    else:                                             # raw frames through the HF processor
        z, f_u, f_v, f_v_hat = tok.pair(xu, xv)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return f_u, f_v, z, f_v_hat, (time.perf_counter() - t0) * 1e3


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

    # frozen models (2.10) ------------------------------------------------------------------------
    phi, tok, mode = load_stub(args.device) if args.stub else load_real(args, args.device)
    before = [p.detach().clone() for m in (phi, tok) for p in m.parameters()]
    check("models frozen (eval, requires_grad=False)",
          all(not p.requires_grad for m in (phi, tok) for p in m.parameters()) and
          not any(m.training for m in (phi, tok)))

    # frames + preprocess (2.8, 2.9) ---------------------------------------------------------------
    Iu, Iv = load_frames(args)
    check("frames 512x512x3 uint8", Iu.shape == (*RES, 3) and Iu.dtype == np.uint8,
          f"{Iu.shape} {Iu.dtype}")
    if mode == "stub":
        xu, xv = preprocess(Iu, args.device), preprocess(Iv, args.device)
        check("preprocessed (1,3,512,512) normalized",
              tuple(xu.shape) == (1, 3, *RES) and float(xu.abs().mean()) < 5,
              f"{tuple(xu.shape)} |x|~{float(xu.abs().mean()):.3f}")
    else:                                             # real mode: raw frames, processor normalizes
        xu, xv = _to_tensor(Iu, args.device), _to_tensor(Iv, args.device)
        check("raw frames (1,3,512,512) in 0..255",
              tuple(xu.shape) == (1, 3, *RES) and float(xu.max()) <= 255.0,
              f"{tuple(xu.shape)} max={float(xu.max()):.0f}")

    # features, delta, decode (2.11-2.13) --------------------------------------------------------
    f_u, f_v, z, f_v_hat, ms = run_pipeline(phi, tok, xu, xv, args.device, mode)
    check("features (1, P, 768)", f_u.dim() == 3 and f_u.shape[0] == 1 and f_u.shape[-1] == 768,
          f"{tuple(f_u.shape)}")
    check("delta token 768-d finite", z.numel() == 768 and torch.isfinite(z).all().item(),
          f"{tuple(z.shape)} |z|~{float(z.abs().mean()):.4f}")
    recon_mse = float((f_v_hat - f_v).pow(2).mean())
    check("reconstruction finite", np.isfinite(recon_mse), f"mse={recon_mse:.5f}")
    report.append(f"- recon: mse(f_v_hat, f_v)={recon_mse:.5f} "
                  f"logcosh={float(logcosh(f_v_hat - f_v)):.5f}")

    # determinism (2.12) ---------------------------------------------------------------------------
    torch.manual_seed(12345)
    _, _, z2, f_v_hat2, _ = run_pipeline(phi, tok, xu, xv, args.device, mode)
    check("deterministic across runs", torch.equal(z, z2) and torch.equal(f_v_hat, f_v_hat2))

    # naive baseline (2.15) -------------------------------------------------------------------------
    if mode == "stub":
        z_naive = (f_v - f_u).mean(1)                 # pooled feature difference as the token
    else:
        z_naive = (f_v - f_u).mean(1, keepdim=True)   # (1, 1, 768)
    f_naive = tok.decode(f_u, z_naive)
    mse_naive = float((f_naive - f_v).pow(2).mean())
    verdict = ("learned better" if recon_mse < mse_naive
               else "naive better (expected only for the stub)")
    report.append(f"- naive (pooled f_v - f_u) token: mse={mse_naive:.5f} ({verdict})")
    if mode == "real":                                # asserted only against the real tokenizer
        check("learned delta beats naive", recon_mse <= mse_naive,
              f"learned {recon_mse:.5f} vs naive {mse_naive:.5f}")

    # weights unchanged after the passes (2.10) --------------------------------------------------
    after = [p.detach().clone() for m in (phi, tok) for p in m.parameters()]
    check("weights unchanged by the passes",
          all(torch.equal(a, b) for a, b in zip(before, after)))

    # timing + memory (2.16) -----------------------------------------------------------------------
    peak = (torch.cuda.max_memory_allocated() / 1e6 if args.device.startswith("cuda") else None)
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