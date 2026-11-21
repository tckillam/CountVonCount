#!/usr/bin/env python3
"""Visual test: recorded MuJoCo frames -> delta token -> decoded features -> pixels.

Uses the *released* frozen stack to reconstruct the second frame of a recorded pair
in pixel space, next to its ground truth, so the reconstruction can be judged by eye:

    raw frame_u | raw frame_v | oracle head(f_u) | oracle head(f_v) | head(f_v_hat)

`f_v_hat = hDelta(f_u, gDelta(f_u, f_v))` is the decoded second-frame feature map;
`head` is the released `Amazon-FAR/rgb-head-imagenet` (RGBHead), fed exactly like
`training/base.py:_apply_head` does. Also writes an MP4 of the episode and prints
patch/pixel metrics.

    python tools/visual_recon_test.py --trace tmp/visual_stack.h5            # auto pair
    python tools/visual_recon_test.py --trace tmp/visual_stack.h5 --t 300   # explicit v-step
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

RES = 512


def load_stack(args, device):
    import sys
    repo, weights = Path(args.deltatok).resolve(), Path(args.weights).resolve()
    if not repo.is_dir():
        raise SystemExit(f"DeltaTok repo missing: {repo}")
    sys.path.insert(0, str(repo))
    import torch.nn.modules.module as _tmm                    # deltatok's training/base.py
    if not hasattr(torch._C, "_IncompatibleKeys"):          # annotates load_sd with it;
        torch._C._IncompatibleKeys = _tmm._IncompatibleKeys  # removed in torch >= 2.6
    from models.deltatok import DeltaTok
    from models.dinov3 import DINOv3
    from models.task_heads import RGBHead
    from training.base import load_sd

    phi = DINOv3().to(device)                                # gated HF backbone + processor
    tok = DeltaTok(backbone=phi,
                   ckpt_path=str(weights / "deltatok-kinetics" / "pytorch_model.bin")).to(device)
    ckpt = weights / "rgb-head-imagenet" / "pytorch_model.bin"
    head = RGBHead(
        in_size=phi.hidden_size,
        norm_weight=phi.backbone.norm.weight, norm_bias=phi.backbone.norm.bias,
        img_mean=phi.processor.image_mean, img_std=phi.processor.image_std,
    ).to(device)
    if not ckpt.is_file():
        raise SystemExit(f"RGB head missing: {ckpt} (hf download Amazon-FAR/rgb-head-imagenet)")
    load_sd(head, torch.load(str(ckpt), map_location="cpu"))
    for m in (phi, tok, head):
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
    return phi, tok, head


def pick_pair(images: np.ndarray, lag: int) -> int:
    """Step v whose 15-step window shows the largest visible change."""
    d = np.abs(images[lag:].astype(np.float32) - images[:-lag].astype(np.float32)).sum((1, 2, 3))
    return int(np.argmax(d)) + lag


def recon_pixels(phi, tok, head, u: np.ndarray, v: np.ndarray, device):
    """(f_u, f_v, z, f_v_hat) -> oracle/reconstructed RGB images + patch-space tensors."""
    frames = torch.from_numpy(np.stack([u, v])).to(device).permute(0, 3, 1, 2)[None].float()
    rope = tok._rope(frames)
    y = tok.backbone(frames)                                  # (1, 2, P, 768)
    f_u, f_v = y[:, 0], y[:, 1]
    z = tok.encode(f_u, f_v, rope)                             # (1, 1, 768)
    f_v_hat = tok.decode(z, f_u, rope)                        # (1, P, 768)

    def to_rgb(f):                                            # like training/base.py:_apply_head
        grid = f[0].transpose(0, 1).reshape(768, RES // phi.patch_size, RES // phi.patch_size)
        return head(grid[None])[0]

    return f_u, f_v, z, f_v_hat, to_rgb(f_u), to_rgb(f_v), to_rgb(f_v_hat)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace", required=True, help="episode HDF5 with `image` (collect_ntp.py)")
    ap.add_argument("--ep", default=None, help="episode key (default: first)")
    ap.add_argument("--t", type=int, default=None, help="v-step of the pair (default: auto)")
    ap.add_argument("--lag", type=int, default=15)
    ap.add_argument("--weights", default="weights")
    ap.add_argument("--deltatok", default="tools/deltatok")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="results")
    ap.add_argument("--no-video", action="store_true", help="skip the episode MP4")
    args = ap.parse_args(argv)

    import h5py
    with h5py.File(args.trace, "r") as f:
        keys = sorted(f.keys())
        key = args.ep or keys[0]
        g = f[key]
        images = g["image"][()]                              # (T+1, 512, 512, 3) uint8
        attrs = dict(g.attrs)
    print(f"episode {key}: {images.shape[0]} frames, attrs={ {k: v for k, v in attrs.items() if isinstance(v, (int, float, str, bool))} }")

    t = args.t if args.t is not None else pick_pair(images, args.lag)
    u, v = images[t - args.lag], images[t]                   # stored already flipped (collect.py:83)
    print(f"pair: u=t-{args.lag}={t - args.lag}, v=t={t} "
          f"(auto-picked = largest {args.lag}-step change)" if args.t is None else f"pair: {t - args.lag}, {t}")

    phi, tok, head = load_stack(args, args.device)
    f_u, f_v, z, f_v_hat, rgb_u, rgb_v, rgb_v_hat = recon_pixels(phi, tok, head, u, v, args.device)

    mse = lambda a, b: float((a - b).pow(2).mean())          # noqa: E731
    raw_u = torch.from_numpy(u).to(args.device).permute(2, 0, 1).float() / 255.0
    raw_v = torch.from_numpy(v).to(args.device).permute(2, 0, 1).float() / 255.0
    print(f"patch mse(f_v_hat, f_v)      = {mse(f_v_hat[0], f_v[0]):.5f}")
    print(f"pixel mse(head(f_v), f_v)     = {mse(rgb_v, raw_v):.5f}   (head fidelity)")
    print(f"pixel mse(head(f_v_hat), f_v) = {mse(rgb_v_hat, raw_v):.5f}   (full reconstruction)")
    print(f"pixel mse(head(f_v_hat), head(f_v)) = {mse(rgb_v_hat, rgb_v):.5f}")

    Path(args.out).mkdir(exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def show(x):                                              # (3,H,W) float or (H,W,3) uint8 -> plt-ready
        return np.clip(x.detach().cpu().numpy().transpose(1, 2, 0) if torch.is_tensor(x)
                       else x, 0, 1) if torch.is_tensor(x) else x

    fig, ax = plt.subplots(2, 3, figsize=(15, 10))
    panels = [(show(u), f"raw frame_u (t-{args.lag}={t - args.lag})"),
              (show(v), f"raw frame_v (t={t})"),
              (show((rgb_v - rgb_v_hat).abs() / 2 + 0.5), "|head(f_v) - head(f_v_hat)| (x2)"),
              (show(rgb_u), "head(f_u)  [oracle]"),
              (show(rgb_v), "head(f_v)  [oracle]"),
              (show(rgb_v_hat), "head(f_v_hat)  [delta reconstruction]")]
    for a, (img, title) in zip(ax.flat, panels):
        a.imshow(np.clip(np.asarray(img, np.float64), 0, 1))
        a.set_title(title, fontsize=10)
        a.axis("off")
    fig.suptitle(f"DeltaTok pixel reconstruction — {Path(args.trace).name} {key}, pair ({t - args.lag}, {t})")
    fig.tight_layout()
    fig.savefig(f"{args.out}/visual_recon.png", dpi=110)
    print(f"wrote {args.out}/visual_recon.png")

    if not args.no_video and images.shape[0] > 1:
        import cv2
        vid = f"{args.out}/episode.mp4"
        wr = cv2.VideoWriter(vid, cv2.VideoWriter_fourcc(*"mp4v"), 20, (RES, RES))
        for fr in images:                                    # un-flip: collector stores [::-1]
            wr.write(cv2.cvtColor(fr[::-1], cv2.COLOR_RGB2BGR))
        wr.release()
        print(f"wrote {vid} ({images.shape[0]} frames @ 20 Hz)")


if __name__ == "__main__":
    raise SystemExit(main())