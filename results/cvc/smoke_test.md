# DINOv3 + DeltaTok smoke test

mode: real, source: synthetic, device: cuda

- [PASS] models frozen (eval, requires_grad=False)
- [PASS] frames 512x512x3 uint8 — (512, 512, 3) uint8
- [PASS] raw frames (1,3,512,512) in 0..255 — (1, 3, 512, 512) max=254
- [PASS] features (1, P, 768) — (1, 1024, 768)
- [PASS] delta token 768-d finite — (1, 1, 768) |z|~0.5735
- [PASS] reconstruction finite — mse=0.00202
- recon: mse(f_v_hat, f_v)=0.00202 logcosh=0.00429
- [PASS] deterministic across runs
- naive (pooled f_v - f_u) token: mse=0.21727 (learned better)
- [PASS] learned delta beats naive — learned 0.00202 vs naive 0.21727
- [PASS] weights unchanged by the passes
- timing: 472.3 ms/frame-pair on cuda, peak 3811 MB
- saved patch cosine-similarity map: results/recon_similarity.png (1.0 = perfect reconstruction of frame v's features)

Revisions in `results/versions.txt`. Frames: deterministic synthetic scene (todo 2.8 allows a toy
scene; a MuJoCo-sourced rerun is pending the datasets environment install). Produced by
`tools/smoke_test_deltatok.py` on robotics-server-1, 2026-11-20; stub-mode run (offline validation)
is in git history of this file.