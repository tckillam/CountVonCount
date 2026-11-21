# Todo List — CountVonCount (block stacking milestone)

Goal: CountVonCount completes block stacking with results directly comparable to baseline NTP, before moving on to counting tasks.

**Setup:** all GPU work is on **robotics-server-1 (RS1)**, inside `~/marcb/CountVonCount`. No Modal, Colab, or other provider. The venv, weights, caches, and temporary images stay inside that clone and are excluded from git via `.git/info/exclude` (local-only), so no model or data gets pushed.

**Dependencies (not my tasks):** baseline NTP implementation/training and its reported numbers; collection of the updated-format dataset. Do not modify the `ntp` branch.

- [x] **1. Finish research on the frozen vision stack**
  - [x] HF access to the gated DINOv3 weights obtained
  - [x] Confirm DINOv3 ViT-B/16 (`facebook/dinov3-vitb16-pretrain-lvd1689m`)
  - [x] Confirm DeltaTok checkpoint `Amazon-FAR/deltatok-kinetics` (Apache-2.0), encoder `gΔ` + decoder `hΔ`
  - [x] 512×512 input, both frozen; decoder only for validation, discarded in the final model
  - [x] Delta token is 768-d; frame pairs 15 steps apart; note the `[::-1]` flip in `collect.py:80`
  - [x] Keep `DatasetFormatSuggestion.md` as the interface with the dataset colleague

- [ ] **2. Set up RS1 and smoke-test the DINO/DeltaTok pipeline (end to end)**
  - [x] 2.1 Keep everything local and untracked: append `.venv/`, `weights/`, `hf_cache/`, `pip_cache/`, `tmp/`, `checkpoints/` to `~/marcb/CountVonCount/.git/info/exclude`; verify with `git status --ignored` that none of them would be committed.
  - [x] 2.2 Create the venv inside the clone: `cd ~/marcb/CountVonCount && python3 -m venv .venv && source .venv/bin/activate && pip install --upgrade pip`.
  - [x] 2.3 Install a CUDA PyTorch build for the A4000 (sm_86) plus the DeltaTok dependencies. Done: torch/torchvision/torchaudio 2.10.0/0.25.0/2.10.0 from the cu128 index, with the pinned DeltaTok versions (lightning 2.6.1, transformers 5.0.0, etc.). `decord` was skipped — not needed for still-frame smoke tests.
  - [x] 2.4 Verify the install: `python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"` and run a small matmul on GPU.
  - [ ] 2.5 HF auth: set `HF_HOME=$PWD/hf_cache`, log in with the HF token, and confirm access to the gated DINOv3 repo. Token expires in 30 days — refresh when it does.
  - [ ] 2.6 Download weights into `weights/` inside the clone: DINOv3 ViT-B/16, DeltaTok `pytorch_model.bin`, and the optional `rgb-head-imagenet` for visualisation. Record exact model revisions in `results/versions.txt`.
  - [ ] 2.7 Get DeltaTok code (clone `amazon-far/deltatok` into `tools/` or install it); use config `configs/deltatok_vitb_dinov3_vitb_kinetics.yaml` (`models.dinov3.DINOv3` backbone, `frame_size: 512`).
  - [ ] 2.8 Get two frames: use the colleague's `datasets/env.py` (agentview) or a small toy MuJoCo scene. Step the sim so something visibly changes, capture two frames ~15 steps apart, save as `tmp/frame_u.png`, `tmp/frame_v.png`. Apply the same vertical flip convention as `collect.py:80`.
  - [ ] 2.9 Preprocess to 512×512: resize, ImageNet normalise (mean 0.485/0.456/0.406, std 0.229/0.224/0.225), add batch dimension. Log the tensor shape.
  - [ ] 2.10 Load frozen models: DINOv3 backbone and DeltaTok encoder/decoder in `eval()` with `requires_grad_(False)`; assert no parameter requires grad and that weights are unchanged after a forward pass.
  - [ ] 2.11 Extract features: `f_u = φ(I_u)`, `f_v = φ(I_v)` from the frozen DINOv3 backbone; log shapes and verify against the DeltaTok config.
  - [ ] 2.12 Encode the delta: `z = gΔ(f_u, f_v; qΔ)` → one 768-d token; assert shape, finite values, and identical output across two runs (determinism).
  - [ ] 2.13 Decode: `f_v_hat = hΔ(f_u, z)`; compute reconstruction log-cosh / MSE against `f_v` and log the scalar.
  - [ ] 2.14 Visualise the reconstructed second frame: map `f_v_hat` back to RGB with the released `rgb-head-imagenet`, save `tmp/reconstructed_v.png` next to `tmp/frame_v.png`; if the head is unavailable, produce a patch cosine-similarity map. Confirm the visible change between the two frames is present in the reconstruction.
  - [ ] 2.15 Sanity baseline: repeat reconstruction with a naive feature difference (`f_v − f_u`) instead of the learned `z`; the learned delta should reconstruct better.
  - [ ] 2.16 Time the encode/decode pass and record ms per frame pair and peak memory; use it to estimate full-demo preprocessing time.
  - [ ] 2.17 Smoke test complete when: shapes match config, reconstruction loss is finite and sensible, the reconstructed frame visibly matches the second frame, models remained frozen, output is deterministic, and timing is logged. Write a short summary to `results/smoke_test.md` (text only — safe to commit; no weights or images).
  - [ ] 2.18 Final hygiene check: `git status --ignored` shows venv/weights/caches/tmp ignored, and no model or image file is staged.

  **Smoke-test script:** `tools/smoke_test_deltatok.py` (committed) implements 2.8–2.17 end to end.
  Its `--stub` mode (validated offline, all checks PASS) exercises the full pipeline with a deterministic
  frozen stand-in for DINOv3+DeltaTok, so only the *real-weight* run remains: download the weights
  (2.6), clone the DeltaTok repo (2.7), then `uv run python tools/smoke_test_deltatok.py` on RS1.
  The `load_real` loader and `_RealAdapter` were written blind (network down) and may need their
  imports/method names adjusted to match the fetched repo.

- [ ] **3. Create the CountVonCount branch from the NTP baseline on RS1**
  - [x] Branch off `origin/ntp`; leave that branch otherwise untouched. (branch `countvoncount` exists; the RS1 clone still needs a `git fetch` + checkout once its network is back)
  - [ ] Wait for the updated stack trace/sample files in the agreed format (images, `obj_valid`, per-call `ok`, reference-style samples).
  - [x] Extend the branch's data loader: read images into `Episode.memory_frames`, keep program names/IDs, build memory context on the fly. (per-call `ok` read from `events/ok` when present; raw `obj_pos` kept as `Episode.states` for the memory)

- [x] **4. Implement the state-based memory (33 slots × 33 = 1,089 values)** — done in `ntp/evomem.py`, wired into `data.py` / `executor.py` / `train.py`; tests in `tests/test_evomem.py`
  - [x] 17 rolling state/Δ slots: `s(0)`, Δ, `s(t−30)`, Δ, `s(t−15)`, Δ, `s(t)`, with valid bits; keyframe album, oldest dropped when full.
  - [x] 16-entry program history (`prog`, `arg`, `ok` → 32 + valid); revise the `Memory` protocol, training replay, and executor to see non-primitive calls and a success flag.
  - [x] `SlotProjection`: state `N×3 → 32+valid`, Δ `768 → 32+valid`, history `→ 32+valid`; flatten to 1,089 and pass through the existing optional `context_encoder` into the core.
  - [x] Keep per-step refresh and per-call updates identical in training and inference; extend checkpoint save/load to reconstruct the context encoder.

- [ ] **5. Generate Δ tokens for the stacking demos on RS1**
  - [ ] Run DINOv3 + DeltaTok over the collected images on RS1; cache deltas to H5 (rolling pairs and keyframe-local pairs), with weights and caches outside git.
  - [ ] Decide and enforce whether memory reads cached deltas or recomputes them online; training and rollouts must use the same path.
  - [ ] Validate shapes and a few example episodes before training.

- [ ] **6. Train CountVonCount on block stacking**
  - [ ] Use the updated stack samples; reuse the baseline losses (program CE, EOP BCE, scope CE, arg CE/MSE) plus the memory input; tune spec stride for stack episodes.
  - [ ] Only the 7 stacking programs and 4 modes are needed at this stage — no counting vocabulary yet.
  - [ ] Track teacher-forced metrics and save checkpoints including the context encoder.

- [ ] **7. Run closed-loop evaluation on held-out stacking tasks**
  - [ ] Implement the `RobotAPI` adapter for `NTPStackEnv`: `observe()` → object positions, `call()` → frames, `memory_frame()` → images.
  - [ ] Evaluate success with the same criterion as baseline (all `end_constraint` relations hold) on the same held-out task set.
  - [ ] Run all sweeps on RS1 (watch GPU contention if the desktop session is active).
  - [ ] Optionally ablate: no memory, no Δ, no program history.

- [ ] **8. Compare against baseline NTP and freeze the milestone**
  - [ ] Obtain baseline numbers from the colleague; match data split, metrics, and seeds.
  - [ ] Report side-by-side success rates and failure modes; document exact versions/config.
  - [ ] Only after this is complete, start the counting tasks (button/bowl/pepper).
