# Todo List — CountVonCount (block stacking milestone)

Goal: CountVonCount completes block stacking with results directly comparable to baseline NTP, before moving on to counting tasks.

**Setup:** all GPU work is on **robotics-server-1 (RS1)**, inside `~/marcb/CountVonCount`. No Modal, Colab, or other provider. The venv, weights, caches, and temporary images stay inside that clone and are excluded from git via `.git/info/exclude` (local-only), so no model or data gets pushed.

**Dependencies (not my tasks):** baseline NTP implementation/training and its reported numbers. Do not modify the `ntp` branch.

**Data plan (agreed 2026-11-21):** raw dataset H5 files are **not shared** — each of us regenerates
them locally from the stored `seed` + `task_id` (generation is deterministic; verified by the
team in `docs/dataset_generation.md`). My frames: the memory only needs Δ tokens for
*specific frame pairs* (15-step rolling pairs + one pair per API call), so my generator replays
each episode and captures **only those frames**, never one image per timestep. The colleagues'
collectors still record full image streams when run with images on; that's their choice for their
own data — mine stays selective.

- [x] **1. Finish research on the frozen vision stack**
  - [x] HF access to the gated DINOv3 weights obtained
  - [x] Confirm DINOv3 ViT-B/16 (`facebook/dinov3-vitb16-pretrain-lvd1689m`)
  - [x] Confirm DeltaTok checkpoint `Amazon-FAR/deltatok-kinetics` (Apache-2.0), encoder `gΔ` + decoder `hΔ`
  - [x] 512×512 input, both frozen; decoder only for validation, discarded in the final model
  - [x] Delta token is 768-d; frame pairs 15 steps apart; note the `[::-1]` flip in `collect.py:80`
  - [x] Keep `DatasetFormatSuggestion.md` as the interface with the dataset colleague

- [x] **2. Set up RS1 and smoke-test the DINO/DeltaTok pipeline (end to end)** — complete 2026-11-20, all 9 real-weight checks PASS (re-verified on the rebased branch)
  - [x] 2.1 Keep everything local and untracked: append `.venv/`, `weights/`, `hf_cache/`, `pip_cache/`, `tmp/`, `checkpoints/` to `~/marcb/CountVonCount/.git/info/exclude`; verify with `git status --ignored` that none of them would be committed.
  - [x] 2.2 Create the venv inside the clone: `cd ~/marcb/CountVonCount && python3 -m venv .venv && source .venv/bin/activate && pip install --upgrade pip`.
  - [x] 2.3 Install a CUDA PyTorch build for the A4000 (sm_86) plus the DeltaTok dependencies. Done: torch/torchvision/torchaudio 2.10.0/0.25.0/2.10.0 from the cu128 index, with the pinned DeltaTok versions (lightning 2.6.1, transformers 5.0.0, etc.). `decord` was skipped — not needed for still-frame smoke tests.
  - [x] 2.4 Verify the install: `python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"` and run a small matmul on GPU.
  - [x] 2.5 HF auth: token saved to `hf_cache/token` (`HF_HOME` inside the clone); gated DINOv3 access confirmed (account `marcbishara`, org `uoft`). Note: the machine exports a stray `HF_TOKEN` in interactive shells — `unset HF_TOKEN` before runs so the saved token is used. Token expires in 30 days — refresh when it does.
  - [x] 2.6 Download weights: `weights/deltatok-kinetics/pytorch_model.bin` (sha `bd33ddf`, 682 MB); DINOv3 backbone primed into `hf_cache` (sha `5931719e`). `rgb-head-imagenet` skipped — the cosine-similarity map covers 2.14. Revisions in `results/versions.txt`.
  - [x] 2.7 DeltaTok code cloned to `tools/deltatok` (sha `8cfafc97`). Two local fixes needed: `decord` installed after all (hard import in `datasets/base.py`), and a `torch._C._IncompatibleKeys` shim (removed in torch >= 2.6) in `load_real`.
  - [x] 2.8 Get two frames: deterministic synthetic scene (512², a block visibly moves); MuJoCo-sourced rerun pending the datasets env install. Vertical flip via `--flip` supported.
  - [x] 2.9 Preprocess: real mode feeds *raw* 0..255 frames — the DINOv3 HF processor normalizes itself (stub mode keeps the ImageNet preprocess).
  - [x] 2.10 Load frozen models: DINOv3() + `DeltaTok(backbone=phi, ckpt_path=...)`, eval + no-grad, weights byte-identical after the passes.
  - [x] 2.11 Extract features: (1, 1024, 768) patch features per frame from the frozen backbone.
  - [x] 2.12 Encode the delta: `tok.encode(f_u, f_v, rope)` → (1, 1, 768), finite, deterministic across runs.
  - [x] 2.13 Decode: `tok.decode(z, f_u, rope)` → mse(f_v_hat, f_v) = 0.00202.
  - [x] 2.14 Visualise: patch cosine-similarity map saved to `results/recon_similarity.png`; pixel-space check with the released `rgb-head-imagenet` head done separately (`tools/visual_recon_test.py`, 2026-11-20: full-pipeline pixel mse 0.0095 vs head floor 0.0040 on a real MuJoCo stacking episode — `tmp/visual_recon.png` + `tmp/episode.mp4`).
  - [x] 2.15 Sanity baseline: naive pooled-difference token mse 0.21727 — learned delta ~100× better.
  - [x] 2.16 Timing: 472 ms/frame-pair on the A4000, peak 3.8 GB VRAM. With selective capture (3b) the stacking milestone is trivial compute; a full per-step sweep (615k frames ≈ 4 GPU-hours) is unnecessary and not planned.
  - [x] 2.17 Smoke test complete: all 9 real-weight checks PASS; summary in `results/smoke_test.md`.
  - [ ] 2.18 Final hygiene check: `git status --ignored` shows venv/weights/caches/tmp ignored, and no model or image file is staged. (verify before each push)

  **Smoke-test script:** `tools/smoke_test_deltatok.py` — `--stub` mode validates the pipeline
  offline; the real-weight run on RS1 (2026-11-20) is recorded in `results/smoke_test.md` +
  `results/versions.txt`. Rerun with `--source mujoco` once the datasets env is installed on RS1.

- [ ] **3. Branch state: rebased, now adapt to the colleagues' raw_trace_v1 (2026-11-21 update)**
  - [x] Branch off `origin/ntp`; leave that branch otherwise untouched.
  - [x] Rebase `countvoncount` onto the colleagues' updated `ntp` (done 2026-11-20; conflicts resolved, 56 tests pass).
  - [ ] Flag to the team: `datasets` tip `1c22f4c` is **not merged into `ntp`** (ntp is 9 ahead, datasets has 1 unique commit); merging will hit small conflicts in `collect_memory.py` / `ntp_samples.py`. Whoever merges should resolve.
  - [ ] Adapt my memory to `raw_trace_v1` + their `CountVonCountSamples` view: `obj_valid` (no more all-zero pseudo-objects), per-call `events/ok` with real success rules, the per-step `count` stream (ground-truth counter — use it to *validate* that the memory tracks counts), `prog_id` as vocabulary id, and the `memory_factory` contract their sample view calls (`reset`/`update`/`read`).
  - [x] Extend the branch's data loader: read images into `Episode.memory_frames`, keep program names/IDs, build memory context on the fly. (per-call `ok` read from `events/ok` when present; raw `obj_pos` kept as `Episode.states` for the memory)

- [ ] **3b. Generate the block-stacking dataset on RS1 (deterministic, from seeds — no file sharing)**
  - [ ] State-only traces for the baseline/spec side: `stack_train.h5` (1000 tasks, the 12-piece parallel recipe in `docs/dataset_generation.md`) and `stack_test.h5` (50 held-out tasks, seed 0) with `--no-images`; store under `datasets/data/` (git-ignored), record seed0/split provenance in `results/versions.txt`.
  - [ ] Image frames for the memory: replay selected episodes from the recorded `seed`/`task_id` and capture **only the needed frames** — the 15-step rolling pairs and one pair per API call at 512² — never a full per-step stream (Option 2 of `DatasetFormatSuggestion.md`; team-verified deterministic).
  - [ ] Validate each replay: per-step `obj_pos`/`eef_pos` max error vs the stored state-only trace ≈ 0 before trusting its frames; log the check in `results/`.
  - [ ] Compute Δ tokens from those frames on the A4000 and cache to H5 (`delta` + pair indices + keyframe states), with weights/caches outside git.

- [x] **4. Implement the state-based memory (33 slots × 33 = 1,089 values)** — done in `ntp/evomem.py`, wired into `data.py` / `executor.py` / `train.py`; tests in `tests/test_evomem.py`
  - [x] 17 rolling state/Δ slots: `s(0)`, Δ, `s(t−30)`, Δ, `s(t−15)`, Δ, `s(t)`, with valid bits; keyframe album, oldest dropped when full.
  - [x] 16-entry program history (`prog`, `arg`, `ok` → 32 + valid); revise the `Memory` protocol, training replay, and executor to see non-primitive calls and a success flag.
  - [x] `SlotProjection`: state `N×3 → 32+valid`, Δ `768 → 32+valid`, history `→ 32+valid`; flatten to 1,089 and pass through the existing optional `context_encoder` into the core.
  - [x] Keep per-step refresh and per-call updates identical in training and inference; extend checkpoint save/load to reconstruct the context encoder.

- [ ] **5. Generate Δ tokens for the stacking demos on RS1**
  - [ ] Run DINOv3 + DeltaTok over the *selectively captured frames* from 3b on the A4000; cache Δ tokens to H5 keyed by `(ep_id, t)` — rolling pairs and keyframe-local pairs — with weights/caches outside git. No full image streams exist, by design.
  - [ ] Decide and enforce whether the memory reads cached deltas (`delta_fn` = cache lookup) or recomputes them online; training and rollouts must use the same path.
  - [ ] Validate shapes and a few example episodes before training; spot-check one pair's token against a fresh single-pair run (determinism already proven in 2.12).

- [ ] **6. Train CountVonCount on block stacking**
  - [ ] Feed training from the colleagues' index cards (`stack_train_samples.h5` + their `CountVonCountSamples` view with `memory_factory`) or my own loader with `memory_factory`; the program vocabulary now comes from the trace attrs via their `programs_from_episodes` — no hand-rolled vocabulary needed anymore.
  - [ ] Reuse the baseline losses (program CE, EOP BCE, scope CE, arg CE/MSE) plus the memory input; tune spec stride for stack episodes.
  - [ ] Track teacher-forced metrics and save checkpoints including the context encoder.

- [ ] **7. Run closed-loop evaluation on held-out stacking tasks**
  - [ ] Implement the `RobotAPI` adapter for `datasets/ntp_env.py` (`NTPEnv`, renamed from `NTPStackEnv`): `observe()` → observation frame, `state()` → object positions, `call()` → `CallResult(frames, states, ok)`.
  - [ ] Evaluate success with the same criterion as baseline (all `end_constraint` relations hold) on the same held-out task set.
  - [ ] Run all sweeps on RS1 (watch GPU contention if the desktop session is active).
  - [ ] Optionally ablate: no memory, no Δ, no program history.

- [ ] **8. Compare against baseline NTP and freeze the milestone**
  - [ ] Obtain baseline numbers from the colleague; match data split, metrics, and seeds (they now document the exact seed recipe — same splits are reproducible on each side).
  - [ ] Report side-by-side success rates and failure modes; document exact versions/config.
  - [ ] Counting later: `raw_trace_v1` gives per-step `count` (ground-truth counter), `eef_quat`, `gripper_qpos`, a wrist camera, and per-call `ok` = "counter +1" — use `count` to validate that the memory actually tracks the counter.
  - [ ] Only after this is complete, start the counting tasks (button/bowl/pepper).
