# Todo List — CountVonCount (block stacking milestone)

Goal: CountVonCount completes block stacking with results directly comparable to baseline NTP, before moving on to counting tasks.

**Setup:** all GPU work is on **robotics-server-1 (RS1)**, inside `~/marcb/CountVonCount`. No Modal, Colab, or other provider. The venv, weights, caches, and temporary images stay inside that clone and are excluded from git via `.git/info/exclude` (local-only), so no model or data gets pushed.

**Dependencies (not my tasks):** baseline NTP implementation/training and its reported numbers. Do not modify the `ntp` branch.

**Data plan (updated 2026-11-21):** raw dataset H5 files are **not shared** — each of us regenerates
them locally from the documented seed recipe (deterministic; team-verified in `docs/dataset_generation.md`).
One collection pass **with 512² images** produces a superset that serves both goals at once: the state
arrays are byte-identical to the colleague's `--no-images` recipe (so training baseline NTP on it
reproduces his results on the same episodes), and the frames feed the memory directly. The
memory-facing derived dataset still contains **only Δ tokens**, never per-step images. Selective
replay from seeds (Option 2) stays as a fallback, not the plan.

- [x] **1. Finish research on the frozen vision stack**
  - [x] HF access to the gated DINOv3 weights obtained
  - [x] Confirm DINOv3 ViT-B/16 (`facebook/dinov3-vitb16-pretrain-lvd1689m`)
  - [x] Confirm DeltaTok checkpoint `Amazon-FAR/deltatok-kinetics` (Apache-2.0), encoder `gΔ` + decoder `hΔ`
  - [x] 512×512 input, both frozen; decoder only for validation, discarded in the final model
  - [x] Delta token is 768-d; frame pairs 15 steps apart; note the `[::-1]` flip in `collect.py:80`
  - [x] Dataset formats agreed and documented in `docs/datasets.md` (was DatasetFormatSuggestion.md, now deleted)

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
  - [x] Adapt my memory to `raw_trace_v1` + their `CountVonCountSamples` view (done 2026-11-21, 60/60 tests): `trace.episode()` loads per-call `ok`; `replay_memory` drives v2 memories step-by-step (`step`/`update_call` with `ok`, children first, zero-length calls included) with the v1 batch path kept verbatim for legacy memories; the view passes fused state rows (`[obj_pos*valid, valid, eef, grip]`) beside image frames and `StateEvolutionMemory.parse_frame` carves them into (N,3); `ntp.data` masks `Episode.states` at invalid slots so both driving paths feed the memory identically. Equivalence proven in `tests/test_samples_bridge.py` (datasets.replay_memory == ntp.data._replay_memory, byte-identical contexts). Still open: use the per-step `count` stream to validate counter tracking, and read the trace's program vocabulary for `prog_id` (memory currently takes the model's `program_ids`).
  - [x] Extend the branch's data loader: read images into `Episode.memory_frames`, keep program names/IDs, build memory context on the fly. (per-call `ok` read from `events/ok` when present; raw `obj_pos` kept as `Episode.states` for the memory)

- [ ] **3b. Generate the block-stacking dataset on RS1 (one collection pass, images ON, same seeds as the baseline)**
  - [ ] Collect **with** 512² agentview images in a single pass, writing to `/mnt/data/…` (1.9 TB free, writable): the state arrays are byte-identical to the colleague's `--no-images` recipe (same `--seed0`/`--task-id` pieces → same episodes), so one pass serves the baseline-NTP reproduction **and** the memory frames. No replay step needed for the milestone. Images ≈ 113 MB / 474-frame episode → ~150 GB on `/mnt/data`, ≈ +30% collection wall time (render + gzip).
  - [ ] Exact seed recipe (colleague's `docs/dataset_generation.md`): `stack_train` = 12 parallel pieces, piece `k` = `--seed0 k×1,000,000` + tasks `train[k::12]` via repeated `--task-id`; `stack_test` = single run, `--seed0 0` (seeds 0–68). Record seed0/split provenance in `results/versions.txt`.
  - [ ] Baseline NTP trains on the state arrays of this same trace (identical episodes to the colleague's) → fair comparison, no separate baseline collection.
  - [ ] Compute Δ tokens from the trace's `image` dataset (only the needed pairs) on the A4000; the memory-facing dataset contains tokens only, never per-step images.
  - [ ] After tokens are computed, optionally prune the raw image streams to reclaim ~150 GB (the seed always allows regeneration).
  - Fallback (team-verified, not planned): Option 2 selective replay from seeds — kept in case disk or re-collection ever becomes a constraint.

- [x] **4. Implement the state-based memory (33 slots × 33 = 1,089 values)** — done in `ntp/evomem.py`, wired into `data.py` / `executor.py` / `train.py`; tests in `tests/test_evomem.py`
  - [x] 17 rolling state/Δ slots: `s(0)`, Δ, `s(t−30)`, Δ, `s(t−15)`, Δ, `s(t)`, with valid bits; keyframe album, oldest dropped when full.
  - [x] 16-entry program history (`prog`, `arg`, `ok` → 32 + valid); revise the `Memory` protocol, training replay, and executor to see non-primitive calls and a success flag.
  - [x] `SlotProjection`: state `N×3 → 32+valid`, Δ `768 → 32+valid`, history `→ 32+valid`; flatten to 1,089 and pass through the existing optional `context_encoder` into the core.
  - [x] Keep per-step refresh and per-call updates identical in training and inference; extend checkpoint save/load to reconstruct the context encoder.

- [x] **5. Generate Δ tokens for the stacking demos on RS1 (done 2026-11-22)**
  - [x] Collected full 512² streams (3b), so tokens are computed from the raw frames, not a selective capture: `tools/compute_delta_tokens.py` records the *exact* (u, v) pairs the memory queries (recorder memory through `_replay_memory`, clamping included), then batch-encodes only those with frozen DINOv3 ViT-B/16 + DeltaTok gDelta. Cache: `/mnt/data/ramy/cvc/delta_tokens.h5` — 1050 episodes, 95,497 pairs, 296 MB, keyed `(ep, u, v)` per lag (`pairs_l<lag>`/`tokens_l<lag>`); extra lags append via `--lag`.
  - [x] Training reads cached deltas: `ntp/evomem._delta` consults `token_fn` first (cache miss = unavailable row, availability no longer requires pixels); `ntp/delta_cache.DeltaTokenCache` scopes lookups per episode (global canonical order = sorted files x sorted names, mirrored by `load_h5_episodes(dir)`); `ntp/train.py --delta-cache` wires it and loads traces pixel-free (`want_images=False` — a train file decompresses to ~65 GB, do not load eagerly). Executor/rollouts: same `token_fn` contract; for live rollouts the cache covers pre-generated traces, else fall back to `delta_fn`.
  - [x] Validated: batch invariance (batch 1 vs 8, ≤ 4.4e-4) and cache-driven pixel-free replay == live-encoder replay (≤ 3.6e-4, 0 misses, every decision point carries valid delta rows) on stack_test + stack_train_5 (`tools/validate_delta_cache.py`). Generator is resume-safe and drops partial groups from killed runs.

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
  - [x] Counting milestone (2026-11-23): recollected the 3 counting tasks with frames (Theo's seed
        recipe; button reproduces his episodes byte-for-byte), lag probe chose 25/15/25, trained
        NTP + CVC x 2 replicas per task, evaluated on the val sets with ntp/rollout.py --memory
        evomem. RESULT: NTP 0% on every task/n/replica (reactive press/shake loop, count error +23
        on button); CVC 50-60% button/bowl, 30% pepper, with n=3 at 60-100% vs NTP's 0% — the
        memory decisively breaks the reactive ambiguity. Details: docs/counting_milestone.md.
  - [ ] Protocol: add `--seed` to `ntp.train` (TrainConfig.seed exists but is not CLI-exposed) + a replica
        sweep script (N training runs per model, eval each on the full test set, report mean +/- std).
        Motivation: identical configs produced 70% vs 0% rollout success (cuDNN nondeterminism);
        single-run comparisons are unreliable.
  - [ ] Counting lag study: the default lag 15 spans HALF a repetition cycle on counting (button ~29
        steps/cycle, pepper ~23). Recollect counting with frames, sweep lag in {5..45} with a linear
        probe of memory.read() against the per-step `count` ground truth, and pick the best per task.
  - [ ] Dataset: build `cvc_v1` files for every task (docs/datasets.md section B) with
        `tools/make_cvc_dataset.py` (raw traces + token cache -> tokens embedded, `delta_lag` +
        encoder revisions stamped), and push them to HF `CSC2626/cvc` at the end.
  - [ ] Later: re-evaluate with `--pair task` (the paper's protocol: spec = a different demo of the same task)
        to test spec-distribution generalization. All runs so far use Theo's `pair=self` (easier; he flags it as
        optimistic in docs/training_and_eval.md). One-flag retrain + rollout re-eval.
  - [ ] Later: adversarial-condition eval (paper section VII-A): after each successful stack, apply a random
        force to the towers with p=25%, compare recovery NTP vs CountVonCount (paper: reactive 0.863->0.663,
        GRU 0.884->0.422). Not implemented in ntp/rollout.py — needs a disturbance hook in the eval loop.
