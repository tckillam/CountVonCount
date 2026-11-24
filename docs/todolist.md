# Todo List — CountVonCount

**Setup:** all GPU work on **robotics-server-1 (RS1)**, in `~/marcb/CountVonCount` (venv, weights,
caches stay local-only; HF token in `hf_cache/token` — refresh ~monthly; `unset HF_TOKEN` before runs).

**Docs:** dataset formats in `docs/datasets.md`; milestone results in `docs/datasets.md` (counting section);
dataset cross-validation in `docs/datasets.md` (cross-validation section); Theo's baseline methods and results in
`docs/training_and_eval.md`; model details in `docs/ntp_and_cvc_architecture.md`.

## Completed

- [x] **Vision stack**: DINOv3 ViT-B/16 + DeltaTok gDelta (768-d, frozen) selected, gated weights
  obtained, RS1 env built, end-to-end smoke test PASS (`tools/smoke_test_deltatok.py`,
  `results/smoke_test.md`, `results/versions.txt`).
- [x] **Memory implemented**: 33-slot `StateEvolutionMemory` + `SlotProjection` (`ntp/evomem.py`),
  wired into data/executor/train, checkpoints round-trip the context encoder, tests pass.
- [x] **Branch integrated with the colleagues' work**: rebased/merged repeatedly (incl. Theo's final
  baseline 2026-11-23); memory ↔ their sample view equivalence proven byte-identical
  (`tests/test_samples_bridge.py`); counting keeps its reactive ambiguity by design — the memory testbed.
- [x] **Stacking dataset**: 1050 episodes collected with frames on RS1 (Theo's seed recipe;
  cross-validated against his HF snapshot — structure identical, float-noise close:
  `docs/datasets.md` (cross-validation section)).
- [x] **Delta tokens + cvc_v1 format**: recorder-exact pairs (95k pairs, 296 MB), cache validated
  (0 misses, batch-invariant, pixel-free replay == live encoder), format documented
  (`docs/datasets.md`), everything published to HF **CSC2626/cvc** (stacking + counting, 8 files).
- [x] **Harness**: RobotAPI/SimRobot adapters with the expert's held-object semantics, zero-step
  guard, camera pass-through for memory rollouts, `ntp/rollout.py --memory evomem`, lag probe
  (`tools/count_probe.py`), dataset cross-comparison tools.
- [x] **Stacking milestone**: NTP merged 90% (Theo: 96/100%); CVC unmerged 70%, merged 20–66%
  (bimodal across replicas) — parity within run-to-run variance. Merged cvc files in
  `cvc_dataset_merged/` on RS1.
- [x] **Counting milestone — the thesis result**: recollected the 3 counting tasks with frames
  (button reproduces Theo's episodes byte-for-byte); lag probed per task (25/15/25 — the default 15
  spans half a repetition cycle); NTP + CVC × 2 replicas trained and evaluated. **NTP 0% on every
  task/n/replica** (reactive press/shake loop, count error +23 on button); **CVC 50–60%
  button/bowl, 30% pepper, with n=3 at 60–100% vs NTP's 0%**. Details: `docs/datasets.md` (counting section).
- [x] **Dataset cross-validation vs Theo's HF snapshot**: stacking float-noise close (events
  identical on all 1050 episodes), counting distribution-equal (padding + retry-order differences
  only). `docs/datasets.md` (cross-validation section).

## Open

- [ ] **Replica sweep**: CVC merged-stacking replicas are bimodal (20% / 66%) — train 3–4 replicas
  of NTP-merged and CVC-merged, report mean ± std. `--seed` is now in `ntp.train` (via Theo's
  merge); what's missing is the sweep + aggregation script. Also applies to counting (50-episode
  datasets → larger variance still).
- [ ] **`pair=task` evaluation**: retrain + re-eval CVC on Theo's spec demos (one flag; the spec
  files are on his HF snapshot) — the paper's stricter protocol, testing spec-distribution
  generalization beyond `pair=self`.
- [ ] **`pair=task` for counting** (0 new collection needed): the counting train files contain
  2–27 same-instance demos per task, so pairs are available from existing files; the val file's
  other demo serves as the eval spec. Retrain NTP + CVC ×2 replicas, re-eval with
  `--pair task --spec-data`, report per-n. Comparable to the published counting rows
  (button 40%, bowl 30%, pepper 30% — all failing n≥2 under `pair=task`).
- [ ] **OOD-variant collection for counting** (the VLA-REPLICA one-shot set): the ID-distribution
  val sets are in-distribution (new layouts only). `collect_memory.py --variants` (e.g. ids 71–75,
  51/56/60 — new object configurations/counts) collects one demo per OOD variant, deterministic.
  Then: eval CVC vs NTP one-shot on the OOD set, per-n. All current counting results are
  `pair=self` on ID-distribution val episodes — no OOD tested yet.
- [ ] **Adversarial condition** (paper §VII-A): add a disturbance hook to the eval loop (random
  force on the towers, p=25%, after each stack) and compare recovery NTP vs CVC
  (paper: reactive 0.863 → 0.663, GRU 0.884 → 0.422). This is also the first eval axis where
  *repeat runs* are meaningful (each run sees different knock patterns).
- [ ] **Get Theo's raw eval JSONs + checkpoints** (ask; they are laptop-only): `results/final/rollout_*.json`
  and the checkpoint set — `results/` and `checkpoints/` are gitignored on his side, so only the
  summarized numbers are in `docs/training_and_eval.md`. Needed for per-episode comparison before
  the milestone freeze; our side's eval JSONs are all committed.
- [ ] **Probe the delta-token lag for every task**: button is done (25, probed). Remaining:
  bowl + pepper re-probe (token caches at candidate lags already exist for {15, 25, 30}; ~2 min
  each), stacking probe (needs token caches at candidate lags — build via
  `tools/compute_delta_tokens.py --lag`), sorting + cleanup (need frames collected first — the
  published traces are state-only; recollect with frames like the counting tasks, then build
  caches and probe). Update `docs/training_and_eval.md` "Delta-token lag choice" with the results.
- [ ] **Counting scale-up**: 50 episodes/task is small and pepper is the weakest task (30%, shortest
  cycle, most visual count signal). Cheap levers: more demos per task (`--demos-per-task`) and/or a
  finer lag grid around the probed values (button 25, bowl 15, pepper 25).
- [ ] **Sorting with CVC**: Theo's weak spot (75–84% vs the paper's >90%, mostly budget-exhaustion
  failures) — a second candidate task for the memory beyond counting.
- [ ] **Team coordination**: `datasets` tip `1c22f4c` is not merged into `ntp` (small conflicts in
  `collect_memory.py` / `ntp_samples.py` — whoever merges resolves); flag to Theo that the executor
  zero-step guard and the rollout memory extensions live in his files.
- [ ] **Recurring hygiene**: `git status --ignored` before each push (no weights/data/caches
  staged); HF token refresh when it expires.
