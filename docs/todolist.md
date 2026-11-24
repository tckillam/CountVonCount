# Todo List — CountVonCount

- [x] **Vision stack**: DINOv3 ViT-B/16 + DeltaTok gDelta (768-d, frozen) selected, gated weights
  obtained, RS1 env built, end-to-end smoke test PASS (`tools/smoke_test_deltatok.py`,
  `results/cvc/smoke_test.md`, `results/cvc/versions.txt`).
- [x] **Memory implemented**: 33-slot `StateEvolutionMemory` + `SlotProjection` (`ntp/evomem.py`),
  wired into data/executor/train, checkpoints round-trip the context encoder, tests pass.
- [x] **Branch integrated with the baseline NTP work**: rebased/merged repeatedly (incl. the final
  NTP baseline 2026-11-23); memory ↔ NTP sample-view equivalence proven byte-identical
  (`tests/test_samples_bridge.py`); counting keeps its reactive ambiguity by design — the memory testbed.
- [x] **Stacking dataset**: 1050 episodes collected with frames on RS1 (the published seed recipe;
  cross-validated against the HF snapshot — structure identical, float-noise close:
  `docs/datasets.md` (cross-validation section)).
- [x] **Delta tokens + cvc_v1 format**: recorder-exact pairs (95k pairs, 296 MB), cache validated
  (0 misses, batch-invariant, pixel-free replay == live encoder), format documented
  (`docs/datasets.md`), everything published to HF **CSC2626/cvc** (stacking + counting, 8 files).
- [x] **Harness**: RobotAPI/SimRobot adapters with the expert's held-object semantics, zero-step
  guard, camera pass-through for memory rollouts, `ntp/rollout.py --memory evomem`, lag probe
  (`tools/count_probe.py`), dataset cross-comparison tools.
- [x] **Stacking milestone**: NTP merged 90% (baseline NTP: 96/100%); CVC unmerged 70%, merged 20–66%
  (bimodal across replicas) — parity within run-to-run variance. Merged cvc files in
  `cvc_dataset_merged/` on RS1.
- [x] **Counting milestone — the thesis result**: recollected the 3 counting tasks with frames
  (button reproduces the published episodes byte-for-byte); lag probed per task (25/15/25 — the default 15
  spans half a repetition cycle); NTP + CVC × 2 replicas trained and evaluated. **NTP 0% on every
  task/n/replica** (reactive press/shake loop, count error +23 on button); **CVC 50–60%
  button/bowl, 30% pepper, with n=3 at 60–100% vs NTP's 0%**. Details: `docs/datasets.md` (counting section).
- [x] **Dataset cross-validation vs the published HF snapshot**: stacking float-noise close (events
  identical on all 1050 episodes), counting distribution-equal (padding + retry-order differences
  only). `docs/datasets.md` (cross-validation section).

- [ ] **Replica sweep**: CVC merged-stacking replicas are bimodal (20% / 66%) — train 3–4 replicas
  of NTP-merged and CVC-merged, report mean ± std. `--seed` is now in `ntp.train` (via the baseline
  merge); what's missing is the sweep + aggregation script. Also applies to counting (50-episode
  datasets → larger variance still).
- [ ] **`pair=task` evaluation**: retrain + re-eval CVC on the baseline spec demos (one flag; the spec
  files are on the HF snapshot) — the paper's stricter protocol, testing spec-distribution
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
- [x] **Get the baseline's raw eval JSONs + checkpoints**: done — `results/ntp/{final,history,run_logs}/`
  (merged from the NTP branch) and the checkpoints published on HF `CSC2626/ntp` (pulled to RS1).
  Needed for per-episode comparison; our CVC eval JSONs are tracked in `results/cvc/`.
- [ ] **Replicate the baseline's counting results to explain the 0%-vs-nonzero discrepancy**: the
  published NTP baseline gets 30–40% on button/bowl/pepper (n=1 up to 75–100%, bowl n=3 at 33%;
  `results/ntp/final/rollout_{button,bowl,pepper}*.json`), while our NTP rerun is flat 0% on every
  task/n/replica (`results/cvc/eval_*_ntp_r*.json`, count error +23 runaway on button). Load his HF
  checkpoints, re-run his eval episodes with our harness, and diff the two protocols (budgets,
  zero-step handling, eval episode set, object mask) to find where the gap comes from — a 0% vs 33%
  gap on identical configs is an instrumentation difference until proven otherwise.
- [ ] **Probe the delta-token lag for every task**: button is done (25, probed). Remaining:
  bowl + pepper re-probe (token caches at candidate lags already exist for {15, 25, 30}; ~2 min
  each), stacking probe (needs token caches at candidate lags — build via
  `tools/compute_delta_tokens.py --lag`), sorting + cleanup (need frames collected first — the
  published traces are state-only; recollect with frames like the counting tasks, then build
  caches and probe). Update `docs/training_and_eval.md` "Delta-token lag choice" with the results.
- [ ] **Counting scale-up**: 50 episodes/task is small and pepper is the weakest task (30%, shortest
  cycle, most visual count signal). Cheap levers: more demos per task (`--demos-per-task`) and/or a
  finer lag grid around the probed values (button 25, bowl 15, pepper 25).
- [ ] **Sorting with CVC**: the baseline's weak spot (75–84% vs the paper's >90%, mostly budget-exhaustion
  failures) — a second candidate task for the memory beyond counting.
- [ ] **Team coordination**: `datasets` tip `1c22f4c` is not merged into `ntp` (small conflicts in
  `collect_memory.py` / `ntp_samples.py` — whoever merges resolves); flag that the executor
  zero-step guard and the rollout memory extensions live in the baseline's files.
