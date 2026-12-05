# Todo List — CountVonCount

- [x] **Vision stack**: DINOv3 ViT-B/16 + DeltaTok gDelta (768-d, frozen) selected, gated weights
  obtained, RS1 env built, end-to-end smoke test PASS (`tools/smoke_test_deltatok.py`,
  `results/cvc/versions.txt`).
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
  (button reproduces the published episodes byte-for-byte); lag probed per task (25/15/25 — all
  confirmed by probe); NTP + CVC × 2 replicas trained and evaluated. **Reactive NTP handles n=1 but
  fails n≥2** (button n=3 0%, pepper n=2,3 0%, bowl n=3 25%); **CVC rescues exactly those cases**
  (n=3 at 60–100% vs 0–25%). First eval round was run with a pre-fix harness (zero-step guard froze
  legacy-adapter evals) and falsely showed NTP flat 0% — the NTP eval JSONs were re-run post-fix.
  Details: `docs/datasets.md` (counting section).
- [x] **Dataset cross-validation vs the published HF snapshot**: stacking float-noise close (events
  identical on all 1050 episodes), counting distribution-equal (padding + retry-order differences
  only). `docs/datasets.md` (cross-validation section).
- [x] **Get the baseline's raw eval JSONs + checkpoints**: done — `results/ntp/{final,history,run_logs}/`
  (merged from the NTP branch) and the checkpoints published on HF `CSC2626/ntp` (pulled to RS1).
  Needed for per-episode comparison; our CVC eval JSONs are tracked in `results/cvc/`.
- [x] **Replicate the baseline's counting results to explain the 0%-vs-nonzero discrepancy**: solved.
  The baseline checkpoint through our harness reproduces the published numbers exactly (button 30%,
  n=1 75%, n=3 0%, per-episode identical) — the harness and eval protocol are correct. Our NTP eval
  JSONs had been recorded ~12 h before the zero-step-guard fix (`8d023ac`) and showed its exact
  freeze signature (`api_calls=0`, watchdog aborts); re-run post-fix they give button 50/40%,
  bowl 30/30%, pepper 20/10%. The "NTP flat 0%" result was a stale-harness artifact; the honest
  claim is now n=1 comparable, n≥2 decisive.
- [x] **Probe the delta-token lag for counting**: done (button 25, bowl 25, pepper 25 — probed on the
  1:1 data). **Policy: no re-probing for new collections** — the lag tracks the repetition-cycle
  length (task dynamics), so OOD variants tokenize at the fixed lags.
- [x] **`pair=self` evaluation** for the 12 wave-1 CVC models (`results/cvc/history/401c484/`) and
  the 12 scale-up models (`results/cvc/latest/evals3_*.json`); summaries in `results/latest_results.md`.
- [ ] **`pair=task` evaluation** for all the tasks with CVC models (no new collection needed —
  spec demos are on HF / in the train files).
- [x] **OOD-variant collection for counting**: variants 76–80 / 66–70 / 56–60 collected (10 eps
  per task) and evaluated; unseen counts n = 2/4/5 are a ceiling for both architectures
  (`results/latest_results.md`). Sorting/cleanup OOD would need design first.
- [x] **Adversarial condition** (paper §VII-A): eval-time disturbance hook (random force on the
  towers, p=25%, after each stack), compare recovery NTP vs CVC — no new data needed.
- [x] **Baseline NTP on the new datasets**: NTP ×2 retrained on the identical 200-episode counting
  data; strict same-data comparison in `results/latest_results.md`.
- [x] **Investigate sorting CVC underperformance**: 12/21% vs the baseline's ~84% — both replicas
  agree it is bad; see `docs/ablation_plan.md` (dropout A/B, shortcut test).
- [x] **Counting scale-up**: 200 train / 50 ID-val / 10 OOD episodes per task; NTP and CVC ×2 seeds
  trained with `.best` checkpoints. CVC wins on ID counting (button n=3: 30/30 vs NTP 0/30);
  pepper and OOD remain weak.
- [x] **Ablation study** (`docs/ablation_plan.md`): dropout A/B, shortcut test,
  memory-component test, component ↔ counting, pairing + adversarial, trained single-component
  memory. The best-vs-final checkpoint comparison and the lag grid were not elected and are
  dropped. All 64 ablation stages, the cleanup recipe-v2 training/eval, the 2 retried sorting
  `p=0.25` evals and the 37 single-component stages are complete; results in
  `results/latest_results.md`, artifacts in `results/cvc/latest/` and
  `results/cvc/latest/memory_component_ablation/`.
- [x] **Finalize docs + HF READMEs**: dataset/model repo READMEs, provenance matrix, results
  tables (`docs/training_and_eval.md`, `results/latest_results.md`), commit the docs batch +
  `tools/render_tokens.py`.
- [ ] **Branch coordination**: `datasets` tip `1c22f4c` is not merged into `ntp`
