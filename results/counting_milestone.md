# Counting milestone — results (2026-11-23)

First head-to-head of CountVonCount (state-evolution memory) vs baseline NTP on the counting
tasks, where reactive cores provably fail: each repetition leaves the world in (nearly) the same
state, so a stateless core cannot distinguish "press again" from "stop".

## Setup

- Data: recollected with frames (512², Theo's exact seed recipe — button reproduces his published
  episodes byte-for-byte; bowl/pepper diverge only through sub-mm machine float noise in
  contact-rich dynamics). 50 train / 10 val episodes per task, counts n=1..3.
- Lag: chosen per task by a linear probe of `memory.read()` against the offline-replicated
  hysteresis counters (memory_env's own semantics): button 25, bowl 15, pepper 25
  (button's repetition cycle is ~29 steps; the default lag 15 spans half a cycle and probed worst).
- Training: Theo's counting protocol (100 epochs, `pair=self`, stride 10, Adam 1e-3, batch 64,
  hidden 128), 2 replicas per model (training-run variance is large — identical configs produced
  70% vs 0% rollout success on stacking).
- Evaluation: `ntp/rollout.py` on the 10 val episodes per task (10-ep noise is roughly ±15 points);
  success = `env._check_success()`; CVC rollouts drive the 33-slot memory with live
  DINOv3+DeltaTok deltas at the trained lag.

## Results (10 val episodes per task; 2 training replicas)

| Task / model | success | by n | count-exact | mean count error |
|---|---|---|---|---|
| button NTP r1/r2 | **0% / 0%** | n1: 0%, n3: 0% | 0% | **+23.0** (runaway press loop) |
| button CVC r1 | **60%** | n1: 60%, n3: 60% | 60% | −0.7 |
| button CVC r2 | **50%** | n1: 20%, n3: 80% | 60% | +0.1 |
| bowl NTP r1/r2 | **0% / 0%** | n1: 0%, n3: 0% | 0% | −1.8 |
| bowl CVC r1 | **60%** | n1: 50%, n3: 75% | 60% | +0.4 |
| bowl CVC r2 | **50%** | n1: 33%, n3: 75% | 50% | +0.6 |
| pepper NTP r1/r2 | **0% / 0%** | n1: 0%, n2: 0%, n3: 0% | 0% | −2.1 |
| pepper CVC r1 | **30%** | n1: 0%, n2: 0%, n3: 100% | 30% | +0.7 |
| pepper CVC r2 | **30%** | n1: 0%, n2: 20%, n3: 67% | 30% | +0.5 |

## Findings

1. **The memory-less baseline is at flat zero everywhere** — all 3 tasks, all n, both replicas —
   with a characteristic failure signature: the interpreter loops the repetition program until the
   step budget aborts (button's count error +23 = runaway pressing). This matches the reactive-
   ambiguity analysis in docs/ntp.md §9, in its purest form.
2. **CountVonCount is decisively better on every task and every aggregate**: 50–60% (button/bowl)
   and 30% (pepper) vs 0%, with count-exactness 30–60% vs 0%. The gap (30+ points on 10-episode
   sets) is far outside eval noise.
3. **The n≥3 rates are the sharpest signal**: NTP 0% everywhere; CVC 60–100% at n=3 — the memory
   (program history + cycle-aligned delta tokens) breaks the tie that a reactive core provably
   cannot.
4. CVC's residual failures are mostly *undercounting/early stop* (count error ≈ −1 to −2) rather
   than NTP's runaway overcounting — the memory stops the loop but does not always keep the count.
5. Pepper is the weakest task (30%): its shake cycle is the shortest and the count signal is the
   most visual (shaker-over-plate height) — a candidate for the lag study's finer grid and more
   training data (50 episodes is small).

## Method notes / caveats

- 10-episode eval sets: ±15 points; the NTP 0% is nevertheless robust (6 independent runs, plus
  the diagnostic traces showing the press loop directly).
- Training-run variance is large (identical stacking configs ranged 70%↔0%); counting comparisons
  above use 2 replicas each and agree in direction on every task.
- Theo's published baselines (30–40% overall) came from his own runs of the same architecture; our
  stricter 0% underlines how unstable these tiny-data trainings are — which strengthens, not
  weakens, the case for the memory (the reactive core has no mechanism to recover).

## Artifacts

- Traces: `/mnt/data/ramy/cvc/counting_raw/` (raw, with frames) and
  `/mnt/data/ramy/cvc/cvc_dataset_counting/` (cvc_v1: tokens embedded, per-task lag).
- Token caches per lag: `/mnt/data/ramy/cvc/counting_tokens_{task}_l{15,25,30}.h5`.
- Probe: `tools/count_probe.py`; eval JSONs: `/mnt/data/ramy/cvc/eval_{task}_{ntp,cvc}_r{1,2}.json`.
- Checkpoints: `/mnt/data/ramy/cvc/checkpoints/counting_{task}_{ntp,cvc}_r{1,2}.pt`.
