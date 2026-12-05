# Trained single-component memory

Closed-loop `env._check_success()`. `all` = published full-memory CVC, `none` = published memory-less NTP; both are existing controls on the same eval sets.

| Task | Arm | Seed | ID val50 | n=1 | n=3 | OOD | count exact |
|---|---|---|---|---|---|---|---|
| button | states | r1 | 6% | 15% | 0% | 0% | 6% |
| button | states | r2 | 6% | 15% | 0% | 0% | 6% |
| button | deltas | r1 | 42% | 35% | 47% | 0% | 42% |
| button | deltas | r2 | 98% | 100% | 97% | 10% | 98% |
| button | history | r1 | 100% | 100% | 100% | 0% | 100% |
| button | history | r2 | 100% | 100% | 100% | 0% | 100% |
| button | all | r1 | 100% | 100% | 100% | 0% | 100% |
| button | all | r2 | 100% | 100% | 100% | 0% | 100% |
| button | none | r1 | 40% | 100% | 0% | 0% | 40% |
| button | none | r2 | 40% | 100% | 0% | 0% | 40% |
| bowl | states | r1 | 64% | 100% | 40% | 40% | 64% |
| bowl | states | r2 | 38% | 65% | 20% | 30% | 40% |
| bowl | deltas | r1 | 78% | 70% | 83% | 0% | 78% |
| bowl | deltas | r2 | 94% | 95% | 93% | 0% | 94% |
| bowl | history | r1 | 100% | 100% | 100% | 10% | 100% |
| bowl | history | r2 | 100% | 100% | 100% | 0% | 100% |
| bowl | all | r1 | 86% | 95% | 80% | 0% | 86% |
| bowl | all | r2 | 100% | 100% | 100% | 0% | 100% |
| bowl | none | r1 | 58% | 80% | 43% | 30% | 58% |
| bowl | none | r2 | 68% | 90% | 53% | 40% | 68% |

## Reading

- button: best single-component arm is `history` r2 at 100% ID val50; full-memory CVC 100%, 100%.
- bowl: best single-component arm is `history` r2 at 100% ID val50; full-memory CVC 86%, 100%.

Teacher-forced accuracy does not discriminate here; ID n=3 is the decisive split.
Eval artifacts: `results/cvc/latest/memory_component_ablation/` on GitHub and `results/latest/memory_component_ablation/` on the `CSC2626/cvc` dataset repo.
Checkpoints: `latest/memory_component_ablation/` on the `CSC2626/cvc` model repo.
