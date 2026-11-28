# Ablation results (E1 / E3 / E4 / E6)

All runs: `.best` checkpoints, `pair=self` unless stated, fixed lags (counting 25, stacking/sorting 15), offline HF env, image-free `cvc_v3` counting sets. Stacking/sorting evals use the first 50 test episodes for every arm (sort_test has 100).


## E1 — context/history dropout A/B (0.15/0.15 vs 0/0)

| task | seed | split | drop 0.15 | drop 0 | delta |
|---|---|---|---|---|---|
| button | 1 | val50 | 100% | 0% | -100 pp |
| button | 1 | ood | 0% | 0% | +0 pp |
| button | 2 | val50 | 100% | 100% | +0 pp |
| button | 2 | ood | 0% | 0% | +0 pp |
| bowl | 1 | val50 | 86% | 98% | +12 pp |
| bowl | 1 | ood | 0% | 0% | +0 pp |
| bowl | 2 | val50 | 100% | 100% | +0 pp |
| bowl | 2 | ood | 0% | 0% | +0 pp |
| pepper | 1 | val50 | 56% | 40% | -16 pp |
| pepper | 1 | ood | 40% | 20% | -20 pp |
| pepper | 2 | val50 | 72% | 48% | -24 pp |
| pepper | 2 | ood | 40% | 20% | -20 pp |

Stacking/sorting (fresh trainings at 100 epochs, both arms):

| task | seed | drop 0.15 | drop 0 | delta |
|---|---|---|---|---|
| stack | 1 | 90% | 70% | -20 pp |
| stack | 2 | 86% | 86% | +0 pp |
| sort | 1 | 76% | 2% | -74 pp |
| sort | 2 | 86% | 44% | -42 pp |

## E3 — teacher-forced input ablations

`spec_from_other_ep` object accuracy collapsing is the memory-shortcut signature (the model reads the next block from memory instead of the demo). `no_memory` program accuracy near 100% means the core still works without memory.

| task | model | full prog | full obj | no_memory prog | no_memory obj | spec-swap obj | spec-swap Δ obj |
|---|---|---|---|---|---|---|---|
| button | `button_cvc_r1.pt.best` | 100% | 100% | 94% | 100% | 100% | +0 pp |
| button | `button_cvc_r2.pt.best` | 100% | 100% | 94% | 100% | 100% | +0 pp |
| button | `button_nodrop_r1.pt.best` | 100% | 100% | 79% | 100% | 100% | +0 pp |
| button | `button_nodrop_r2.pt.best` | 100% | 100% | 58% | 100% | 100% | +0 pp |
| button | `button_ntp_r1.pt.best` | 94% | 100% | n/a | n/a | 100% | +0 pp |
| bowl | `bowl_cvc_r1.pt.best` | 99% | 100% | 97% | 100% | 100% | +0 pp |
| bowl | `bowl_cvc_r2.pt.best` | 100% | 100% | 96% | 100% | 100% | +0 pp |
| bowl | `bowl_nodrop_r1.pt.best` | 100% | 100% | 54% | 100% | 100% | +0 pp |
| bowl | `bowl_nodrop_r2.pt.best` | 100% | 100% | 54% | 100% | 100% | +0 pp |
| bowl | `bowl_ntp_r1.pt.best` | 97% | 100% | n/a | n/a | 100% | +0 pp |
| pepper | `pepper_cvc_r1.pt.best` | 98% | 100% | 95% | 100% | 100% | +0 pp |
| pepper | `pepper_cvc_r2.pt.best` | 99% | 100% | 95% | 100% | 100% | +0 pp |
| pepper | `pepper_nodrop_r1.pt.best` | 98% | 100% | 61% | 27% | 100% | +0 pp |
| pepper | `pepper_nodrop_r2.pt.best` | 98% | 100% | 61% | 27% | 100% | +0 pp |
| pepper | `pepper_ntp_r1.pt.best` | 97% | 100% | n/a | n/a | 100% | +0 pp |
| stack | `stack.pt` | 100% | 100% | n/a | n/a | 65% | -35 pp |
| stack | `stack_cvc_r1.pt` | 100% | 100% | 70% | 83% | 59% | -41 pp |
| stack | `stack_cvc_r2.pt` | 100% | 100% | 80% | 65% | 72% | -28 pp |
| stack | `stack_drop_r1.pt.best` | 100% | 100% | 100% | 100% | 65% | -35 pp |
| stack | `stack_drop_r2.pt.best` | 100% | 100% | 100% | 100% | 71% | -29 pp |
| stack | `stack_nodrop_r1.pt.best` | 100% | 100% | 60% | 72% | 67% | -33 pp |
| stack | `stack_nodrop_r2.pt.best` | 100% | 100% | 75% | 72% | 69% | -31 pp |
| sort | `sort.pt` | 100% | 99% | n/a | n/a | 48% | -51 pp |
| sort | `sort_cvc_r1.pt` | 100% | 92% | 78% | 50% | 69% | -23 pp |
| sort | `sort_cvc_r2.pt` | 100% | 96% | 77% | 62% | 64% | -32 pp |
| sort | `sort_drop_r1.pt.best` | 100% | 99% | 100% | 95% | 60% | -39 pp |
| sort | `sort_drop_r2.pt.best` | 100% | 100% | 100% | 94% | 57% | -43 pp |
| sort | `sort_nodrop_r1.pt.best` | 100% | 84% | 64% | 37% | 67% | -18 pp |
| sort | `sort_nodrop_r2.pt.best` | 100% | 98% | 78% | 52% | 65% | -33 pp |

## E4 — which memory component carries the count signal?

Per-n closed-loop success (mean count error in parentheses) against the teacher-forced program accuracy when each component is zeroed. ID n=1/3, OOD n=2/4/5.

| task | model | TF full prog | −history | −deltas | −states | ID n=1 | ID n=3 | OOD n=2/4/5 | mean count err |
|---|---|---|---|---|---|---|---|---|---|
| button | drop r1 | 100% | 100% | 95% | 100% | 100%(+0.0) | 100%(+0.0) | 0%(+1.0)/0%(-1.0)/0%(-2.0) | +0.0 |
| button | drop r2 | 100% | 100% | 88% | 100% | 100%(+0.0) | 100%(+0.0) | 0%(+0.5)/0%(-1.0)/0%(-2.0) | +0.0 |
| button | nodrop r1 | 100% | 99% | 92% | 77% | 0%(-1.0) | 0%(-3.0) | 0%(-2.0)/0%(-4.0)/0%(-5.0) | -2.2 |
| button | nodrop r2 | 100% | 99% | 92% | 60% | 100%(+0.0) | 100%(+0.0) | 0%(+0.5)/0%(-1.0)/0%(-2.0) | +0.0 |
| bowl | drop r1 | 99% | 98% | 100% | 99% | 95%(+0.1) | 80%(-0.4) | 0%(+1.0)/0%(-1.0) | -0.2 |
| bowl | drop r2 | 100% | 100% | 100% | 100% | 100%(+0.0) | 100%(+0.0) | 0%(+1.0)/0%(-1.0) | +0.0 |
| bowl | nodrop r1 | 100% | 96% | 87% | 78% | 100%(+0.0) | 97%(-0.1) | 0%(+1.0)/0%(-1.0) | -0.0 |
| bowl | nodrop r2 | 100% | 96% | 88% | 72% | 100%(+0.0) | 100%(+0.0) | 0%(+1.0)/0%(-1.0) | +0.0 |
| pepper | drop r1 | 98% | 97% | 88% | 93% | 60%(+0.5) | 60%(-0.4) | 0%(-1.5)/0%(-2.2) | +0.1 |
| pepper | drop r2 | 99% | 99% | 97% | 97% | 85%(+0.2) | 80%(+0.1) | 0%(-1.0)/0%(-2.0) | +0.3 |
| pepper | nodrop r1 | 98% | 96% | 94% | 61% | 10%(+1.4) | 90%(+0.2) | 0%(-1.0)/0%(-0.2) | +0.8 |
| pepper | nodrop r2 | 98% | 92% | 92% | 61% | 30%(+0.8) | 80%(-0.1) | 0%(-1.0)/0%(-2.2) | +0.5 |

**Reading aid**: if `−history` or `−deltas` depresses teacher-forced program accuracy for the models that fail at n=4/5, the 16-slot history / delta album is where the count signal saturates. If teacher-forced metrics stay high while closed-loop OOD collapses, the failure is execution/generalization, not the memory representation.


## E6a — pair=task (spec demo from the training file) vs pair=self

| task | model | pair=self | pair=task | delta | spec fallbacks |
|---|---|---|---|---|---|
| button | cvc r1 | 100% | 100% | +0 pp | 0 |
| button | cvc r2 | 100% | 98% | -2 pp | 0 |
| button | ntp r1 | 40% | 38% | -2 pp | 0 |
| button | ntp r2 | 40% | 40% | +0 pp | 0 |
| bowl | cvc r1 | 86% | 32% | -54 pp | 0 |
| bowl | cvc r2 | 100% | 46% | -54 pp | 0 |
| bowl | ntp r1 | 58% | 6% | -52 pp | 0 |
| bowl | ntp r2 | 68% | 6% | -62 pp | 0 |
| pepper | cvc r1 | 56% | 64% | +8 pp | 0 |
| pepper | cvc r2 | 72% | 56% | -16 pp | 0 |
| pepper | ntp r1 | 50% | 12% | -38 pp | 0 |
| pepper | ntp r2 | 92% | 2% | -90 pp | 0 |

## E6b — eval-time adversarial forces (p=0 control vs p=0.25)

| task | model | p=0 | p=0.25 | delta | disturbances (p=0.25) |
|---|---|---|---|---|---|
| stack | cvc_r1 | 64% | 40% | -24 pp | 46 |
| stack | cvc_r2 | 80% | 44% | -36 pp | 44 |
| stack | ntp | 96% | 42% | -54 pp | 48 |
| sort | cvc_r1 | 14% | 4% | -10 pp | 46 |
| sort | cvc_r2 | 34% | 14% | -20 pp | 46 |
| sort | ntp | 84% | 2% | -82 pp | 53 |
