# Demos — rollout videos and delta-token reconstruction figures

24 mp4s recorded with `ntp/rollout.py --episode <i> --record <file>`, one **success** and one **fail** per task per eval type. Every video was re-run and its `success` flag verified against the episode in the corresponding eval JSON. `demos/provenance.json` holds the exact checkpoint, dataset, episode index and flags for each file.

| Directory | Contents |
|---|---|
| `id/` | all six tasks, 50-episode ID eval sets |
| `ood/` | counting tasks (button / bowl / pepper), 10-episode unseen-count sets |
| `adversarial/` | stacking + sorting, `--adversarial-p 0.25` (eval-time random forces) |
| `delta_recon/` | 24 delta-token reconstruction figures, two per task per token family |

## Files

| File | Policy | Episode | `p` | Verified |
|---|---|---|---|---|
| `id/button_success.mp4` | recipe-v2 CVC r1 (`.best`) | 0 | 0.0 | success |
| `id/button_fail.mp4` | NTP baseline r1 (`.best`) | 10 | 0.0 | fail |
| `id/bowl_success.mp4` | recipe-v2 CVC r1 (`.best`) | 0 | 0.0 | success |
| `id/bowl_fail.mp4` | recipe-v2 CVC r1 (`.best`) | 19 | 0.0 | fail |
| `id/pepper_success.mp4` | recipe-v2 CVC r1 (`.best`) | 1 | 0.0 | success |
| `id/pepper_fail.mp4` | recipe-v2 CVC r1 (`.best`) | 0 | 0.0 | fail |
| `id/stack_success.mp4` | recipe-v2 CVC drop r1 | 0 | 0.0 | success |
| `id/stack_fail.mp4` | recipe-v2 CVC drop r1 | 3 | 0.0 | fail |
| `id/sort_success.mp4` | recipe-v2 CVC drop r1 | 0 | 0.0 | success |
| `id/sort_fail.mp4` | recipe-v2 CVC drop r1 | 4 | 0.0 | fail |
| `id/cleanup_success.mp4` | recipe-v2 CVC drop r1 | 0 | 0.0 | success |
| `id/cleanup_fail.mp4` | wave-1 CVC r1 | 39 | 0.0 | fail |
| `ood/button_fail.mp4` | recipe-v2 CVC r1 (`.best`) | 0 | 0.0 | fail |
| `ood/bowl_success.mp4` | NTP baseline r1 (`.best`) | 0 | 0.0 | success |
| `ood/bowl_fail.mp4` | recipe-v2 CVC r1 (`.best`) | 0 | 0.0 | fail |
| `ood/pepper_success.mp4` | recipe-v2 CVC r1 (`.best`) | 4 | 0.0 | success |
| `ood/pepper_fail.mp4` | recipe-v2 CVC r1 (`.best`) | 0 | 0.0 | fail |
| `adversarial/stack_success.mp4` | wave-1 CVC r1, p=0.25 | 4 | 0.25 | success |
| `adversarial/stack_success_2.mp4` | wave-1 CVC r1, p=0.5 | 0 | 0.5 | success |
| `adversarial/stack_success_3.mp4` | wave-1 CVC r1, p=0.25 | 5 | 0.25 | success |
| `adversarial/stack_fail.mp4` | wave-1 CVC r1, p=0.25 | 0 | 0.25 | fail |
| `adversarial/sort_success.mp4` | wave-1 CVC r1, p=0.25 | 32 | 0.25 | success |
| `adversarial/sort_fail.mp4` | wave-1 CVC r1, p=0.25 | 0 | 0.25 | fail |
| `ood/button_nearmiss.mp4` | recipe-v2 CVC r1 (`.best`) | 0 | 0.0 | fail |

## Notes on coverage

- **OOD exists only for the three counting tasks**; adversarial evals were run only on stacking and sorting.
- **`ood/button_nearmiss.mp4`**: no policy succeeds on any button OOD episode (unseen counts n = 2/4/5 are 0% for both CVC and NTP). This is the episode with the smallest count error — the closest available stand-in for a success. It is a **failure**, not a success.
- **`id/button_fail.mp4`** uses the NTP baseline: recipe-v2 CVC scores 100% on the button ID set, so no CVC failure exists. **`id/cleanup_fail.mp4`** uses the wave-1 CVC checkpoint (98% on cleanup), since recipe-v2 CVC is 100% there. **`ood/bowl_success.mp4`** uses the NTP baseline (30% on bowl OOD), since recipe-v2 CVC scores 0% there.
- Adversarial videos come from the adversarial eval configurations (wave-1 CVC checkpoints + NTP baseline) that produced the adversarial results. A single-episode re-run starts its disturbance RNG fresh, so each outcome was verified rather than assumed.
- The two extra stacking successes use force 1.0 at higher disturbance probabilities, and a wider sweep found no success with a toppled tower. Forces from 1.5 to 2.5 knock cubes off the table and every rollout fails, while force 1.0 succeeds only when blocks are shaken, so a knocked-down-then-rebuilt success would need a re-planning policy outside the published evals.

## Delta-token reconstruction figures

`delta_recon/` holds 24 three-panel PNGs (start frame | ground truth final frame | reconstruction from the delta token), two examples per task for both token families: rolling `lag` pairs and call-end `state` (album) pairs. Pairs are the exact cached `delta_pairs`/`delta_tokens`; frames come from the image-bearing raw traces on RS1, matched by seed. Lag is 25 for counting tasks and 15 for the others.

Each figure has a matching `.npz` in `delta_recon/data/` with both raw frames, the RGB-head oracle `head(f_v)` and `oracle_u`, the reconstruction `head(f_v_hat)`, the 32×32 patch cosine-similarity map, the 768-d token and the example metadata. `delta_recon/manifest.json` records the pair, seed, source files and metrics. The RGB head is lossy on these scenes, so the oracle is the fair comparison and the heatmap shows which patches the token reconstructs well.

Rebuild five-panel variants (oracle + heatmap) without recollecting, on any machine with numpy and Pillow, or recollect on RS1:

```bash
python tools/collect_delta_recon.py --render5 --out demos/delta_recon
python tools/collect_delta_recon.py --out demos/delta_recon
```

## Reproduce

```bash
python -m ntp.rollout --ckpt <checkpoint> --data <eval.h5> \
    --memory evomem --lag 25 --episode <i> --record demos/id/<task>_<outcome>.mp4
```

See `demos/provenance.json` for the exact flags per file and `docs/training_and_eval.md` for the rollout protocol.
