# CountVonCount

**CountVonCount (CVC)** extends Neural Task Programming (NTP) with a state-evolution memory, so a policy can finish tasks whose next action depends on what happened earlier in the episode. The motivating case is *counting*: press a button, lift a bowl, or shake pepper exactly *n* times, where the running count is never an observation.

NTP (`ntp/`) is a reactive hierarchical policy: given a task demonstration (the "spec") and the current object states, an interpreter emits `(program, object, mode)` calls until the root program returns. When identical states demand different actions — the same press repeated — it cannot tell how many have happened and loops. CVC adds a **33-slot memory** (`ntp/evomem.py`) to the same core network:

- a cover of the current state plus rolling state rows at a fixed lag;
- rolling **delta tokens** and five per-API-call "album" delta pairs, encoded from frame differences by frozen DINOv3 + DeltaTok (768-d per pair);
- a 16-entry program history.

The memory is projected into a context vector the NTP core consumes. Training reads cached delta tokens (pixel-free); evaluation computes them live from the rollout camera. Recipe-v2 training uses context/history dropout 0.15, gradient clipping and best-validation checkpointing.

## Headline results

Latest recipe-v2 models, `.best` checkpoints, `pair=self`, closed-loop task success (r1 / r2):

| Task | NTP | CVC |
|---|---|---|
| Button | 40 / 40% | **100 / 100%** |
| Bowl | 58 / 68% | **86 / 100%** |
| Pepper | 50 / 92% | 56 / 72% |
| Stacking | 96% | 90 / 86% |
| Sorting | 84% | 76 / 86% |
| Cleanup | 100% | 100 / 100% |

CVC wins decisively on In-Distribution (ID) counting (button n=3: 30/30 vs NTP 0/30) and is statistically equivalent on stacking/sorting to NTP; unseen-count out-of-distribution (OOD) remains a ceiling for both. Full tables, OOD results and the ablation study: [`results/latest_results.md`](results/latest_results.md). Rollout videos: [`demos/`](demos/README.md).

## Published artifacts

| | Hugging Face |
|---|---|
| CVC datasets — 200/50/10 counting sets + NTP-kind 1:1 sets | [`CSC2626/cvc`](https://huggingface.co/datasets/CSC2626/cvc) |
| Baseline NTP datasets — 6 stack/sort/cleanup train+test sets; counting and spec sets archived under `history/907bc86/` | [`CSC2626/ntp`](https://huggingface.co/datasets/CSC2626/ntp) |
| CVC checkpoints — 12 recipe-v2 models (2 seeds × 6 tasks), 12 single-component ablation models under `latest/memory_component_ablation/`; wave-1 archived under `checkpoints/history/401c484/` | [`CSC2626/cvc`](https://huggingface.co/CSC2626/cvc) |
| Baseline NTP checkpoints | [`CSC2626/ntp`](https://huggingface.co/CSC2626/ntp) |

## Setup

Python 3.10–3.13 (MuJoCo 3.2.7 has no wheels for newer Pythons), `uv sync`. Headless Linux needs `MUJOCO_GL=egl`; Windows/macOS use a desktop OpenGL session. DINOv3 is gated, you have to request permission on hugging face. For offline runs (token cached in `hf_cache/token`):

```bash
unset HF_TOKEN
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=$PWD/hf_cache
```

## Browse a dataset

Download any `.h5` from the dataset repos above.
Counting `.h5` files come from `CSC2626/cvc`; `CSC2626/ntp` keeps the six stack/sort/cleanup train and test sets, with older counting and spec sets under `history/907bc86/`.

```bash
python tools/browse_episode.py button_train.h5                      # list episodes
python tools/browse_episode.py button_train.h5 --ep ep_00000 --events   # program call tree
python tools/browse_episode.py button_train.h5 --step 403          # one timestep's arrays
python tools/browse_episode.py button_val50.h5 --ep ep_00003 --play --delay 0.05 #one episode arrays played back with 0.05 delay between timesteps (would sync up with mp4 frame rate to see side by side)
python tools/browse_episode.py button_train.h5 --frames 0 200 403   # save PNGs to browse/
```

The published `cvc_v1` files are image-free (states + embedded delta tokens); `--frames` needs an image-bearing trace, which `datasets/collect_memory.py --images` or `collect_ntp.py` can write. To get an mp4 of a *policy* rollout, use `ntp.rollout --record` below (see `demos/`).

## Roll out a trained policy

Checkpoints store their lag and memory in `extra`, so `--memory` / `--lag` are optional.

```bash
# CVC (memory) — counting, lag 25
python -m ntp.rollout --ckpt checkpoints/button_cvc_r1.pt \
    --data button_val.h5 --out eval.json

# NTP baseline (no memory) — CSC2626/ntp publishes checkpoints/button_r1.pt
python -m ntp.rollout --ckpt checkpoints/button_r1.pt \
    --data button_val.h5 --memory none --out eval.json

# one episode, recorded
python -m ntp.rollout --ckpt checkpoints/button_cvc_r1.pt \
    --data button_val.h5 --episode 0 --record demo.mp4 --out demo.json

# eval under random forces (paper §VII-A)
python -m ntp.rollout --ckpt checkpoints/stack_cvc_r1.pt \
    --data stack_test.h5 --adversarial-p 0.25 --out adv.json
```

Success is `env._check_success()` on the replayed scene; `--out` writes per-episode results plus a summary. `--pair task` uses another demo of the same task as the spec; `--replay` runs the expert's own calls as an adapter check.

## Train

```bash
python -m ntp.train --data button_train.h5 --val-data button_val.h5 \
    --epochs 100 --memory evomem --lag 25 \
    --delta-cache button_train.h5,button_val.h5 \
    --context-dropout 0.15 --history-dropout 0.15 --clip-grad 1.0 \
    --out checkpoints/button_cvc.pt
```

`--memory none` trains the baseline NTP. `cvc_v1` files are their own delta-token source (pixel-free); fixed lags are counting 25 and NTP-kind 15 — no re-probing.

## Tests

```bash
uv run pytest -m "not slow"
```

Runs the fast unit/integration suite; `-m slow` selects the two end-to-end tests (model training and a full MuJoCo replay) instead.

## Layout

| Path | Contents |
|---|---|
| `ntp/` | NTP core, `evomem.py` memory, executor, `train.py`, `rollout.py`, delta-token cache |
| `datasets/` | robosuite/MuJoCo envs and expert collectors for the six tasks |
| `tools/` | dataset builders, delta-token caches, eval/diagnosis orchestrators, `browse_episode.py` |
| `docs/` | architecture, datasets, training/eval protocol, ablation plan |
| `results/` | `latest/` (current outputs) + `history/<commit>/` (archived generations) |
| `demos/` | closed-loop rollout mp4s |

Details: [`docs/ntp_and_cvc_architecture.md`](docs/ntp_and_cvc_architecture.md),
[`docs/datasets.md`](docs/datasets.md), [`docs/training_and_eval.md`](docs/training_and_eval.md),
[`docs/ablation_plan.md`](docs/ablation_plan.md).
