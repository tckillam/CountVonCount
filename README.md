# CountVonCount
 Extending NTP with EvoMem-VLA for Counting Tasks

## Neural Task Programming (`ntp/`)

From-scratch PyTorch implementation of NTP (Xu et al., ICRA 2018), trained on the expert traces
written by `datasets/collect.py`. Design, data format, training, inference and the EvoMem extension
point are documented in [`docs/ntp.md`](docs/ntp.md).

```bash
uv sync
uv run pytest -m "not slow"
uv run python -m ntp.train --data stack_train.h5 --out checkpoints/ntp.pt
```
