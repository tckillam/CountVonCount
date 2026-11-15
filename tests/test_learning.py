"""End-to-end: NTP learns the toy block world and completes tasks by itself.

Slow: ~1.5 min on a GPU, considerably longer on CPU. Run with `uv run pytest -m slow`.
"""
import numpy as np
import pytest
import torch

from ntp.data import NTPDataset, build_samples, subsample_index
from ntp.executor import NTPExecutor
from ntp.model import NTP, NTPConfig, ObjectStateEncoder
from ntp.programs import block_stacking_programs
from ntp.train import TrainConfig, evaluate, load_checkpoint, save_checkpoint, train
from tests.toy_world import ToyBlocks, make_dataset, random_task


@pytest.mark.slow
def test_ntp_learns_toy_stacking(tmp_path):
    tasks, eps, names = make_dataset(n_tasks=80, demos_per_task=8, seed=0)
    P = block_stacking_programs(names)
    ds = NTPDataset(eps, build_samples(eps, P, spec_stride=2, pair="task"), P, spec_stride=2)
    torch.manual_seed(0)
    m = NTP(NTPConfig(len(P), P.arg_heads()), ObjectStateEncoder(len(names), 3, 4))
    cfg = TrainConfig(epochs=30, log_every=1000)
    train(m, P, ds, cfg, log=None)
    metrics = evaluate(m, P, ds, cfg)
    assert metrics["acc/prog"] > 0.99 and metrics["acc/eop"] > 0.99 and metrics["acc/scope"] > 0.95

    path = str(tmp_path / "ntp.pt")
    save_checkpoint(path, m.cpu(), P)
    m2, P2, _ = load_checkpoint(path)
    assert P2.programs == P.programs

    rng = np.random.default_rng(123)
    w, ex = ToyBlocks(len(names), rng), NTPExecutor(m2, P2)
    ok = 0
    for _ in range(50):
        spec = random_task(w.names, rng)
        w.reset()
        w.expert(spec)
        demo = np.stack(w.frames)[subsample_index(len(w.frames), 2)]
        w.reset()                      # new random layout: the demo is from a different scene
        res = ex.run(w, demo)
        ok += res.aborted is None and w.success(spec)
    assert ok / 50 >= 0.8
