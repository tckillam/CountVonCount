import numpy as np
import torch

from ntp.data import subsample_index
from ntp.executor import NTPExecutor
from ntp.memory import ApiCallCounter
from ntp.model import NTP, NTPConfig, ObjectStateEncoder
from tests.toy_world import ToyBlocks


class CountCtx(torch.nn.Module):
    out_dim = 3

    def forward(self, x):
        return x


def test_untrained_model_respects_budgets(toy):
    _, _, names, P = toy
    torch.manual_seed(0)
    m = NTP(NTPConfig(len(P), P.arg_heads()), ObjectStateEncoder(len(names), 3, 4), CountCtx())
    mem = ApiCallCounter(["move_to", "grip", "release"])
    w = ToyBlocks(len(names), np.random.default_rng(0))
    w.expert([("cube_1", "cube_0")])
    demo = np.stack(w.frames)[subsample_index(len(w.frames), 2)]
    w.reset()
    res = NTPExecutor(m, P, memory=mem, max_steps_per_call=5, max_api_calls=20).run(w, demo)
    assert res.aborted is not None                      # random weights never finish cleanly
    assert len(res.api_calls) <= 20
    assert mem.read().sum() == len(res.api_calls)       # memory saw every API call
    assert all(s.program != P.root or s.depth == 0 for s in res.trace)
    assert all(s.output != P.root for s in res.trace)   # root is never re-entered


def test_arg_mask_blocks_masked_objects(toy):
    _, _, names, P = toy
    torch.manual_seed(0)
    m = NTP(NTPConfig(len(P), P.arg_heads()), ObjectStateEncoder(len(names), 3, 4))
    w = ToyBlocks(len(names), np.random.default_rng(0))
    w.expert([("cube_1", "cube_0")])
    demo = np.stack(w.frames)[subsample_index(len(w.frames), 2)]
    w.reset()
    allowed = names[-1]
    w.arg_mask = lambda head, choices: np.array([c == allowed for c in choices]) if head == "obj" else None
    res = NTPExecutor(m, P, max_steps_per_call=5, max_api_calls=20).run(w, demo)
    objs = [a["obj"] for api, a in res.api_calls if api == "move_to"]
    assert objs and set(objs) == {allowed}
