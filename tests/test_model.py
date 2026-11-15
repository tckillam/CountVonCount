import torch

from ntp.model import (END, INSIDE, NTP, OUTSIDE, START, FeatureEncoder, NTPConfig,
                       ObjectStateEncoder, decode_scope, scope_labels)
from ntp.programs import block_stacking_programs

P = block_stacking_programs(["a", "b", "c"])


def make(enc=None, **kw):
    torch.manual_seed(0)
    return NTP(NTPConfig(len(P), P.arg_heads(), **kw), enc or ObjectStateEncoder(3, 3, 4))


def test_output_shapes():
    m = make()
    B, T, Fd = 5, 7, 13
    out = m(torch.zeros(B, dtype=torch.long), torch.randn(B, T, Fd), torch.ones(B, T, dtype=torch.bool),
            torch.randn(B, Fd))
    assert out["prog_logits"].shape == (B, len(P))
    assert out["eop_logit"].shape == (B,)
    assert out["scope_logits"].shape == (B, T, 4)
    assert out["arg_logits"]["obj"].shape == (B, 3) and out["arg_logits"]["mode"].shape == (B, 4)
    assert torch.allclose(out["spec_attention"].sum(1), torch.ones(B))


def test_padding_does_not_change_outputs():
    m = make().eval()
    spec, state, prog = torch.randn(1, 6, 13), torch.randn(1, 13), torch.tensor([1])
    a = m(prog, spec, torch.ones(1, 6, dtype=torch.bool), state)
    padded = torch.cat([spec, torch.randn(1, 4, 13) * 100], 1)
    mask = torch.tensor([[True] * 6 + [False] * 4])
    b = m(prog, padded, mask, state)
    for k in ("prog_logits", "eop_logit"):
        assert torch.allclose(a[k], b[k], atol=1e-5)
    assert torch.allclose(a["scope_logits"], b["scope_logits"][:, :6], atol=1e-5)


def test_feature_encoder_and_context():
    class Ctx(torch.nn.Module):
        out_dim = 8

        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(17 * 33, 8)

        def forward(self, x):
            return self.fc(x.flatten(1))

    m = NTP(NTPConfig(len(P), P.arg_heads()), FeatureEncoder(768), Ctx())
    out = m(torch.zeros(2, dtype=torch.long), torch.randn(2, 4, 768), torch.ones(2, 4, dtype=torch.bool),
            torch.randn(2, 768), torch.randn(2, 17, 33))
    out["prog_logits"].sum().backward()
    assert m.context_encoder.fc.weight.grad is not None


def test_scope_labels_and_decoding():
    y = scope_labels(6, 1, 4)
    assert y.tolist() == [OUTSIDE, START, INSIDE, INSIDE, END, OUTSIDE]
    assert scope_labels(3, 2, 2).tolist() == [OUTSIDE, OUTSIDE, START]
    logits = torch.nn.functional.one_hot(y, 4).float() * 10
    assert decode_scope(logits, 6) == (1, 4)
    # End before Start is never decoded
    bad = torch.zeros(5, 4)
    bad[3, START], bad[1, END] = 10, 10
    st, ed = decode_scope(bad, 5)
    assert st == 3 and ed >= st
