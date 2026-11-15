"""Neural Task Programming network (Xu et al., ICRA 2018).

Follows the authors' implementation diagram (github.com/StanfordVL/ntp/implementation.pdf):

    Observation Encoder      frame -> 128            (weights shared by every use below)
    Task Spec. Interpreter   [enc(spec_t); enc(state)] -FC128-> concat prog -FC128->  (B, T, 128)
    Task Spec. Encoder       attention pooling over T                                 (B, 128)
    Task Spec. Selection     temporal conv (k=3) -FC128-> {Start, End, Inside, Outside} per frame
    Core Network             [enc(state); spec_emb; ctx] -FC128-> concat prog -FC128->
                                 program key, EOP logit, API argument heads

A "frame" is one flat feature vector per timestep. The task spec (demonstration) is a sequence of
frames; the current state is a single frame. Both go through the same observation encoder.

`ctx` is an optional extra input to the core network. Plain NTP leaves it empty. It is the hook
for EvoMem-style memory: a (frozen) memory produces raw slots, a learnable `context_encoder`
projects them, and the projection is concatenated into the core network's first layer.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from .programs import ArgSpec

# Scoping labels for Task Specification Selection
START, END, INSIDE, OUTSIDE = 0, 1, 2, 3
N_SCOPE_LABELS = 4


# ------------------------------------------------------------------------------------------------
# Observation encoders: (..., frame_dim) -> (..., hidden)
# ------------------------------------------------------------------------------------------------

class ObjectStateEncoder(nn.Module):
    """Object-state encoder from the implementation diagram.

    A frame is [obj_0 (obj_dim), ..., obj_{N-1} (obj_dim), robot (robot_dim)] flattened.
    Each object goes through its own FC(hidden); the results are concatenated (with the robot
    features, if any) and passed through one more FC(hidden).
    `shared_object_fc=True` shares the per-object FC weights instead (permutation-friendlier).
    """

    def __init__(self, n_objects: int, obj_dim: int = 3, robot_dim: int = 0, hidden: int = 128,
                 shared_object_fc: bool = False):
        super().__init__()
        self.init_kwargs = dict(n_objects=n_objects, obj_dim=obj_dim, robot_dim=robot_dim,
                                hidden=hidden, shared_object_fc=shared_object_fc)
        self.n_objects, self.obj_dim, self.robot_dim = n_objects, obj_dim, robot_dim
        self.frame_dim = n_objects * obj_dim + robot_dim
        self.out_dim = hidden
        n_w = 1 if shared_object_fc else n_objects
        bound = 1 / obj_dim ** 0.5                          # same init as nn.Linear(obj_dim, hidden)
        self.obj_w = nn.Parameter(torch.empty(n_w, obj_dim, hidden).uniform_(-bound, bound))
        self.obj_b = nn.Parameter(torch.empty(n_w, hidden).uniform_(-bound, bound))
        self.fuse = nn.Linear(n_objects * hidden + robot_dim, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lead = x.shape[:-1]
        objs = x[..., : self.n_objects * self.obj_dim].reshape(*lead, self.n_objects, self.obj_dim)
        h = F.relu(torch.einsum("...nd,ndh->...nh", objs, self.obj_w.expand(self.n_objects, -1, -1))
                   + self.obj_b)
        h = h.reshape(*lead, -1)
        if self.robot_dim:
            h = torch.cat([h, x[..., self.n_objects * self.obj_dim:]], dim=-1)
        return F.relu(self.fuse(h))


class FeatureEncoder(nn.Module):
    """Projection for precomputed visual features (e.g. pooled DINOv3 ViT-B tokens, proposal Fig. 1
    "Obs. projection"). The paper's E2E variant used a 7-layer VGG on 64x64 RGB; with a frozen
    foundation-model encoder only this projection is trained."""

    def __init__(self, frame_dim: int, hidden: int = 128, n_layers: int = 2):
        super().__init__()
        self.init_kwargs = dict(frame_dim=frame_dim, hidden=hidden, n_layers=n_layers)
        self.frame_dim, self.out_dim = frame_dim, hidden
        layers, d = [], frame_dim
        for _ in range(n_layers):
            layers += [nn.Linear(d, hidden), nn.ReLU()]
            d = hidden
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ------------------------------------------------------------------------------------------------
# NTP modules
# ------------------------------------------------------------------------------------------------

class TaskSpecInterpreter(nn.Module):
    """Per-frame encoding of the task spec, conditioned on current state and current program."""

    def __init__(self, enc_dim: int, prog_dim: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(2 * enc_dim, hidden)
        self.fc2 = nn.Linear(hidden + prog_dim, hidden)

    def forward(self, spec_enc, state_enc, prog_emb):
        T = spec_enc.shape[1]
        h = F.relu(self.fc1(torch.cat([spec_enc, state_enc[:, None].expand(-1, T, -1)], -1)))
        return F.relu(self.fc2(torch.cat([h, prog_emb[:, None].expand(-1, T, -1)], -1)))


class TaskSpecEncoder(nn.Module):
    """Single attention pooling step: weighted sum of TSI outputs over (valid) timesteps."""

    def __init__(self, hidden: int):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, tsi_out, mask):
        logits = self.score(tsi_out).squeeze(-1).masked_fill(~mask, float("-inf"))
        w = torch.softmax(logits, dim=-1)
        return torch.einsum("bt,bth->bh", w, tsi_out), w


class TaskSpecSelection(nn.Module):
    """Temporal conv (kernel 3) -> FC -> 4 scoping labels per frame."""

    def __init__(self, hidden: int, kernel: int = 3):
        super().__init__()
        self.conv = nn.Conv1d(hidden, hidden, kernel, padding=kernel // 2)
        self.fc = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, N_SCOPE_LABELS)

    def forward(self, tsi_out, mask):
        x = tsi_out * mask[..., None]                       # zero padding so it can't leak in
        h = F.relu(self.conv(x.transpose(1, 2)).transpose(1, 2))
        return self.out(F.relu(self.fc(h)))                 # (B, T, 4)


class CoreNetwork(nn.Module):
    """Reactive (memory-less) core: picks the next program, its args, and end-of-program."""

    def __init__(self, enc_dim: int, prog_dim: int, hidden: int, key_dim: int, context_dim: int,
                 arg_heads: dict[str, ArgSpec]):
        super().__init__()
        self.fc1 = nn.Linear(enc_dim + hidden + context_dim, hidden)
        self.fc2 = nn.Linear(hidden + prog_dim, hidden)
        self.key = nn.Linear(hidden, key_dim)
        self.eop = nn.Linear(hidden, 1)
        self.args = nn.ModuleDict({n: nn.Linear(hidden, a.out_dim) for n, a in arg_heads.items()})

    def forward(self, state_enc, spec_emb, prog_emb, ctx=None):
        x = [state_enc, spec_emb] + ([ctx] if ctx is not None else [])
        h = F.relu(self.fc1(torch.cat(x, -1)))
        h = F.relu(self.fc2(torch.cat([h, prog_emb], -1)))
        return self.key(h), self.eop(h).squeeze(-1), {n: m(h) for n, m in self.args.items()}


@dataclass
class NTPConfig:
    n_programs: int
    arg_heads: dict[str, ArgSpec] = field(default_factory=dict)
    hidden: int = 128
    prog_dim: int = 128
    key_dim: int = 32
    conv_kernel: int = 3

    def to_dict(self):
        d = asdict(self)
        d["arg_heads"] = {k: asdict(v) for k, v in self.arg_heads.items()}
        return d

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        d["arg_heads"] = {k: ArgSpec(**{**v, "choices": tuple(v["choices"])})
                          for k, v in d["arg_heads"].items()}
        return cls(**d)


class NTP(nn.Module):
    """One NTP step: (program, task spec, state[, context]) -> next program / EOP / args / scope.

    The recursion (call stack) lives in `ntp.executor`, not here: this module is a pure batched
    function so that training is just supervised learning on trace steps.
    """

    def __init__(self, cfg: NTPConfig, obs_encoder: nn.Module, context_encoder: nn.Module | None = None):
        super().__init__()
        self.cfg = cfg
        self.obs_encoder = obs_encoder
        self.context_encoder = context_encoder
        enc_dim = obs_encoder.out_dim
        ctx_dim = context_encoder.out_dim if context_encoder is not None else 0

        # Key-value program memory [M_key; M_prog]: randomly initialised, learned
        self.prog_key = nn.Parameter(torch.randn(cfg.n_programs, cfg.key_dim) / cfg.key_dim ** 0.5)
        self.prog_emb = nn.Embedding(cfg.n_programs, cfg.prog_dim)

        self.tsi = TaskSpecInterpreter(enc_dim, cfg.prog_dim, cfg.hidden)
        self.tse = TaskSpecEncoder(cfg.hidden)
        self.select = TaskSpecSelection(cfg.hidden, cfg.conv_kernel)
        self.core = CoreNetwork(enc_dim, cfg.prog_dim, cfg.hidden, cfg.key_dim, ctx_dim, cfg.arg_heads)

        # Per-dimension input normalisation, fit on training frames (saved with the weights)
        frame_dim = getattr(obs_encoder, "frame_dim", None)
        self.register_buffer("frame_mean", torch.zeros(frame_dim or 1))
        self.register_buffer("frame_std", torch.ones(frame_dim or 1))

    def set_normalization(self, frames: torch.Tensor, min_std: float = 1e-2):
        """Fit input normalisation on (N, frame_dim) training frames."""
        frames = frames.reshape(-1, frames.shape[-1]).float()
        self.frame_mean = frames.mean(0).to(self.frame_mean.device)
        self.frame_std = frames.std(0).clamp(min=min_std).to(self.frame_std.device)

    def encode_frames(self, x: torch.Tensor) -> torch.Tensor:
        return self.obs_encoder((x - self.frame_mean) / self.frame_std)

    def forward(self, program: torch.Tensor, spec: torch.Tensor, spec_mask: torch.Tensor,
                state: torch.Tensor, context: torch.Tensor | None = None) -> dict:
        """
        program:   (B,)            current (input) program id
        spec:      (B, T, frame)   task spec window for this program, right-padded
        spec_mask: (B, T) bool     True on valid frames
        state:     (B, frame)      current observation
        context:   (B, ...)        raw memory slots, only if a context_encoder is set
        """
        p = self.prog_emb(program)
        s = self.encode_frames(state)
        seq = self.encode_frames(spec)
        tsi = self.tsi(seq, s, p)
        spec_emb, attn = self.tse(tsi, spec_mask)
        ctx = None
        if self.context_encoder is not None:
            if context is None:
                raise ValueError("model has a context_encoder but no context was given")
            ctx = self.context_encoder(context)
        key, eop, args = self.core(s, spec_emb, p, ctx)
        return {
            "prog_logits": key @ self.prog_key.T,           # content-based addressing
            "eop_logit": eop,
            "arg_logits": args,
            "scope_logits": self.select(tsi, spec_mask),
            "spec_attention": attn,
        }


# ------------------------------------------------------------------------------------------------
# Scoping labels <-> windows
# ------------------------------------------------------------------------------------------------

def scope_labels(length: int, start: int, end: int) -> torch.Tensor:
    """Per-frame labels for sub-window [start, end] (inclusive) of a spec of `length` frames."""
    if not 0 <= start <= end < length:
        raise ValueError(f"bad window [{start}, {end}] for length {length}")
    y = torch.full((length,), OUTSIDE, dtype=torch.long)
    y[start + 1:end] = INSIDE
    y[end] = END
    y[start] = START          # a 1-frame window is labelled Start
    return y


def decode_scope(scope_logits: torch.Tensor, length: int) -> tuple[int, int]:
    """Paper's decoder: start = argmax P(Start), end = argmax P(End), with end >= start enforced."""
    pr = torch.softmax(scope_logits[:length], dim=-1)
    st = int(pr[:, START].argmax())
    ed = st + int(pr[st:, END].argmax())
    return st, ed
