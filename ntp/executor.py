"""NTP inference: Algorithm 1 of the paper, i.e. the recursive call-stack interpreter.

    function RUN(i, psi)
        while r < alpha:
            k, r <- f_CN(c, p, s);  psi2 <- f_TSI(psi, p, s)
            i2 <- argmax_j M_key[j] . k
            if i2 is primitive: RUN_API(i2, decoded args)
            else:               RUN(i2, psi2)

The simulator is abstracted behind `RobotAPI`; the MuJoCo environment just has to implement it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import torch

from .memory import Memory, NullMemory
from .model import NTP, decode_scope
from .programs import ProgramSet


class RobotAPI(Protocol):
    def observe(self) -> np.ndarray:
        """Current observation frame (same layout as the training frames)."""

    def state(self) -> np.ndarray:
        """Optional but required by memory: current raw object positions (N, 3)."""

    def call(self, api: str, args: dict[str, Any]) -> "CallResult | np.ndarray | None":
        """Execute one primitive. A `CallResult` reports the per-step states / image frames
        observed while it ran (used to drive the memory) and its success flag; an ndarray is
        accepted as `CallResult(frames=...)` for compatibility, and None means "no frames"
        (the executor then reads `memory_frame()` after the call).

    Optional: `arg_mask(head, choices) -> bool array | None`, the choices of a categorical argument head that
    are valid right now (e.g. objects present in the scene). Masked-out choices are never selected."""


@dataclass
class CallResult:
    """What `RobotAPI.call` reports about one primitive call."""

    frames: np.ndarray | None = None    # (k, H, W, 3) per-step images seen during the call
    states: np.ndarray | None = None    # (k, N, 3) per-step object positions seen during it
    ok: bool = True                     # whether the primitive reached its goal


@dataclass
class TraceStep:
    depth: int
    program: str
    window: tuple[int, int]
    output: str
    eop: float
    args: dict[str, Any] | None = None
    child_window: tuple[int, int] | None = None


@dataclass
class ExecutionResult:
    trace: list[TraceStep] = field(default_factory=list)
    api_calls: list[tuple[str, dict]] = field(default_factory=list)
    aborted: str | None = None      # reason, if a budget was exhausted


class _Abort(Exception):
    pass


class NTPExecutor:
    def __init__(self, model: NTP, programs: ProgramSet, memory: Memory | None = None,
                 eop_threshold: float = 0.5, max_depth: int = 8, max_steps_per_call: int = 50,
                 max_api_calls: int = 500, device: str | torch.device = "cpu"):
        self.model = model.eval().to(device)
        self.programs = programs
        self.memory = memory or NullMemory()
        self.alpha = eop_threshold
        self.max_depth, self.max_steps, self.max_api = max_depth, max_steps_per_call, max_api_calls
        self.device = device
        # The root is only ever entered from outside, never called by the network
        self._forbidden = torch.zeros(len(programs), dtype=torch.bool)
        self._forbidden[programs.root_id] = True

    @torch.no_grad()
    def run(self, robot: RobotAPI, spec: np.ndarray, program: str | None = None) -> ExecutionResult:
        """Execute `program` (default: the root) on `robot`, given demo frames `spec` (T, F).

        `spec` must already be subsampled with the same stride used in training.
        """
        self.robot, self.result = robot, ExecutionResult()
        self.spec = torch.as_tensor(np.asarray(spec, np.float32), device=self.device)
        self.memory.reset(self._robot_state(), self._memory_frame())
        try:
            self._run(self.programs.id(program or self.programs.root), (0, len(spec) - 1), 0)
        except _Abort as e:
            self.result.aborted = str(e)
        else:
            # the root call returns too (its entry closes the program history, like the trace)
            self.memory.update_call(self.programs.name(self.programs.root_id), {}, True, False)
        return self.result

    # --------------------------------------------------------------------------------------------
    def _robot_state(self) -> np.ndarray | None:
        fn = getattr(self.robot, "state", None)
        return np.asarray(fn(), np.float32) if fn else None

    def _memory_frame(self) -> np.ndarray:
        fn = getattr(self.robot, "memory_frame", None)
        return np.asarray(fn() if fn else self.robot.observe(), np.float32)

    def _step(self, pid: int, window: tuple[int, int]) -> dict:
        a, b = window
        spec = self.spec[a:b + 1][None]
        out = self.model(
            program=torch.tensor([pid], device=self.device),
            spec=spec, spec_mask=torch.ones(spec.shape[:2], dtype=torch.bool, device=self.device),
            state=torch.as_tensor(self.robot.observe(), dtype=torch.float32, device=self.device)[None],
            context=torch.as_tensor(self.memory.read(), device=self.device)[None]
            if self.model.context_encoder is not None else None)
        return {k: (v[0] if torch.is_tensor(v) else {n: t[0] for n, t in v.items()})
                for k, v in out.items()}

    def _masked(self, head: str, logits: torch.Tensor) -> torch.Tensor:
        fn = getattr(self.robot, "arg_mask", None)
        mask = fn(head, self.programs.arg_heads()[head].choices) if fn else None
        if mask is None or not np.any(mask):
            return logits
        return logits.masked_fill(~torch.as_tensor(np.asarray(mask, bool), device=logits.device), -1e9)

    def _run(self, pid: int, window: tuple[int, int], depth: int):
        if depth > self.max_depth:
            raise _Abort(f"max depth {self.max_depth} exceeded")
        name = self.programs.name(pid)
        for _ in range(self.max_steps):
            out = self._step(pid, window)
            nxt = int(out["prog_logits"].masked_fill(self._forbidden.to(self.device), -1e9).argmax())
            eop = float(torch.sigmoid(out["eop_logit"]))
            step = TraceStep(depth, name, window, self.programs.name(nxt), eop)
            self.result.trace.append(step)

            if self.programs.is_primitive(nxt):
                heads = {n: (self._masked(n, l).argmax() if self.programs.arg_heads()[n].kind == "cat" else l.cpu())
                         for n, l in out["arg_logits"].items()}
                args = self.programs.decode_args(nxt, heads)
                step.args = args
                api = self.programs.name(nxt)
                if len(self.result.api_calls) >= self.max_api:
                    raise _Abort(f"max API calls {self.max_api} exceeded")
                res = self.robot.call(api, args)
                if isinstance(res, CallResult):
                    frames, cstates, ok = res.frames, res.states, res.ok
                    n_steps = 0 if cstates is None else len(cstates)
                    if cstates is None and frames is not None:
                        n_steps = len(frames)
                    if n_steps == 0:
                        # Zero-step call (CallResult adapters report it explicitly): its target was
                        # already satisfied, nothing moved. Mirror ntp.data.drop_noop_calls — it
                        # must not enter the memory stream (a memory step without a physical sim
                        # step desyncs the delta lag, and the history entry is one training never
                        # showed). Still counted against the budget. NOTE: the eop check below is
                        # skipped by the continue, so an adapter whose primitives return empty
                        # CallResults must not rely on EOP from those calls.
                        continue
                    self.result.api_calls.append((api, args))
                    if frames is None:
                        frames = self._memory_frame()[None]
                    frames = np.asarray(frames, np.float32)
                    cstates = np.asarray(cstates, np.float32)
                    paired = frames if frames.shape[0] == cstates.shape[0] else None
                    for i in range(cstates.shape[0]):
                        self.memory.step(cstates[i], paired[i] if paired is not None else None)
                else:
                    # legacy adapter (returns None or a bare frames array): the call ran; the
                    # executor falls back to memory_frame()/observe() for the memory stream and
                    # always counts the call. Never treated as zero-step.
                    frames = None if res is None else np.asarray(res, np.float32)
                    ok = True
                    self.result.api_calls.append((api, args))
                    if frames is None:
                        frames = self._memory_frame()[None]
                    for fr in np.asarray(frames, np.float32):
                        self.memory.step(None, fr)
                self.memory.update_call(api, args, ok=ok, is_primitive=True)
            else:
                st, ed = decode_scope(out["scope_logits"], window[1] - window[0] + 1)
                child = (window[0] + st, window[0] + ed)
                step.child_window = child
                self._run(nxt, child, depth + 1)
                # a returned subtree is one program-history entry (the executor has no
                # per-program success check; completing without aborting counts as ok)
                self.memory.update_call(self.programs.name(nxt), {}, True, False)

            if eop >= self.alpha:
                return
        raise _Abort(f"{name} did not return within {self.max_steps} steps")
