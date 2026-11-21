"""Memory hook for the core network (extension point for EvoMem-style memory; plain NTP uses NullMemory).

The split is deliberate:

* A `Memory` is a *non-learned* buffer that watches the episode and exposes its contents as a
  fixed-shape float array (`read()`). Frozen encoders (DINOv3, DeltaTok) belong inside it.
* A learned `context_encoder` (an nn.Module with `.out_dim`) passed to `NTP` maps `read()` to
  the vector concatenated into the core network's first layer. `ntp.evomem.SlotProjection` is
  the CountVonCount implementation; the state-evolution buffer it reads is
  `ntp.evomem.StateEvolutionMemory`.

The *same* Memory protocol is driven in two places, so training replay and online inference
see identical memory states:

* `reset(first_state, first_frame)` once per episode (the initial observation).
* `step(state, frame)` once per control step, with the object positions observed at it and
  (optionally) the image frame the delta tokens are computed from.
* `update_call(program, args, ok, is_primitive)` once per program call — primitive *or*
  non-primitive — when the call returns; `ok` is its success flag.
* `read()` at every decision point.

`ntp.data` replays expert traces through it (one step per logged timestep, one update per
event); `ntp.executor` drives it online (steps replayed from what `RobotAPI.call` reports,
one update per executed call).
"""
from __future__ import annotations

from typing import Any, Protocol

import numpy as np


class Memory(Protocol):
    """Interface a memory must implement."""

    #: shape of the array returned by `read()`; must be fixed for the whole episode
    shape: tuple[int, ...]

    def reset(self, first_state: np.ndarray | None = None,
              first_frame: np.ndarray | None = None) -> None:
        """Start a new episode. `first_state` is the initial observation (EvoMem's "cover")."""

    def step(self, state: np.ndarray | None = None,
             frame: np.ndarray | None = None) -> None:
        """One control step: the state (object positions) and frame (image) observed at it."""

    def update_call(self, program: str, args: dict[str, Any] | None = None, ok: bool = True,
                    is_primitive: bool = False) -> None:
        """A program call returned: `program` with its `args`, its `ok` success flag, and
        whether it was a primitive API call (only primitives grow a keyframe album)."""

    def read(self) -> np.ndarray:
        """Current memory contents, shape `self.shape`, float32."""


class NullMemory:
    """Plain NTP: reactive core, nothing remembered."""

    shape: tuple[int, ...] = (0,)

    def reset(self, first_state: np.ndarray | None = None,
              first_frame: np.ndarray | None = None) -> None:
        pass

    def step(self, state: np.ndarray | None = None,
             frame: np.ndarray | None = None) -> None:
        pass

    def update_call(self, program: str, args: dict[str, Any] | None = None, ok: bool = True,
                    is_primitive: bool = False) -> None:
        pass

    def read(self) -> np.ndarray:
        return np.zeros(self.shape, dtype=np.float32)


class ApiCallCounter:
    """Tiny example memory: counts how many times each API has been *called* this episode.

    Not part of NTP: it exists to exercise the hook end-to-end in tests, and as a template
    for real memories (see `ntp.evomem.StateEvolutionMemory`).
    """

    def __init__(self, api_names: list[str]):
        self.api_names = list(api_names)
        self.shape = (len(self.api_names),)
        self._counts = np.zeros(self.shape, np.float32)

    def reset(self, first_state: np.ndarray | None = None,
              first_frame: np.ndarray | None = None) -> None:
        self._counts[:] = 0

    def step(self, state: np.ndarray | None = None,
             frame: np.ndarray | None = None) -> None:
        pass

    def update_call(self, program: str, args: dict[str, Any] | None = None, ok: bool = True,
                    is_primitive: bool = False) -> None:
        if is_primitive:
            self._counts[self.api_names.index(program)] += 1

    def read(self) -> np.ndarray:
        return self._counts.copy()