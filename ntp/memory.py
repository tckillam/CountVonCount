"""Memory hook for the core network (extension point for EvoMem-VLA; plain NTP uses NullMemory).

The split is deliberate:

* A `Memory` is a *non-learned* buffer that watches the episode and exposes raw slots as a numpy
  array of fixed shape (e.g. EvoMem's 17 x (768 + 1) frame / delta-token slots with a valid bit).
  Frozen encoders (DINOv3, DeltaTok) belong inside it.
* A learned `context_encoder` (an nn.Module with `.out_dim`) passed to `NTP` maps those raw slots to
  a vector that is concatenated into the core network (proposal Fig. 1 "Slot projection").

The *same* Memory class is driven in two places, so train and test see identical memory states:

* `ntp.data` replays every expert trace through it, snapshotting `read()` at each training step.
* `ntp.executor` drives it online, calling `update()` after every robot API call.
"""
from __future__ import annotations

from typing import Any, Protocol

import numpy as np


class Memory(Protocol):
    """Interface a memory must implement."""

    #: shape of the array returned by `read()`; must be fixed for the whole episode
    shape: tuple[int, ...]

    def reset(self, first_frame: np.ndarray) -> None:
        """Start a new episode. `first_frame` is the initial observation (EvoMem's "cover")."""

    def update(self, frames: np.ndarray, api: str, args: dict[str, Any]) -> None:
        """Called after each robot API call.

        frames: (k, D) every memory frame observed while the call ran, chronological; the last one
                is the state right after the call. k >= 1.
        api, args: the primitive that was executed (its "keyframe" in EvoMem terms).
        """

    def read(self) -> np.ndarray:
        """Current memory contents, shape `self.shape`, float32."""


class NullMemory:
    """Plain NTP: reactive core, nothing remembered."""

    shape: tuple[int, ...] = (0,)

    def reset(self, first_frame: np.ndarray) -> None:
        pass

    def update(self, frames: np.ndarray, api: str, args: dict[str, Any]) -> None:
        pass

    def read(self) -> np.ndarray:
        return np.zeros(self.shape, dtype=np.float32)


class ApiCallCounter:
    """Tiny example memory: counts how many times each API has been called this episode.

    Not part of NTP: it exists to exercise the hook end-to-end in tests, and as a template.
    """

    def __init__(self, api_names: list[str]):
        self.api_names = list(api_names)
        self.shape = (len(self.api_names),)
        self._counts = np.zeros(self.shape, np.float32)

    def reset(self, first_frame: np.ndarray) -> None:
        self._counts[:] = 0

    def update(self, frames: np.ndarray, api: str, args: dict[str, Any]) -> None:
        self._counts[self.api_names.index(api)] += 1

    def read(self) -> np.ndarray:
        return self._counts.copy()
