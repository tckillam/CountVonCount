"""Delta-token cache (todo item 5): loads the HDF5 written by tools/compute_delta_tokens.py and
feeds the memory's `token_fn`, so replays use cached DeltaTok tokens instead of running the
frozen DINOv3+DeltaTok encoders — and training never touches the raw image streams."""
import h5py
import numpy as np


class DeltaTokenCache:
    """Per-episode token lookup. Canonical episode order is the cache's `keys` dataset
    (sorted files x sorted episode names), which mirrors `load_h5_episodes(dir)` in ntp/data.py.

    `cache.token_fn(ei)` returns a `(u, v) -> (768,) f32 | None` callable for episode `ei`;
    None = pair not in the cache -> the memory leaves that delta row invalid (same semantics as
    a missing frame). Only one episode's pairs are held in RAM at a time (~0.5 MB)."""

    def __init__(self, path: str, lag: int = 15):
        self.f = h5py.File(path, "r")
        if str(self.f.attrs.get("format", "")) != "delta_tokens_v1":
            raise ValueError(f"{path}: not a delta_tokens_v1 cache")
        self.lag = lag
        self.keys = [k.decode() if isinstance(k, bytes) else str(k) for k in self.f["keys"][()]]
        self._pairs: dict[tuple[int, int], np.ndarray] = {}
        self._ei = -1
        self.misses = 0

    def __len__(self) -> int:
        return len(self.keys)

    def has_lag(self, lag: int) -> bool:
        g = self.f[self.keys[0]]
        return f"pairs_l{lag}" in g

    def token_fn(self, ei: int):
        def fn(u: int, v: int):
            if ei != self._ei:                       # (re)load this episode's pair table
                g = self.f[self.keys[ei]]
                pairs = g[f"pairs_l{self.lag}"][()]
                tokens = g[f"tokens_l{self.lag}"][()]
                self._pairs = {(int(u), int(v)): t for (u, v), t in zip(pairs, tokens)}
                self._ei = ei
            tok = self._pairs.get((int(u), int(v)))
            if tok is None:
                self.misses += 1
            return tok
        return fn

    def close(self) -> None:
        self.f.close()
