"""Delta-token cache (todo item 5): loads the HDF5 written by tools/compute_delta_tokens.py and
feeds the memory's `token_fn`, so replays use cached DeltaTok tokens instead of running the
frozen DINOv3+DeltaTok encoders — and training never touches the raw image streams."""
import h5py
import numpy as np


class DeltaTokenCache:
    """Per-episode token lookup.

    Episodes are identified by their `(task_id, seed)` pair (unique in the raw traces), not by
    index — so any subset of the traces can be loaded (train split, val split) and still hit
    the right cache group. Each cache group carries `task_id`/`seed` attrs (written by the
    generator, or backfilled from the traces by `backfill_from_traces`).

    `cache.token_fn(ep)` returns a `(u, v) -> (768,) f32 | None` callable for that episode;
    None = pair not in the cache -> the memory leaves that delta row invalid (same semantics as
    a missing frame). Only one episode's pairs are held in RAM at a time (~0.5 MB)."""

    def __init__(self, path: str, lag: int = 15, mode: str = "r"):
        self.f = h5py.File(path, mode)
        fmt = str(self.f.attrs.get("format", ""))
        if fmt == "delta_tokens_v1":                     # the compute-time cache
            self._pairs_ds, self._tokens_ds = "pairs_l{lag}", "tokens_l{lag}"
        elif fmt == "cvc_v1":                            # the distribution format: tokens embedded
            if int(self.f.attrs.get("delta_lag", -1)) != lag:
                raise ValueError(f"{path}: file has delta_lag {self.f.attrs.get('delta_lag')}, want {lag}")
            self._pairs_ds, self._tokens_ds = "delta_pairs", "delta_tokens"
        else:
            raise ValueError(f"{path}: not a delta_tokens_v1 or cvc_v1 file")
        self.format = fmt
        self.lag = lag
        if fmt == "cvc_v1":
            self.keys = sorted(self.f.keys())            # groups are the episodes themselves
        else:
            self.keys = [k.decode() if isinstance(k, bytes) else str(k) for k in self.f["keys"][()]]
        self._index: dict[tuple[str, int], int] | None = None
        self._pairs: dict[tuple[int, int], np.ndarray] = {}
        self._ei = -1
        self.misses = 0

    def __len__(self) -> int:
        return len(self.keys)

    def has_lag(self, lag: int) -> bool:
        if self.format == "cvc_v1":
            return int(self.f.attrs.get("delta_lag", -1)) == lag
        return f"pairs_l{lag}" in self.f[self.keys[0]]

    def index_keys(self) -> set:
        """The (task_id, seed) identities this cache covers."""
        if self._index is None:
            self._build_index()
        return set(self._index)

    def _build_index(self) -> None:
        self._index = {}
        for i, key in enumerate(self.keys):
            g = self.f[key]
            self._index[(str(g.attrs.get("task_id", "")), int(g.attrs.get("seed", -1)))] = i

    def _resolve(self, ep) -> int:
        """Group index for an ntp.data.Episode (or (task_id, seed) tuple)."""
        if self._index is None:
            self._build_index()
        task_id, seed = ep if isinstance(ep, tuple) else (ep.task_id, ep.seed)
        if (task_id, seed) not in self._index:
            raise KeyError(f"delta cache has no episode for (task_id={task_id!r}, seed={seed})")
        return self._index[(task_id, seed)]

    def token_fn(self, ep):
        ei = self._resolve(ep)

        def fn(u: int, v: int):
            if ei != self._ei:                       # (re)load this episode's pair table
                g = self.f[self.keys[ei]]
                pairs = g[self._pairs_ds.format(lag=self.lag)][()]
                tokens = g[self._tokens_ds.format(lag=self.lag)][()]
                self._pairs = {(int(u), int(v)): t for (u, v), t in zip(pairs, tokens)}
                self._ei = ei
            tok = self._pairs.get((int(u), int(v)))
            if tok is None:
                self.misses += 1
            return tok
        return fn

    def pairs_for(self, attrs: dict):
        """(pairs, tokens) for one episode given its attribute mapping (task_id, seed)."""
        ei = self._resolve((str(attrs.get("task_id", "")), int(attrs.get("seed", -1))))
        g = self.f[self.keys[ei]]
        return g[self._pairs_ds.format(lag=self.lag)][()], g[self._tokens_ds.format(lag=self.lag)][()]

    def resolve_all(self, eps) -> None:
        """Fail early if any episode is missing from the cache."""
        for ep in eps:
            self._resolve(ep)

    def backfill_from_traces(self, trace_paths: list[str]) -> int:
        """Copy task_id/seed attrs from the raw traces into cache groups that lack them (one-time
        backfill for caches written before episode-keyed lookup). Returns groups updated."""
        n = 0
        by_key = {}
        for path in trace_paths:
            stem = path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
            with h5py.File(path, "r") as tf:
                for ep_name in sorted(tf.keys()):
                    g = tf[ep_name]
                    by_key[f"{stem}/{ep_name}"] = (str(g.attrs.get("task_id", "")),
                                                   int(g.attrs["seed"]) if "seed" in g.attrs else -1)
        for key in self.keys:
            g = self.f[key]
            if "task_id" not in g.attrs and key in by_key:
                task_id, seed = by_key[key]
                g.attrs.update(task_id=task_id, seed=seed)
                n += 1
        return n

    def close(self) -> None:
        self.f.close()
