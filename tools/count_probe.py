#!/usr/bin/env python3
"""count_probe.py: pick the delta-token lag for a counting task by probing the memory.

For each candidate lag: replay every training episode of the task through StateEvolutionMemory
(pixel-free, tokens from that lag's cache), snapshot read() at every control step, and fit a
ridge probe from the context to the ground-truth counter (derived from the trace: the number of
repetition-API calls finished by t). Report held-out probe accuracy — the lag whose context best
encodes the count wins.

    python tools/count_probe.py --task button --lags 15 25 30 \
        --raw /mnt/data/ramy/cvc/counting_raw/button_train.h5 \
        --cache-pattern "/mnt/data/ramy/cvc/counting_tokens_button_l{lag}.h5"
"""
import argparse
import json
import os
import sys
from collections import Counter

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from ntp.data import load_h5_episodes  # noqa: E402
from ntp.delta_cache import DeltaTokenCache  # noqa: E402
from ntp.evomem import StateEvolutionMemory, history_arg_ids  # noqa: E402
from ntp.programs import programs_from_episodes  # noqa: E402


COUNTED_NAMES = ("press", "shake")
COUNTED_MOVE_MODES = ("press", "up", "shake")    # move_to variants that count (collect_memory COUNT_SPEED)

# the env's own counters are PHYSICAL (memory_env._post_action): hysteresis thresholds on
# button depression / bowl lift / shaker-over-plate height. Replicated offline from the logged
# object positions, so the probe's ground truth is the same quantity the env counts.
HYST = dict(press=(0.003, 0.007), lift=(0.015, 0.06), shake=(-0.115, -0.09))
PLATE_R = 0.07


def _hysteresis(lo, hi, xs, gates=None):
    count, armed = 0, True
    out = np.zeros(len(xs), np.int64)
    for i, x in enumerate(xs):
        g = True if gates is None else gates[i]
        if armed and g and x > hi:
            count += 1
            armed = False
        elif not armed and x < lo:
            armed = True
        out[i] = count
    return out


def count_stream(ep, obj_names: list[str]) -> np.ndarray:
    """Ground-truth counter per control step, replicated from memory_env._post_action:
    button -> cap depression; bowl -> lift height; pepper -> shaker dips over the plate.
    The stored obj_pos[t] row is the state BEFORE action t, and the counters update
    post-action, so the counter processes state t+1 at stream index t+1 (row 0 = reset)."""
    states = np.asarray(ep.states, np.float64)          # (T+1, N, 3), invalid slots zeroed
    z0 = states[0, :, 2]
    if "button" in obj_names:
        i = obj_names.index("button")
        xs = z0[i] - states[:, i, 2]                    # depression = rest - current cap z
        out = _hysteresis(*HYST["press"], xs)
    elif "bowl" in obj_names:
        i = obj_names.index("bowl")
        out = _hysteresis(*HYST["lift"], states[:, i, 2] - z0[i])
    else:                                               # pepper: shaker over plate
        si, pi = obj_names.index("shaker"), obj_names.index("plate")
        xy = np.linalg.norm(states[:, si, :2] - states[:, pi, :2], axis=1)
        gates = xy < PLATE_R
        out = _hysteresis(*HYST["shake"], -(states[:, si, 2] - states[:, pi, 2]), gates)
    return out


def replay_snapshots(ep, programs, arg_fn, n_total, lag, cache):
    mem = StateEvolutionMemory(n_objects=n_total, program_ids=programs.id, arg_fn=arg_fn,
                               lag=lag, token_fn=cache.token_fn(ep))
    mem.reset(ep.states[0], None)
    order = sorted(range(len(ep.events)), key=lambda i: (ep.events[i].end, -i))
    ptr, snaps = 0, [mem.read().copy()]
    for t in range(1, len(ep.states)):
        mem.step(ep.states[t], None)
        while ptr < len(order) and ep.events[order[ptr]].end <= t:
            e = ep.events[order[ptr]]
            mem.update_call(e.name, e.args, ok=e.ok, is_primitive=programs.is_primitive(e.name))
            ptr += 1
        snaps.append(mem.read().copy())
    return np.stack(snaps)                       # (T+1, 33, 769)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True)
    ap.add_argument("--lags", type=int, nargs="+", required=True)
    ap.add_argument("--raw", required=True, help="raw counting trace (train split)")
    ap.add_argument("--cache-pattern", required=True,
                    help="e.g. /mnt/.../counting_tokens_button_l{lag}.h5")
    ap.add_argument("--holdout", type=int, default=10, help="episodes held out of the probe fit")
    args = ap.parse_args()

    episodes, obj_names = load_h5_episodes(args.raw, want_images=False)
    programs = programs_from_episodes(episodes, obj_names)
    arg_fn, _ = history_arg_ids(programs)
    n_total = len(obj_names)
    print(f"{args.task}: {len(episodes)} episodes, {n_total} slots")

    results = {}
    for lag in args.lags:
        cache = DeltaTokenCache(args.cache_pattern.format(lag=lag), lag=lag)
        X, y, eps_id = [], [], []
        # per-episode stored final counts (identity: task_id + seed) to self-check the derivation
        import h5py
        final_counts = {}
        with h5py.File(args.raw, "r") as f:
            for k in f:
                g = f[k]
                final_counts[(str(g.attrs["task_id"]), int(g.attrs["seed"]))] = int(g.attrs["count"])
        for ei, ep in enumerate(episodes):
            snaps = replay_snapshots(ep, programs, arg_fn, n_total, lag, cache)
            counts = count_stream(ep, obj_names)
            stored = final_counts[(ep.task_id, ep.seed)]
            assert counts[-1] == stored, \
                f"{ep.task_id}/{ep.seed}: derived count {counts[-1]} != stored {stored}"
            X.append(snaps.reshape(len(snaps), -1))
            y.append(counts)
            eps_id.append(np.full(len(snaps), ei))
        X, y = np.concatenate(X), np.concatenate(y)
        eps_id = np.concatenate(eps_id)
        test = eps_id >= (len(episodes) - args.holdout)
        # dual ridge (linear kernel): w = Xa^T (K + aI)^{-1} ya — stable at 25k dims; the
        # regularizer scales with the kernel so the solution never blows up
        Xa, ya, Xt, yt = X[~test], y[~test], X[test], y[test]
        y_mean = ya.mean()
        K = Xa @ Xa.T
        alpha = 1e-2 * (np.trace(K) / len(K) + 1e-9)
        w_dual = np.linalg.solve(K + alpha * np.eye(len(K)), ya - y_mean)
        pred = Xt @ Xa.T @ w_dual + y_mean
        mse = float(np.mean((pred - yt) ** 2))
        acc = float(np.mean(np.abs(pred - yt) < 0.5))
        results[lag] = dict(mse=round(mse, 4), acc=round(acc, 3))
        print(f"lag {lag}: probe count-MSE {mse:.4f}, within-half accuracy {acc:.1%} "
              f"({int(test.sum())} held-out steps)", flush=True)
    best = max(results, key=lambda l: results[l]["acc"])
    print(f"BEST lag for {args.task}: {best} ({results[best]})")
    json.dump(results, open(f"/tmp/probe_{args.task}.json", "w"))


if __name__ == "__main__":
    main()
