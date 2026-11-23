#!/usr/bin/env python3
"""eval_rollouts.py: closed-loop evaluation of a trained checkpoint over stored test episodes.

For each episode the harness replays the episode's exact environment from (seed, task_id), shows
the model the episode's own demonstration (spec, subsampled like training), and lets
NTPExecutor.run (Algorithm 1) drive the robot through the primitives. Success = the collector's
`env._check_success()` at the end.

    python tools/eval_rollouts.py /mnt/data/ramy/cvc/checkpoints/ntp_baseline.pt \
        /mnt/data/ramy/cvc/stack_test.h5 [--episodes 50] [--stride 10] [--json out.json]

The RobotAPI adapter wraps datasets.collect_ntp.NTPPrimitives (the same primitives that recorded
the demos) and reports per-step states/frames per call, exactly as the executor's memory expects.
For memory checkpoints the deltas are computed live (DINOv3 + DeltaTok on the model's own frames —
closed loop: those pairs were never seen in training, so a cache cannot serve them).
--oracle-context (debug) instead feeds the memory the EXPERT's replay stream (pixel-free, cached
tokens — exactly the training contexts), isolating context-content failures from closed-loop ones.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "datasets"))

from ntp.data import load_h5_episodes, subsample_index  # noqa: E402
from ntp.executor import CallResult, NTPExecutor  # noqa: E402
from ntp.memory import NullMemory  # noqa: E402
from ntp.train import load_checkpoint  # noqa: E402


class RobotAdapter:
    """RobotAPI over NTPPrimitives: observe() = core frame, state() = raw positions,
    call() = one primitive, reporting the per-step states/frames it covered.

    Invalid slots (pads, absent objects) are filled exactly like the training loader:
    at the eef in the core frame (relative offset 0), zero in the memory states."""

    def __init__(self, prim, n_total: int, record: bool = False):
        self.p = prim
        self.slots = list(prim.obj_keys)             # real objects the env reports (8 cubes)
        self.n_total = n_total                       # training layout width (16 = 8 cubes + 8 pads)
        self.record = record
        self.ep_frames: list[np.ndarray] = []        # full-episode camera stream when recording
        self._buf_states, self._buf_frames = [], []
        # the expert's held-object state machine, re-derived per call (ntp.rollout.SimRobot):
        self.last_obj = self.last_mode = self.released_at = None
        self.invalid_calls = 0

    def reset_episode(self) -> None:
        self.last_obj = self.last_mode = self.released_at = None
        self.invalid_calls = 0

    def _valid(self) -> np.ndarray:
        return np.asarray(self.p.env.slot_valid, bool)

    def _on_step(self, obs=None, action=None):
        obs = self.p.obs
        self._buf_states.append(self._positions(obs, at_eef=False))
        if "agentview_image" in obs:              # same flip convention as the collector
            frame = np.asarray(obs["agentview_image"][::-1], np.uint8)
            self._buf_frames.append(frame)
            if self.record:
                self.ep_frames.append(frame)

    def _positions(self, obs, at_eef: bool) -> np.ndarray:
        eef = np.asarray(obs["robot0_eef_pos"])
        pos = np.zeros((self.n_total, 3), np.float32)
        pos[:] = eef if at_eef else 0.0              # pads / invalid slots: at the eef (rel 0) or zero
        valid = self._valid()
        for i, k in enumerate(self.slots):           # real slots: obs when available
            if k + "_pos" in obs:
                pos[i] = obs[k + "_pos"]
            elif valid[i]:
                pos[i] = eef
        pos[~np.r_[valid, np.zeros(self.n_total - len(valid), bool)]] = eef if at_eef else 0.0
        return pos.astype(np.float32)

    def observe(self) -> np.ndarray:
        """Core frame (3N + 4), same layout as training frames (data.object_state_frames):
        positions relative to the eef, then eef, then grip."""
        obs = self.p.obs
        eef = np.asarray(obs["robot0_eef_pos"])
        rel = self._positions(obs, at_eef=True) - eef       # invalid slots land at the eef -> rel 0
        return np.concatenate([rel.reshape(-1), eef, [float(self.p.grip)]]).astype(np.float32)

    def state(self) -> np.ndarray:
        return self._positions(self.p.obs, at_eef=False)

    def memory_frame(self) -> np.ndarray:
        obs = self.p.obs
        return np.asarray(obs["agentview_image"][::-1], np.uint8) if "agentview_image" in obs \
            else self.observe()

    API_METHODS = {"move_to": "move_to", "grip": "close_gripper", "release": "release",
                   "home": "home"}       # API name -> NTPPrimitives method ("grip" is an attribute)

    def _present(self, obj: str) -> bool:
        return obj in self.slots and bool(self._valid()[self.slots.index(obj)])

    def call(self, api: str, args: dict) -> CallResult:
        """Mirror ntp.rollout.SimRobot._call_ntp: the expert's per-call settings and held-object
        state machine, so the same API sequence has the same effect as in the demos."""
        self._buf_states.clear(), self._buf_frames.clear()
        if api == "move_to" and not self._present(args["obj"]):
            self.invalid_calls += 1                  # a padded / absent slot: the arm stays put
            return CallResult(frames=None, states=None, ok=True)
        p = self.p
        if api == "move_to":
            obj, mode = args["obj"], args["mode"]
            closed = p.grip > 0
            if not closed:
                # the expert's pick(obj) marks obj as held before approaching; after a release,
                # the retreat move_to(dest, safe) runs with nothing held
                if obj == self.released_at:
                    p.held, p.held_offset = None, np.zeros(3)
                else:
                    p.held, p.held_offset, self.released_at = obj, np.zeros(3), None
            kw = {"tol": p.fine_tol} if mode in ("at", "stack") else {}
            ok = bool(p.move_to(obj, mode, **kw))
            if closed and mode == "safe":
                p._measure_held_offset()             # re-measure after every transit with the object
            self.last_obj, self.last_mode = obj, mode
        elif api == "grip":
            if p.held is None:
                p.held, p.held_offset = self.last_obj, np.zeros(3)
            p.close_gripper()
            self.last_mode = None
        elif api == "release":
            p.release()
            self.released_at = self.last_obj
            p.held, p.held_offset = None, np.zeros(3)
            self.last_mode = None
        else:                                        # home
            fn = getattr(p, self.API_METHODS.get(api, api), None)
            if fn is None:
                raise KeyError(f"primitive {api!r} has no implementation")
            fn()
            self.last_mode = None
        return CallResult(frames=(np.stack(self._buf_frames) if self._buf_frames else None),
                          states=(np.stack(self._buf_states) if self._buf_states else None),
                          ok=True)


def make_primitives(use_images, img_size, render=False):
    from robosuite_compat import suite
    from collect_ntp import NTPPrimitives, SAFE_Z, SAFE_CLEARANCE
    from ntp_env import NTPEnv
    ctrl = suite.load_composite_controller_config(controller="BASIC")
    env = NTPEnv(kind="stacking", task_file=None, min_sep=None, robots="Sawyer", controller_configs=ctrl,
                 has_renderer=render, has_offscreen_renderer=use_images or render,
                 use_camera_obs=use_images or render,
                 camera_names=["agentview"], camera_heights=img_size, camera_widths=img_size,
                 control_freq=20, horizon=100_000, ignore_done=True)
    prim = NTPPrimitives(env, obj_keys=env.slots, save_images=False, safe_z=SAFE_Z,
                         safe_clearance=SAFE_CLEARANCE, above_tol=None)
    return env, prim


def expert_snapshots(ep, programs, arg_fn, n_total: int, lag: int, cache) -> list:
    """Training-faithful memory `read()` at every step of the EXPERT replay (pixel-free,
    cached tokens) — the oracle context, and a reference for context-diff debugging.
    NOTE: reset() already consumes step 0, so the loop starts at t=1."""
    from ntp.evomem import StateEvolutionMemory
    mem = StateEvolutionMemory(n_objects=n_total, program_ids=programs.id, arg_fn=arg_fn,
                               lag=lag, token_fn=cache.token_fn(ep))
    mem.reset(ep.states[0], None)
    order = sorted(range(len(ep.events)), key=lambda i: (ep.events[i].end, -i))
    ptr, snaps = 0, [mem.read().copy()]          # t = 0
    for t in range(1, len(ep.states)):
        mem.step(ep.states[t], None)
        while ptr < len(order) and ep.events[order[ptr]].end <= t:
            e = ep.events[order[ptr]]
            mem.update_call(e.name, e.args, ok=e.ok, is_primitive=programs.is_primitive(e.name))
            ptr += 1
        snaps.append(mem.read().copy())
    return snaps


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("trace")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--lag", type=int, default=15)
    ap.add_argument("--record", help="record each rollout to <dir>/<name>_<task>.mp4 (agentview, 20 Hz)")
    ap.add_argument("--render", action="store_true",
                    help="live MuJoCo viewer (needs X11, e.g. MobaXterm); implies --record off-screen too")
    ap.add_argument("--record-failures-only", action="store_true",
                    help="with --record: keep videos of failed rollouts only")
    ap.add_argument("--oracle-context", action="store_true",
                    help="debug: feed the memory the EXPERT's replay stream (pixel-free, cached "
                         "tokens — the training contexts) instead of the model's own steps")
    ap.add_argument("--device", default="cuda" if __import__("torch").cuda.is_available() else "cpu")
    ap.add_argument("--json", help="write per-episode results here")
    args = ap.parse_args()

    os.environ.setdefault("HF_HOME", os.path.join(REPO, "hf_cache"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.pop("HF_TOKEN", None)

    model, programs, extra = load_checkpoint(args.checkpoint, map_location=args.device)
    stride = extra.get("spec_stride", args.stride)
    has_memory = model.context_encoder is not None
    n_total = model.obs_encoder.n_objects        # training layout: 8 cubes + 8 pads = 16

    use_images = has_memory                 # only the memory consumes pixels (delta pairs)
    env, prim = make_primitives(use_images, 512, render=args.render)
    prim.render = args.render               # live MuJoCo viewer on every sim step (needs X11)
    adapter = RobotAdapter(prim, n_total, record=bool(args.record) or args.render)
    prim.on_step = adapter._on_step         # per-step capture during every primitive call

    memory = NullMemory()
    oracle = None
    if has_memory:
        from ntp.evomem import StateEvolutionMemory, history_arg_ids
        arg_fn, _ = history_arg_ids(programs)
        mem_shape = StateEvolutionMemory(n_objects=n_total, program_ids=programs.id,
                                         arg_fn=arg_fn, lag=args.lag).shape
        if args.oracle_context:
            if not args.device.startswith("cuda"):
                raise SystemExit("--oracle-context builds cached-token snapshots; needs the GPU "
                                 "only for model rollouts, so run it on the GPU box")
            from ntp.delta_cache import DeltaTokenCache
            cache = DeltaTokenCache("/mnt/data/ramy/cvc/delta_tokens.h5", lag=args.lag)

            class OracleMemory:
                """Serves the EXPERT's replay snapshots instead of the model's own stream."""

                def __init__(self):
                    self.shape, self.snaps, self._t = mem_shape, {}, -1

                def reset(self, *a, **k):
                    self._t = -1

                def step(self, *a, **k):
                    self._t += 1

                def update_call(self, *a, **k):
                    pass

                def read(self):
                    return self.snaps[min(max(self._t, 0), len(self.snaps) - 1)]

            oracle = OracleMemory()
            memory = oracle
            print("oracle context: expert replay snapshots (cached tokens)")
        else:
            from tools.compute_delta_tokens import load_encoder, to_tensor
            import torch
            tok = load_encoder(args.device)

            @torch.no_grad()
            def delta_fn(fu, fv):
                x = torch.stack([to_tensor(fu, args.device), to_tensor(fv, args.device)])[None]
                rope = tok._rope(x)
                y = tok.backbone(x)
                return tok.encode(y[:, 0], y[:, 1], rope).reshape(-1).cpu().numpy()
            memory = StateEvolutionMemory(n_objects=n_total, program_ids=programs.id,
                                          arg_fn=arg_fn, lag=args.lag, delta_fn=delta_fn)

    exec_ = NTPExecutor(model, programs, memory, max_depth=8, max_steps_per_call=50,
                        max_api_calls=500, device=args.device)
    episodes, _ = load_h5_episodes(args.trace, want_images=False)
    results = []
    t0 = time.perf_counter()
    for ep in episodes[:args.episodes]:
        np.random.seed(ep.seed)
        env.set_task(ep.task_id)
        prim.reset()
        adapter.reset_episode()
        adapter.ep_frames.clear()
        adapter._buf_states.clear(), adapter._buf_frames.clear()
        if oracle is not None:
            from ntp.delta_cache import DeltaTokenCache
            cache = DeltaTokenCache("/mnt/data/ramy/cvc/delta_tokens.h5", lag=args.lag)
            oracle.snaps = expert_snapshots(ep, programs, arg_fn, n_total, args.lag, cache)
            oracle._t = -1
        # the shared harness's API budget: 2x the demo's own API calls (never below demo + 10)
        demo_apis = sum(1 for e in ep.events if programs.is_primitive(e.name))
        exec_.max_api = max(2 * demo_apis, demo_apis + 10)
        idx = subsample_index(len(ep.frames), stride)
        res = exec_.run(adapter, ep.frames[idx], program=None)
        success = bool(env._check_success())
        results.append(dict(task_id=ep.task_id, seed=ep.seed, success=success,
                            aborted=res.aborted, n_api=len(res.api_calls),
                            depth=res.trace[-1].depth if res.trace else -1))
        print(f"{ep.task_id} seed {ep.seed}: success={success} apis={len(res.api_calls)} "
              f"aborted={res.aborted}", flush=True)
        if args.record and adapter.ep_frames and (not args.record_failures_only or not success):
            import cv2
            os.makedirs(args.record, exist_ok=True)
            stem = os.path.splitext(os.path.basename(args.checkpoint))[0]
            vid = os.path.join(args.record, f"{stem}_{ep.task_id}_seed{ep.seed}"
                                           f"{'' if success else '_fail'}.mp4")
            h, w = adapter.ep_frames[0].shape[:2]
            wr = cv2.VideoWriter(vid, cv2.VideoWriter_fourcc(*"mp4v"), 20, (w, h))
            for fr in adapter.ep_frames:            # un-flip for display (collector stores flipped)
                wr.write(cv2.cvtColor(fr[::-1], cv2.COLOR_RGB2BGR))
            wr.release()
            adapter.ep_frames.clear()
    dt = time.perf_counter() - t0
    n_ok = sum(r["success"] for r in results)
    print(f"\n{args.checkpoint.split('/')[-1]}: success {n_ok}/{len(results)} "
          f"({n_ok / len(results):.0%}), {dt / len(results):.0f}s/episode")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=1)
    env.close()


if __name__ == "__main__":
    main()
