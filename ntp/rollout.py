"""Sim rollout evaluation: run a trained NTP checkpoint in the MuJoCo env and report task success.

  uv run python -m ntp.rollout --ckpt checkpoints/stack.pt  --data datasets/stack_test.h5
  uv run python -m ntp.rollout --ckpt checkpoints/history/907bc86/button.pt --data datasets/history/907bc86/button_val.h5
  uv run python -m ntp.rollout --ckpt checkpoints/stack.pt  --data datasets/stack_test.h5 --replay   # adapter check

For each episode in --data:
  1. rebuild the scene from the episode's stored task and seed (collection is deterministic, see
     docs/dataset_generation.md); the first observation is checked against the stored first frame,
  2. use the episode's own frames as the task spec (matches training's default --pair self),
  3. let `NTPExecutor` drive the robot through `SimRobot` until the root program returns or a budget runs out,
  4. score it with env._check_success(), the same check every stored expert demo passed.

--replay skips the model and sends the demo's own API calls through `SimRobot`. It should succeed on (almost)
every episode; if it doesn't, the adapter differs from the expert and model results are not meaningful.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from .data import Episode, load_h5_episodes, load_h5_files, object_state_frames, pair_spec_episodes, subsample_index
from .executor import NTPExecutor

DATASETS = Path(__file__).resolve().parents[1] / "datasets"
NTP_KINDS = ("stacking", "sorting", "cleanup")
COUNT_MODES = ("press", "up", "shake")    # counted motions; the expert runs these (and the move back) slowly


def _import_datasets():
    if str(DATASETS) not in sys.path:
        sys.path.insert(0, str(DATASETS))


# ------------------------------------------------------------------------------------------------
# RobotAPI adapter
# ------------------------------------------------------------------------------------------------

class SimRobot:
    """`RobotAPI` over the collectors' traced primitives (NTPPrimitives / MemoryPrimitives).

    The model only outputs (api, obj, mode). The expert also passes per-call settings (tolerances, step limits,
    speeds) and keeps track of the held object; this class re-derives both with the expert's own rules, so the
    same call has the same effect as in the demos.
    """

    # merged=True: the model was trained on merged moves (ntp.data.merge_moves); each merged move_to is run as
    # the expert's sequence of moves it replaced.
    EXPAND = {"at": ("safe", "above", "at"), "stack": ("safe", "stack"), "over": ("safe", "over")}

    def __init__(self, env, prims, kind: str, n_objects: int, merged: bool = False, capture: bool = False):
        self.env, self.p, self.kind = env, prims, kind
        self.record_frames: list | None = None   # --record: every control-step frame of an episode
        self.merged = merged and kind in NTP_KINDS
        self.counting = kind not in NTP_KINDS
        self.slots = list(prims.obj_keys)
        if len(self.slots) > n_objects:
            raise ValueError(f"env has {len(self.slots)} object slots, the model only {n_objects}")
        self.n_objects = n_objects
        self.capture = capture                 # per-step frames/states for the memory (images on)
        self._buf_states: list[np.ndarray] = []
        self._buf_frames: list[np.ndarray] = []
        self.reset_state()

    def _on_step(self, obs=None, action=None):
        """Per-control-step capture during every primitive call (executor replays it into the memory)."""
        obs = self.p.obs
        if self.record_frames is not None and "agentview_image" in obs:
            self.record_frames.append(np.asarray(obs["agentview_image"][::-1], np.uint8))
        eef = np.asarray(obs["robot0_eef_pos"], np.float32)
        pos = np.zeros((self.n_objects, 3), np.float32)
        valid = np.zeros(self.n_objects, bool)
        n = len(self.slots)
        pos[:n] = [obs.get(f"{k}_pos", eef) for k in self.slots]
        valid[:n] = self.env.slot_valid
        pos = np.where(valid[:, None], pos, 0.0)           # memory states: invalid slots zeroed
        self._buf_states.append(pos.astype(np.float32))
        if "agentview_image" in obs:                       # collector's flip convention (collect.py:83)
            self._buf_frames.append(np.asarray(obs["agentview_image"][::-1], np.uint8))

    def reset_state(self):
        self.record_frames = [] if self.record_frames is not None else None
        self.last_obj: str | None = None       # target of the last move_to
        self.released_at: str | None = None    # where the gripper last opened
        self.last_mode: str | None = None
        self.invalid_calls = 0                 # calls naming an object that isn't in the scene
        self._buf_states.clear(), self._buf_frames.clear()

    # observation: same layout as the training frames (ntp.data.load_h5_episodes) -----------------
    def observe(self) -> np.ndarray:
        obs, n = self.p.obs, len(self.slots)
        eef = np.asarray(obs["robot0_eef_pos"], np.float32)
        pos = np.zeros((self.n_objects, 3), np.float32)
        valid = np.zeros(self.n_objects, bool)
        pos[:n] = [obs[f"{k}_pos"] for k in self.slots]
        valid[:n] = self.env.slot_valid
        pos = np.where(valid[:, None], pos, eef)           # absent / padded slots sit at the gripper
        log = self.p.log["action"]
        grip = float(log[-1][6]) if log else -1.0          # command in effect, as collect.TracedPrimitives logs it
        return object_state_frames(pos[None], eef[None], np.array([grip], np.float32))[0]

    def memory_frame(self) -> np.ndarray:
        """The frame the memory stores per step (the agentview camera, collector's flip convention)."""
        obs = self.p.obs
        if "agentview_image" in obs:
            return np.asarray(obs["agentview_image"][::-1], np.uint8)
        return self.observe()

    def _present(self, obj: str) -> bool:
        return obj in self.slots and bool(self.env.slot_valid[self.slots.index(obj)])

    def arg_mask(self, head: str, choices):
        """Executor hook: move_to can only target objects that are in the scene."""
        return np.array([self._present(c) for c in choices]) if head == "obj" else None

    # primitives ---------------------------------------------------------------------------------
    def call(self, api: str, args: dict[str, Any]):
        self._buf_states.clear(), self._buf_frames.clear()
        if api == "move_to" and not self._present(args["obj"]):
            self.invalid_calls += 1            # e.g. a padded slot: nothing to move to, the arm stays put
            return None                        # the executor's zero-step guard skips it in the memory
        if self.counting:
            self._call_counting(api, args)
        elif api == "move_to" and self.merged:
            for mode in self.EXPAND.get(args["mode"], (args["mode"],)):
                self._call_ntp(api, dict(args, mode=mode))
                self.last_obj = args["obj"]
        else:
            self._call_ntp(api, args)
        if api == "move_to":
            self.last_obj, self.last_mode = args["obj"], args["mode"]
        else:
            self.last_mode = None
        if self.capture:
            from .executor import CallResult
            return CallResult(frames=(np.stack(self._buf_frames) if self._buf_frames else None),
                              states=(np.stack(self._buf_states) if self._buf_states else None),
                              ok=True)
        return None

    def _call_ntp(self, api, args):
        p = self.p
        if api == "move_to":
            obj, mode = args["obj"], args["mode"]
            closed = p.grip > 0
            if not closed:
                # The expert's pick(obj) marks obj as held before approaching it; after a release, the retreat
                # move_to(dest, safe) runs with nothing held (held affects the safe height and mode offsets).
                if obj == self.released_at:
                    p.held, p.held_offset = None, np.zeros(3)
                else:
                    p.held, p.held_offset, self.released_at = obj, np.zeros(3), None
            kw = {"tol": p.fine_tol} if mode in ("at", "stack") else {}
            p.move_to(obj, mode, **kw)
            if closed and mode == "safe":
                p._measure_held_offset()       # expert re-measures after every transit with the object
        elif api == "grip":
            if p.held is None:
                p.held, p.held_offset = self.last_obj, np.zeros(3)
            p.close_gripper()
        elif api == "release":
            p.release()
            self.released_at = self.last_obj
            p.held, p.held_offset = None, np.zeros(3)
        else:
            raise ValueError(f"unknown API {api!r} for {self.kind}")

    def _call_counting(self, api, args):
        p = self.p
        if api == "move_to":
            obj, mode = args["obj"], args["mode"]
            kw: dict[str, Any] = {}
            if mode in ("at", "left_at"):
                kw["tol"] = 0.005
            if mode == "press":
                kw.update(tol=0.004, max_steps=120)
            if mode in COUNT_MODES or self.last_mode in COUNT_MODES:
                from collect_memory import COUNT_SPEED
                kw["speed"] = COUNT_SPEED
            try:
                p.move_to(obj, mode, **kw)
            except KeyError:                   # mode that doesn't exist for this object
                self.invalid_calls += 1
        elif api == "grip":
            p.close_gripper(obj=self.last_obj if self.last_obj in ("bowl", "shaker") else None)
        elif api == "release":
            p.release()
        elif api == "home":
            p.home()
        else:
            raise ValueError(f"unknown API {api!r} for {self.kind}")


# ------------------------------------------------------------------------------------------------
# Environments
# ------------------------------------------------------------------------------------------------

def make_sim(kind: str, task_file: str | None = None, render: bool = False, spec: dict | None = None,
             use_images: bool = False):
    """Env + traced primitives configured exactly like the collector for `kind`. Counting envs are built for
    the task in `spec` (an episode's stored spec), since the scene needs its colours."""
    _import_datasets()
    if kind in NTP_KINDS:
        import collect_ntp as C
        env = C.make_env(kind, use_images, task_file=task_file or None, render=render)
        p = C.NTPPrimitives(env, obj_keys=env.slots, save_images=False, safe_z=C.SAFE_Z,
                            safe_clearance=C.SAFE_CLEARANCE, above_tol=None if kind == "stacking" else C.ABOVE_TOL)
    else:
        import collect_memory as M
        from memory_env import slot_names
        from memory_tasks import MemoryTask
        env = M.make_env(MemoryTask(**spec), render=render, use_images=use_images)
        p = M.MemoryPrimitives(env, obj_keys=slot_names(kind), save_images=False)
    p.render = render
    return env, p


def reset_episode(env, p, kind: str, spec: dict, seed: int):
    """Rebuild a stored episode's scene (same order of RNG use as the collectors)."""
    np.random.seed(seed)
    if kind in NTP_KINDS:
        env.set_task(spec["task_id"])
        if [list(g) for g in env.goals] != [list(g) for g in spec["goals"]]:
            raise RuntimeError(f"{spec['task_id']} seed {seed}: goals differ from the stored episode")
    else:
        from memory_tasks import MemoryTask
        env.set_task(MemoryTask(**spec))
    p.reset()


def episode_kind(f, g) -> str:
    return str(f.attrs.get("task_kind") or g.attrs.get("task_kind") or g.attrs["task"])


# ------------------------------------------------------------------------------------------------
# Evaluation
# ------------------------------------------------------------------------------------------------

def demo_api_calls(ep: Episode, programs) -> list[tuple[str, dict]]:
    return [(e.name, e.args) for e in sorted(ep.events, key=lambda e: e.start) if programs.is_primitive(e.name)]


def evaluate(ckpt: str, data: str, max_episodes: int | None = None, replay: bool = False, render: bool = False,
             eop_threshold: float = 0.5, api_budget: float = 2.0, out: str | None = None, verbose: bool = True,
             memory: str = "none", lag: int = 15,
             pair: str | None = None, spec_data: list[str] | None = None,
             episodes_filter: str | None = None, record: str | None = None,
             adversarial_p: float = 0.0, adversarial_force: float = 1.0,
             adversarial_steps: int = 25, adversarial_seed: int = 0):
    import h5py
    from .train import load_checkpoint

    model, programs, extra = load_checkpoint(ckpt)
    components = str(extra.get("components", "all"))
    stride = int(extra.get("spec_stride", 10))
    merged = bool(extra.get("merge_moves", False))     # checkpoints from before the merge: unmerged
    n_objects = model.obs_encoder.init_kwargs["n_objects"]
    episodes, _ = load_h5_episodes(data, merge=merged)
    pair = pair or str(extra.get("pair", "self"))
    pool = episodes + (load_h5_files(spec_data, merge=merged)[0] if spec_data else [])
    spec_of = pair_spec_episodes(pool, pair, seed=0, match_structure=False)[:len(episodes)]
    with h5py.File(data, "r") as f:
        keys = [k for k in sorted(f.keys()) if f[k].attrs.get("success", True)]
        meta = [dict(seed=int(f[k].attrs["seed"]), spec=json.loads(f[k].attrs["spec"]), kind=episode_kind(f, f[k]))
                for k in keys]
        task_file = str(f.attrs.get("task_file", "")) or None
    if task_file:
        task_file = str(DATASETS / task_file)
    kinds = {m["kind"] for m in meta}
    if len(kinds) != 1:
        raise SystemExit(f"{data}: expected one task kind, found {sorted(kinds)}")
    kind = kinds.pop()
    n = min(len(episodes), max_episodes or len(episodes))
    flt = [int(x) for x in episodes_filter.split(",")] if episodes_filter else None
    if flt and (bad := [x for x in flt if x < 0 or x >= n]):
        raise SystemExit(f"--episode {bad}: valid indices are 0..{n - 1}")

    logging.getLogger("robosuite_logs").setLevel(logging.ERROR)
    use_images = memory == "evomem" or bool(record)   # the camera feeds the memory and --record
    env, p = make_sim(kind, task_file, render, meta[0]["spec"], use_images=use_images)
    robot = SimRobot(env, p, kind, n_objects, merged=merged, capture=use_images)
    p.on_step = robot._on_step if use_images else None   # per-step capture for the memory

    # Adversarial condition (NTP paper §VII-A): after each placement (release()), push the free
    # objects with a random force with probability p, then let the sim settle. Wrapping SimRobot.call
    # keeps the perturbation entirely at eval time — the model, memory and demos are untouched.
    disturbance_count = [0]
    if adversarial_p > 0:
        adv_rng = np.random.default_rng(adversarial_seed)

        def free_dofs(_env, n):
            """Free-joint translational DOFs of the CURRENT scene, clamped to qfrc_applied.

            reset_episode() calls env.set_task(), which can rebuild the model with a different
            object set (and a shorter nv). Addresses must therefore be recomputed per
            disturbance, not cached from the first scene.
            """
            out = []
            for obj in _env.objs.values():             # only 6-DoF free-joint bodies can be pushed
                try:
                    addr = _env.sim.model.get_joint_qvel_addr(obj.joints[0])
                except (AttributeError, IndexError, RuntimeError):
                    continue
                if isinstance(addr, tuple):
                    a0, a1 = int(addr[0]), min(int(addr[1]), n)
                    if a0 < n and a1 > a0:
                        out.append((a0, a1))
            return out

        if not free_dofs(env, len(env.sim.data.qfrc_applied)):
            raise SystemExit(f"{kind}: no free-joint objects to disturb (--adversarial-p needs a stacking/sorting task)")
        base_call = robot.call

        def disturbed_call(api, args, _call=base_call, _env=env, _rng=adv_rng,
                           _p=adversarial_p, _force=adversarial_force,
                           _steps=adversarial_steps, _count=disturbance_count):
            r = _call(api, args)
            if api == "release" and _rng.random() < _p:
                qfrc = _env.sim.data.qfrc_applied
                dofs = free_dofs(_env, len(qfrc))
                for a0, a1 in dofs:
                    qfrc[a0:a1] = 0.0
                    hi = min(a0 + 3, a1)
                    if hi > a0:
                        qfrc[a0:hi] = _rng.normal(0.0, _force, hi - a0)
                for _ in range(_steps):
                    _env.sim.step()
                for a0, a1 in dofs:                    # clear only the object DOFs we set
                    qfrc[a0:a1] = 0.0
                _env.sim.forward()
                _count[0] += 1
            return r
        robot.call = disturbed_call

    delta_fn = None
    # Single-component arms without deltas need no live DINOv3/DeltaTok: delta rows stay
    # invalid and the projection zeroes them anyway.
    if memory == "evomem" and components in ("all", "deltas"):
        import torch
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
        from tools.compute_delta_tokens import load_encoder, to_tensor
        tok = load_encoder("cuda" if torch.cuda.is_available() else "cpu")
        device = "cuda" if torch.cuda.is_available() else "cpu"

        @torch.no_grad()
        def delta_fn(fu, fv):
            x = torch.stack([to_tensor(fu, device), to_tensor(fv, device)])[None]
            rope = tok._rope(x)
            y = tok.backbone(x)
            return tok.encode(y[:, 0], y[:, 1], rope).reshape(-1).cpu().numpy()

    executor = NTPExecutor(model, programs, eop_threshold=eop_threshold)
    results = []
    t0 = time.time()
    for i in range(n):
        if flt is not None and i not in flt:
            continue
        ep, m = episodes[i], meta[i]
        disturbance_count[0] = 0
        reset_episode(env, p, kind, m["spec"], m["seed"])
        robot.reset_state()
        robot.record_frames = [] if record else None
        if memory == "evomem":
            from .evomem import StateEvolutionMemory, history_arg_ids
            arg_fn, _ = history_arg_ids(programs)
            executor.memory = StateEvolutionMemory(n_objects=n_objects, program_ids=programs.id,
                                                   arg_fn=arg_fn, lag=lag, delta_fn=delta_fn)
        frame_err = float(np.abs(robot.observe() - ep.frames[0]).max())
        demo = demo_api_calls(ep, programs)
        if replay:
            for api, args in demo:
                robot.call(api, args)
            calls, aborted = demo, None
        else:
            executor.max_api = max(int(api_budget * len(demo)), len(demo) + 10)
            sp = pool[spec_of[i]].frames
            spec = sp[subsample_index(len(sp), stride)]
            res = executor.run(robot, spec)
            calls, aborted = res.api_calls, res.aborted
        if record and robot.record_frames:
            import cv2
            path = (record if record.endswith(".mp4") and flt and len(flt) == 1
                    else os.path.join(record if not record.endswith(".mp4") else os.path.dirname(record),
                                      f"episode_{i:02d}.mp4"))
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            wr = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 20,
                                 (robot.record_frames[0].shape[1], robot.record_frames[0].shape[0]))
            for fr in robot.record_frames:
                wr.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
            wr.release()
            if verbose:
                print(f"  recorded {len(robot.record_frames)} frames -> {path}", flush=True)
        ok = bool(env._check_success())
        r = dict(episode=keys[i], task_id=ep.task_id, seed=m["seed"], success=ok, api_calls=len(calls),
                 demo_api_calls=len(demo), aborted=aborted, invalid_calls=robot.invalid_calls,
                 sim_steps=p.t, frame0_err=frame_err, spec_is_self=spec_of[i] == i,
                 spec_episode=spec_of[i] if spec_of[i] < len(episodes) else f"spec:{spec_of[i] - len(episodes)}",
                 disturbances=disturbance_count[0])
        if kind not in NTP_KINDS:
            r.update(n=int(m["spec"]["n"]), count=int(env.counts()["count"]), terms=env.success_terms())
        results.append(r)
        if verbose:
            extra_s = f" count={r['count']}/{r['n']}" if "n" in r else ""
            print(f"[{i + 1}/{n}] {ep.task_id} seed {m['seed']}: success={ok}{extra_s} "
                  f"calls={len(calls)}/{len(demo)}" + (f" aborted: {aborted}" if aborted else "")
                  + (f" invalid={robot.invalid_calls}" if robot.invalid_calls else "")
                  + (f" WARNING first frame differs by {frame_err:.3g}" if frame_err > 1e-3 else ""), flush=True)
    env.close()

    summary = summarize(results, kind)
    summary.update(ckpt=ckpt, data=data, mode="replay" if replay else "model", merged=merged, pair=pair,
                   spec_data=spec_data, spec_fallbacks=sum(r["spec_is_self"] for r in results) if pair == "task" else 0,
                   adversarial_p=adversarial_p, adversarial_force=adversarial_force,
                   adversarial_steps=adversarial_steps, adversarial_seed=adversarial_seed,
                   disturbances=sum(r["disturbances"] for r in results),
                   seconds=round(time.time() - t0, 1), components=components)
    if verbose:
        print(json.dumps(summary, indent=1))
    if out:
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        json.dump({"summary": summary, "episodes": results}, open(out, "w"), indent=1, default=str)
    return summary, results


def summarize(results: list[dict], kind: str) -> dict:
    n = len(results)
    s = dict(kind=kind, episodes=n, success_rate=sum(r["success"] for r in results) / max(n, 1),
             aborted=sum(r["aborted"] is not None for r in results))
    if results and "n" in results[0]:
        by_n = {}
        for r in results:
            by_n.setdefault(r["n"], []).append(r)
        s["success_by_n"] = {k: sum(r["success"] for r in v) / len(v) for k, v in sorted(by_n.items())}
        s["count_exact"] = sum(r["count"] == r["n"] for r in results) / n
        s["count_error_mean"] = float(np.mean([r["count"] - r["n"] for r in results]))
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="checkpoint from ntp.train")
    ap.add_argument("--data", required=True, help="HDF5 file whose episodes give the tasks, seeds and task specs")
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--replay", action="store_true", help="replay the demo's API calls instead of the model")
    ap.add_argument("--eop-threshold", type=float, default=0.5)
    ap.add_argument("--api-budget", type=float, default=2.0, help="max API calls, as a multiple of the demo's")
    ap.add_argument("--render", action="store_true", help="open the MuJoCo viewer")
    ap.add_argument("--memory", choices=["none", "evomem"], default=None,
                    help="evomem: drive the 33-slot memory with live DINOv3+DeltaTok deltas "
                         "(needs a GPU; renders the agentview camera). default: as trained")
    ap.add_argument("--lag", type=int, default=None,
                    help="delta-token lag (default: the checkpoint's stored training lag)")
    ap.add_argument("--out", help="write per-episode results + summary as JSON")
    ap.add_argument("--episode", help="comma-separated file-order indices to roll out (0-based), e.g. 3 or 0,4")
    ap.add_argument("--record", help="save the rollout as mp4: a file path (single episode) or a directory")
    ap.add_argument("--pair", choices=["self", "task"], default=None,
                    help="task spec: the episode's own demo, or another demo of the same task (default: as trained)")
    ap.add_argument("--spec-data", nargs="+", help="extra demos to draw same-task specs from (e.g. X_test_spec.h5)")
    ap.add_argument("--adversarial-p", type=float, default=0.0,
                    help="probability of a random force on the objects after each release (paper §VII-A)")
    ap.add_argument("--adversarial-force", type=float, default=1.0,
                    help="std-dev (N) of the applied translational force")
    ap.add_argument("--adversarial-steps", type=int, default=25,
                    help="sim steps to let the scene settle after a disturbance")
    ap.add_argument("--adversarial-seed", type=int, default=0)
    args = ap.parse_args(argv)
    if not args.render:
        os.environ.setdefault("MUJOCO_GL", "egl")
    from .train import load_checkpoint
    _, _, extra = load_checkpoint(args.ckpt)     # lag/memory default to the training values
    memory = args.memory if args.memory is not None else str(extra.get("memory", "none"))
    lag = args.lag if args.lag is not None else int(extra.get("lag", 15))
    evaluate(args.ckpt, args.data, args.max_episodes, args.replay, args.render, args.eop_threshold,
             args.api_budget, args.out, memory=memory, lag=lag,
             pair=args.pair, spec_data=args.spec_data,
             episodes_filter=args.episode, record=args.record,
             adversarial_p=args.adversarial_p, adversarial_force=args.adversarial_force,
             adversarial_steps=args.adversarial_steps, adversarial_seed=args.adversarial_seed)


if __name__ == "__main__":
    main()
