#!/usr/bin/env python3
"""Train + evaluate recipe-v2 CVC cleanup models (0.15/0.15 dropout), 2 seeds.

Standalone resumable state machine with its own status/pidfile/logs so it can run alongside the
the ablation orchestrator. Same guardrails: offline HF env, PID-scoped temp outputs published
atomically only after content validation, exact-PID liveness, per-stage retries.

Usage:
    python tools/run_cleanup_v2.py --workers 1
    python tools/run_cleanup_v2.py --status
    python tools/run_cleanup_v2.py --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Callable

REPO = "/home/ramy/marcb/CountVonCount"
PY = f"{REPO}/.venv/bin/python"
W = "/mnt/data/ramy/cvc"
V2 = f"{W}/cvc_v2"
CK = f"{W}/ablations/checkpoints"
OUT = f"{W}/ablations"
LOGS = f"{W}/cleanup_v2_logs"
STATUS = f"{W}/cleanup_v2_status.json"
PIDFILE = f"{W}/cleanup_v2_runner.pid"
EPOCHS, LAG, DROP, EVAL_EPISODES = 50, 15, 0.15, 50
MAX_ATTEMPTS = 3
TAG = os.getpid()


@dataclass
class Stage:
    name: str
    cmd: list[str]
    validator: Callable[[bool], bool]   # True -> validate temp paths
    publish: Callable[[], None]
    target: str

    def done(self) -> bool:
        return self.validator(False)


def env():
    e = dict(os.environ)
    e.pop("HF_TOKEN", None)
    e.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
             HF_HOME=f"{REPO}/hf_cache", MUJOCO_GL="egl")
    return e


def sh(cmd, logpath):
    os.makedirs(os.path.dirname(logpath), exist_ok=True)
    with open(logpath, "a") as out:
        out.write(f"\n=== {time.strftime('%F %T')} === {' '.join(cmd)}\n")
        out.flush()
        r = subprocess.run(cmd, cwd=REPO, env=env(), stdout=out, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise RuntimeError(f"exit {r.returncode}: {' '.join(cmd[:8])} ... (see {logpath})")


def alog(msg):
    line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    os.makedirs(LOGS, exist_ok=True)
    with open(f"{LOGS}/orchestrator.log", "a") as f:
        f.write(line + "\n")


_LOCK = threading.Lock()
_STATE = {}


def save_status(patch):
    with _LOCK:
        _STATE.update(patch)
        _STATE["updated"] = time.strftime("%F %T")
        tmp = STATUS + f".tmp.{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(_STATE, f, indent=1, default=str)
        os.replace(tmp, STATUS)


def valid_ckpt(ck, best, dropout):
    try:
        import torch
        a = torch.load(ck, map_location="cpu", weights_only=True)["extra"]
        b = torch.load(best, map_location="cpu", weights_only=True)["extra"]
        assert abs(float(a["context_dropout"]) - dropout) < 1e-9
        assert abs(float(b["history_dropout"]) - dropout) < 1e-9
        assert a["memory"] == "evomem" and a["lag"] == LAG and "best_epoch" in b
        return True
    except Exception:
        return False


def valid_eval(path, n_eps):
    try:
        d = json.load(open(path))
        s = d["summary"]
        assert len(d["episodes"]) == n_eps == s["episodes"]
        assert isinstance(s["success_rate"], (int, float)) and 0 <= s["success_rate"] <= 1
        assert s.get("pair") == "self" and abs(float(s.get("adversarial_p", -1))) < 1e-9
        return True
    except Exception:
        return False


def make_stages():
    stages = []
    for r in (1, 2):
        ck = f"{CK}/cleanup_drop_r{r}.pt"
        tmp = f"{CK}/.tmp{TAG}_cleanup_drop_r{r}.pt"
        cmd = [PY, "-m", "ntp.train", "--data", f"{V2}/cleanup_train.h5",
               "--val-data", f"{V2}/cleanup_test.h5", "--epochs", str(EPOCHS),
               "--memory", "evomem", "--lag", str(LAG),
               "--delta-cache", f"{V2}/cleanup_train.h5,{V2}/cleanup_test.h5",
               "--seed", str(r - 1), "--context-dropout", str(DROP),
               "--history-dropout", str(DROP), "--clip-grad", "1.0", "--out", tmp]
        stages.append(Stage(
            f"train_cleanup_r{r}", cmd,
            lambda t=False, c=ck, x=tmp: valid_ckpt(x if t else c, (x if t else c) + ".best", DROP),
            lambda x=tmp, c=ck: (os.replace(x, c), os.replace(x + ".best", c + ".best")),
            f"{ck} (+.best)"))
    for r in (1, 2):
        out = f"{OUT}/evals_cleanup_drop_r{r}_test.json"
        tmp = f"{OUT}/.tmp{TAG}_evals_cleanup_drop_r{r}_test.json"
        cmd = [PY, "-m", "ntp.rollout", "--ckpt", f"{CK}/cleanup_drop_r{r}.pt.best",
               "--data", f"{V2}/cleanup_test.h5", "--memory", "evomem", "--lag", str(LAG),
               "--pair", "self", "--max-episodes", str(EVAL_EPISODES), "--out", tmp]
        stages.append(Stage(
            f"eval_cleanup_r{r}", cmd,
            lambda t=False, o=out, x=tmp: valid_eval(x if t else o, EVAL_EPISODES),
            lambda x=tmp, o=out: os.replace(x, o), out))
    return stages


def run_stage(s):
    logpath = f"{LOGS}/stage_{s.name}.log"
    for attempt in range(1, MAX_ATTEMPTS + 1):
        if s.done():
            return "skipped"
        alog(f"{s.name}: attempt {attempt} -> {s.target}")
        try:
            sh(s.cmd, logpath)
        except Exception as e:
            with open(logpath, "a") as f:
                f.write(f"\n!!! attempt {attempt} failed: {type(e).__name__}: {e}\n")
        if s.validator(True):
            s.publish()
            if s.done():
                alog(f"{s.name}: OK")
                return "ok"
        time.sleep(min(30 * 2 ** (attempt - 1), 300))
    alog(f"{s.name}: FAILED after {MAX_ATTEMPTS} attempts")
    return "failed"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    os.makedirs(CK, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(LOGS, exist_ok=True)

    if args.status:
        print(json.dumps(json.load(open(STATUS)) if os.path.isfile(STATUS)
                         else {"error": "no status yet"}, indent=1))
        return

    stages = make_stages()
    if args.dry_run:
        for s in stages:
            print(f"{s.name:20s} {'DONE' if s.done() else 'TODO'}  {s.target}")
        return

    if os.path.isfile(PIDFILE):
        try:
            old = int(open(PIDFILE).read().strip())
            if old != os.getpid() and os.path.exists(f"/proc/{old}"):
                alog(f"another cleanup runner is alive (pid {old}); exiting")
                return
        except (ValueError, OSError):
            pass
    with open(PIDFILE, "w") as f:
        f.write(str(os.getpid()))

    save_status({"pid": os.getpid(), "started": time.strftime("%F %T"),
                 "finished": False, "workers": args.workers,
                 "config": {"epochs": EPOCHS, "lag": LAG, "dropout": DROP,
                            "eval_episodes": EVAL_EPISODES}, "stages": {}})
    alog(f"CLEANUP-V2 ORCHESTRATOR START pid={os.getpid()} workers={args.workers} stages={len(stages)}")

    # Two phases: trainings first, then evals (evals depend on the checkpoints).
    for phase, group in (("train", stages[:2]), ("eval", stages[2:])):
        todo = [s for s in group if not s.done()]
        alog(f"phase '{phase}': {len(todo)}/{len(group)} stages to run")
        save_status({"phase": phase})
        results = {}
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(run_stage, s): s for s in todo}
            for fut in as_completed(futs):
                s = futs[fut]
                try:
                    results[s.name] = fut.result()
                except Exception as e:
                    results[s.name] = "crashed"
                    alog(f"{s.name}: CRASHED {type(e).__name__}: {e}")
                save_status({"stages": {**_STATE.get("stages", {}), **results}})
        alog(f"phase '{phase}' complete: {results}")

    failed = [s.name for s in stages if not s.done()]
    save_status({"finished": True, "phase": "done", "failed": failed})
    alog(f"ORCHESTRATOR DONE; failed={failed}")
    try:
        os.remove(PIDFILE)
    except OSError:
        pass


if __name__ == "__main__":
    main()
