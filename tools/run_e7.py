#!/usr/bin/env python3
"""Memory-component test (Tier A) — teacher-forced ablation of the three CVC memory components.

Splits the combined `no_deltas` variant into rolling lag delta pairs (ANCHOR_DELTA_SLOTS) and
per-API-call album pairs (ALBUM_DELTA_SLOTS), alongside the program history (HISTORY_SLOTS).
Inference only: existing checkpoints + cached validation samples, no training and no rollouts.

Standalone resumable state machine (own pidfile/status/logs, 1 worker), PID-scoped temp outputs
published atomically after validation.

Usage: python tools/run_e7.py [--status] [--dry-run] [--workers N]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

REPO = "/home/ramy/marcb/CountVonCount"
PY = f"{REPO}/.venv/bin/python"
W = "/mnt/data/ramy/cvc"
D = f"{W}/counting200/cvc_v3"
V2 = f"{W}/cvc_v2"
CK3 = f"{W}/checkpoints_v3"
CK2 = f"{W}/checkpoints_v2"
CKNTP = f"{W}/checkpoints_ntp/checkpoints"
AB = f"{W}/ablations"
ABCK = f"{AB}/checkpoints"
LOGS = f"{W}/e7_logs"
STATUS = f"{W}/e7_status.json"
PIDFILE = f"{W}/e7_runner.pid"
TAG = os.getpid()
COUNT_TASKS = ("button", "bowl", "pepper")
NTP_TASKS = ("stack", "sort")
E7_VARIANTS = ("full", "no_memory", "no_history", "no_anchor_deltas", "no_album_deltas")

_LOCK = threading.Lock()
_STATE = {}


def env():
    e = dict(os.environ)
    e.pop("HF_TOKEN", None)
    e.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
             HF_HOME=f"{REPO}/hf_cache", MUJOCO_GL="egl")
    return e


def alog(msg):
    line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    os.makedirs(LOGS, exist_ok=True)
    with open(f"{LOGS}/orchestrator.log", "a") as f:
        f.write(line + "\n")


def save_status(patch):
    with _LOCK:
        _STATE.update(patch)
        _STATE["updated"] = time.strftime("%F %T")
        tmp = STATUS + f".tmp.{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(_STATE, f, indent=1, default=str)
        os.replace(tmp, STATUS)


def valid_e7(path, n_models):
    try:
        d = json.load(open(path))
        assert len(d["models"]) >= n_models
        need = ("full", "no_memory", "no_history", "no_anchor_deltas", "no_album_deltas")
        n_full = 0
        for m in d["models"].values():
            assert "acc/prog" in m.get("full", {})
            if all("acc/prog" in m.get(v, {}) for v in need):
                n_full += 1
        # the NTP reference has no memory, so only the CVC models carry all five variants
        assert n_full >= n_models - 1
        return True
    except Exception:
        return False


def stage_for(task):
    out = f"{AB}/e7_{task}.json"
    tmp = f"{AB}/.tmp{TAG}_e7_{task}.json"
    if task in COUNT_TASKS:
        ckpts = [f"{CK3}/{task}_cvc_r{r}.pt.best" for r in (1, 2)] + \
                [f"{ABCK}/{task}_nodrop_r{r}.pt.best" for r in (1, 2)]
        data, lag, ntp, n = f"{D}/{task}_val50.h5", 25, f"{CK3}/{task}_ntp_r1.pt.best", 5
    else:
        ckpts = [f"{ABCK}/{task}_{arm}_r{r}.pt.best" for arm in ("drop", "nodrop") for r in (1, 2)] + \
                [f"{CK2}/{task}_cvc_r{r}.pt" for r in (1, 2)]
        data, lag, ntp, n = f"{V2}/{task}_test.h5", 15, f"{CKNTP}/{task}.pt", 7
    cmd = [PY, "tools/diagnose_cvc.py", "--ckpt", *ckpts, "--data", data,
           "--lag", str(lag), "--ntp", ntp, "--variants", *E7_VARIANTS, "--json-out", tmp]
    return {"name": f"e7_{task}", "cmd": cmd, "out": out, "tmp": tmp, "n": n}


def run_stage(s):
    logpath = f"{LOGS}/stage_{s['name']}.log"
    for attempt in range(1, 4):
        if valid_e7(s["out"], s["n"]):
            return "skipped"
        alog(f"{s['name']}: attempt {attempt}")
        os.makedirs(LOGS, exist_ok=True)
        try:
            with open(logpath, "a") as f:
                f.write(f"\n=== {time.strftime('%F %T')} === {' '.join(s['cmd'])}\n")
                f.flush()
                r = subprocess.run(s["cmd"], cwd=REPO, env=env(), stdout=f,
                                   stderr=subprocess.STDOUT)
            if r.returncode != 0:
                raise RuntimeError(f"exit {r.returncode}")
        except Exception as e:
            with open(logpath, "a") as f:
                f.write(f"\n!!! attempt {attempt} failed: {type(e).__name__}: {e}\n")
        if valid_e7(s["tmp"], s["n"]):
            os.replace(s["tmp"], s["out"])
            alog(f"{s['name']}: OK")
            return "ok"
        time.sleep(30 * 2 ** (attempt - 1))
    alog(f"{s['name']}: FAILED")
    return "failed"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    os.makedirs(LOGS, exist_ok=True)
    stages = [stage_for(t) for t in COUNT_TASKS + NTP_TASKS]

    if args.status:
        print(json.dumps(json.load(open(STATUS)) if os.path.isfile(STATUS)
                         else {"error": "no status yet"}, indent=1))
        return
    if args.dry_run:
        for s in stages:
            print(f"{s['name']:16s} {'DONE' if valid_e7(s['out'], s['n']) else 'TODO'}")
        return

    if os.path.isfile(PIDFILE):
        try:
            old = int(open(PIDFILE).read().strip())
            if old != os.getpid() and os.path.exists(f"/proc/{old}"):
                alog(f"another component-test runner is alive (pid {old}); exiting")
                return
        except (ValueError, OSError):
            pass
    with open(PIDFILE, "w") as f:
        f.write(str(os.getpid()))

    save_status({"pid": os.getpid(), "started": time.strftime("%F %T"),
                 "finished": False, "workers": args.workers,
                 "config": {"variants": list(E7_VARIANTS)}, "stages": {}})
    alog(f"COMPONENT-TEST ORCHESTRATOR START pid={os.getpid()} workers={args.workers} stages={len(stages)}")

    todo = [s for s in stages if not valid_e7(s["out"], s["n"])]
    results = {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_stage, s): s for s in todo}
        for fut in as_completed(futs):
            s = futs[fut]
            try:
                results[s["name"]] = fut.result()
            except Exception as e:
                results[s["name"]] = "crashed"
                alog(f"{s['name']}: CRASHED {type(e).__name__}: {e}")
            save_status({"stages": dict(results)})

    failed = [s["name"] for s in stages if not valid_e7(s["out"], s["n"])]
    save_status({"finished": True, "failed": failed})
    alog(f"ORCHESTRATOR DONE; failed={failed}")
    try:
        os.remove(PIDFILE)
    except OSError:
        pass


if __name__ == "__main__":
    main()
