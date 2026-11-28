#!/usr/bin/env python3
"""Retry the two sorting adversarial p=0.25 evals that failed before the qfrc_applied fix.

Standalone resumable state machine: own status/pidfile, 1 worker, PID-scoped temp outputs
published atomically only after validation. Reuses the exact adversarial eval commands from
run_ablations.py.

Usage: python tools/retry_adv_sort.py [--status] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_ablations import AB, CK2, LOGS, PY, V2, W, env, valid_eval  # noqa: E402

STATUS = f"{W}/retry_adv_sort_status.json"
PIDFILE = f"{W}/retry_adv_sort_runner.pid"
TAG = os.getpid()
STAGES = [
    ("sort_cvc_r1_p25", f"{CK2}/sort_cvc_r1.pt", "evomem"),
    ("sort_cvc_r2_p25", f"{CK2}/sort_cvc_r2.pt", "evomem"),
]
_LOCK = threading.Lock()
_STATE = {}


def alog(msg):
    line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    os.makedirs(LOGS, exist_ok=True)
    with open(f"{LOGS}/retry_adv_sort.log", "a") as f:
        f.write(line + "\n")


def save_status(patch):
    with _LOCK:
        _STATE.update(patch)
        _STATE["updated"] = time.strftime("%F %T")
        tmp = STATUS + f".tmp.{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(_STATE, f, indent=1, default=str)
        os.replace(tmp, STATUS)


def run_stage(name, ckpt, memory):
    out = f"{AB}/e6_adv_{name}.json"
    tmp = f"{AB}/.tmp{TAG}_e6_adv_{name}.json"
    logpath = f"{LOGS}/stage_retry_{name}.log"
    cmd = [PY, "-m", "ntp.rollout", "--ckpt", ckpt, "--data", f"{V2}/sort_test.h5",
           "--memory", memory, "--lag", "15", "--pair", "self",
           "--max-episodes", "50", "--adversarial-p", "0.25",
           "--adversarial-seed", "0", "--out", tmp]
    for attempt in range(1, 4):
        if valid_eval(out, 50, adv_p=0.25, pair="self"):
            return "skipped"
        alog(f"{name}: attempt {attempt}")
        try:
            import subprocess
            os.makedirs(os.path.dirname(logpath), exist_ok=True)
            with open(logpath, "a") as f:
                f.write(f"\n=== {time.strftime('%F %T')} === {' '.join(cmd)}\n")
                f.flush()
                r = subprocess.run(cmd, cwd="/home/ramy/marcb/CountVonCount",
                                   env=env(), stdout=f, stderr=subprocess.STDOUT)
            if r.returncode != 0:
                raise RuntimeError(f"exit {r.returncode}")
        except Exception as e:
            with open(logpath, "a") as f:
                f.write(f"\n!!! attempt {attempt} failed: {type(e).__name__}: {e}\n")
        if valid_eval(tmp, 50, adv_p=0.25, pair="self"):
            os.replace(tmp, out)
            alog(f"{name}: OK")
            return "ok"
        time.sleep(30 * 2 ** (attempt - 1))
    alog(f"{name}: FAILED")
    return "failed"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.status:
        print(json.dumps(json.load(open(STATUS)) if os.path.isfile(STATUS)
                         else {"error": "no status yet"}, indent=1))
        return
    if args.dry_run:
        for name, ck, mem in STAGES:
            print(f"{name:20s} {'DONE' if valid_eval(f'{AB}/e6_adv_{name}.json', 50, adv_p=0.25, pair='self') else 'TODO'}")
        return

    if os.path.isfile(PIDFILE):
        try:
            old = int(open(PIDFILE).read().strip())
            if old != os.getpid() and os.path.exists(f"/proc/{old}"):
                alog(f"another retry runner alive (pid {old}); exiting")
                return
        except (ValueError, OSError):
            pass
    with open(PIDFILE, "w") as f:
        f.write(str(os.getpid()))

    save_status({"pid": os.getpid(), "started": time.strftime("%F %T"),
                 "finished": False, "stages": {}})
    alog(f"RETRY ORCHESTRATOR START pid={os.getpid()} stages={len(STAGES)}")
    results = {}
    for name, ck, mem in STAGES:
        results[name] = run_stage(name, ck, mem)
        save_status({"stages": dict(results)})
    failed = [n for n, v in results.items() if v != "ok" and v != "skipped"]
    save_status({"finished": True, "failed": failed})
    alog(f"ORCHESTRATOR DONE; failed={failed}")
    try:
        os.remove(PIDFILE)
    except OSError:
        pass


if __name__ == "__main__":
    main()
