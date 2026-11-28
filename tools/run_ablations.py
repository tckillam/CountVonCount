#!/usr/bin/env python3
"""Ablation orchestrator: E1 (dropout A/B), E3 (teacher-forced shortcut test), E4 (analysis),
E6 (pair=task + adversarial). RS1 only; resumable state machine, no shell state.

Guardrails carried over from the earlier pipeline runs:
  * every subprocess has HF_TOKEN removed and an offline HF env (the stray ~/.bashrc token is
    expired and makes gated DINOv3 return 401);
  * absolute paths, cwd=REPO, a per-stage log, no reliance on the caller's shell;
  * outputs go to a PID-scoped temp path and are os.replace()d only after validation, so a
    killed or duplicated process can never leave a half-written JSON/checkpoint looking "done";
  * done() validates content (episode counts, summary keys, checkpoint extras), not existence;
  * every rollout has explicit --memory/--lag/--pair and uses a .best checkpoint;
  * fixed lags (counting 25, stacking/sorting 15) -- no delta-lag re-probing;
  * a bounded worker pool per phase, per-stage retries with backoff, atomic status + pidfile,
    and exact-PID liveness checks (no pgrep -f self-match).

Usage:
    python tools/run_ablations.py --workers 3
    python tools/run_ablations.py --status
    python tools/run_ablations.py --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Callable

REPO = "/home/ramy/marcb/CountVonCount"
PY = f"{REPO}/.venv/bin/python"
W = "/mnt/data/ramy/cvc"
D = f"{W}/counting200/cvc_v3"                 # image-free 200-ep counting sets (lag 25)
V2 = f"{W}/cvc_v2"                            # wave-1 1:1 sets (lag 15, merged moves)
CK3 = f"{W}/checkpoints_v3"                   # 12 scale-up .pt + .pt.best
CK2 = f"{W}/checkpoints_v2"                   # wave-1 CVC checkpoints
CKNTP = f"{W}/checkpoints_ntp/checkpoints"    # published baseline NTP checkpoints
AB = f"{W}/ablations"
CKAB = f"{AB}/checkpoints"
LOGS = f"{W}/ablation_logs"
STATUS = f"{W}/ablation_status.json"
PIDFILE = f"{W}/ablation_runner.pid"
COUNT_TASKS = ("button", "bowl", "pepper")
NTP_TASKS = ("stack", "sort")
NTP_EVAL_EPISODES = 50       # sort_test has 100; all arms use the same first 50
COUNT_EPOCHS = 100           # matches the recipe-v2 scale-up trainings (200 ep, ~2k samples)
NTP_KIND_EPOCHS = 50         # matches wave-1 (1k/500 ep, ~35-40k samples: ~22 s/epoch)
MAX_ATTEMPTS = 3


# ------------------------------------------------------------------------------------------------
# validation helpers (operate on a path; return False on any doubt)
# ------------------------------------------------------------------------------------------------

def valid_eval(path: str, n_eps: int, adv_p: float | None = None,
               pair: str | None = None) -> bool:
    try:
        d = json.load(open(path))
        s = d["summary"]
        assert len(d["episodes"]) == n_eps and s["episodes"] == n_eps
        assert isinstance(s["success_rate"], (int, float)) and 0 <= s["success_rate"] <= 1
        assert "success_by_n" in s or "kind" in s
        if adv_p is not None:
            assert abs(float(s.get("adversarial_p", -1)) - adv_p) < 1e-9
        if pair is not None:
            assert s.get("pair") == pair
        return True
    except Exception:
        return False


def valid_ckpt(ck: str, best: str, dropout: float) -> bool:
    try:
        import torch
        a = torch.load(ck, map_location="cpu", weights_only=True)["extra"]
        b = torch.load(best, map_location="cpu", weights_only=True)["extra"]
        assert abs(float(a["context_dropout"]) - dropout) < 1e-9
        assert abs(float(a["history_dropout"]) - dropout) < 1e-9
        assert a["memory"] == "evomem" and "best_epoch" in b
        return True
    except Exception:
        return False


def valid_diag(path: str, n_models: int) -> bool:
    try:
        d = json.load(open(path))
        assert len(d["models"]) >= n_models
        n_full = 0
        for m in d["models"].values():
            assert "full" in m and "acc/prog" in m["full"]
            # the optional NTP reference is scored on full + spec_from_other_ep only
            if set(("full", "no_memory", "no_deltas", "no_history", "no_states")) <= set(m):
                n_full += 1
        assert n_full >= n_models - 1
        return True
    except Exception:
        return False


def valid_analysis(md: str, js: str) -> bool:
    try:
        d = json.load(open(js))
        assert "e1" in d and "e3" in d and "e4" in d and "e6" in d
        return os.path.getsize(md) > 500
    except Exception:
        return False


# ------------------------------------------------------------------------------------------------
# stage model
# ------------------------------------------------------------------------------------------------

@dataclass
class Stage:
    name: str
    cmd: list[str]
    validator: Callable[[bool], bool]   # True -> validate the temp paths, False -> final paths
    publish: Callable[[], None]         # atomically publish temp -> final
    group: str
    target: str

    def done(self) -> bool:
        return self.validator(False)


def env():
    e = dict(os.environ)
    e.pop("HF_TOKEN", None)
    e.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
             HF_HOME=f"{REPO}/hf_cache", MUJOCO_GL="egl")
    return e


def sh(cmd: list[str], logpath: str) -> None:
    os.makedirs(os.path.dirname(logpath), exist_ok=True)
    with open(logpath, "a") as out:
        out.write(f"\n=== {time.strftime('%F %T')} === {' '.join(cmd)}\n")
        out.flush()
        r = subprocess.run(cmd, cwd=REPO, env=env(), stdout=out, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise RuntimeError(f"exit {r.returncode}: {' '.join(cmd[:8])} ... (see {logpath})")


def alog(msg: str) -> None:
    line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    os.makedirs(LOGS, exist_ok=True)
    with open(f"{LOGS}/orchestrator.log", "a") as f:
        f.write(line + "\n")


_STATUS_LOCK = threading.Lock()
STATUS_STATE: dict = {}


def save_status(patch: dict) -> None:
    """Atomic status write: never leave a torn JSON for the health monitor."""
    with _STATUS_LOCK:
        STATUS_STATE.update(patch)
        STATUS_STATE["updated"] = time.strftime("%F %T")
        tmp = STATUS + f".tmp.{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(STATUS_STATE, f, indent=1, default=str)
        os.replace(tmp, STATUS)


def run_stage(stage: Stage) -> str:
    logpath = f"{LOGS}/stage_{stage.name}.log"
    for attempt in range(1, MAX_ATTEMPTS + 1):
        if stage.done():
            return "skipped"
        alog(f"{stage.name}: attempt {attempt} -> {stage.target}")
        try:
            sh(stage.cmd, logpath)
        except Exception as e:
            with open(logpath, "a") as f:
                f.write(f"\n!!! attempt {attempt} failed: {type(e).__name__}: {e}\n")
        if stage.validator(True):
            stage.publish()
            if stage.done():
                alog(f"{stage.name}: OK")
                save_status({"stages": {**STATUS_STATE.get("stages", {}), stage.name: "ok"}})
                return "ok"
        time.sleep(min(30 * 2 ** (attempt - 1), 300))
    alog(f"{stage.name}: FAILED after {MAX_ATTEMPTS} attempts")
    save_status({"stages": {**STATUS_STATE.get("stages", {}), stage.name: "failed"}})
    return "failed"


# ------------------------------------------------------------------------------------------------
# stage construction (factories: each closure binds its own values, no loop-variable late binding)
# ------------------------------------------------------------------------------------------------

def make_stages() -> list[Stage]:
    stages: list[Stage] = []
    tag = os.getpid()

    def add(name, cmd, validator, publish, group, target):
        stages.append(Stage(name, cmd, validator, publish, group, target))

    # -- E1: trainings ---------------------------------------------------------------------
    for task in COUNT_TASKS:
        for r in (1, 2):
            ck = f"{CKAB}/{task}_nodrop_r{r}.pt"
            tmp = f"{CKAB}/.tmp{tag}_{task}_nodrop_r{r}.pt"
            cmd = [PY, "-m", "ntp.train", "--data", f"{D}/{task}_train200.h5",
                   "--val-data", f"{D}/{task}_val50.h5", "--epochs", str(COUNT_EPOCHS),
                   "--memory", "evomem", "--lag", "25",
                   "--delta-cache", f"{D}/{task}_train200.h5,{D}/{task}_val50.h5",
                   "--seed", str(r - 1), "--context-dropout", "0", "--history-dropout", "0",
                   "--clip-grad", "1.0", "--out", tmp]
            add(f"E1_train_{task}_nodrop_r{r}", cmd,
                lambda t=False, c=ck, x=tmp: valid_ckpt(x if t else c, (x if t else c) + ".best", 0.0),
                lambda x=tmp, c=ck: (os.replace(x, c), os.replace(x + ".best", c + ".best")),
                "train", f"{ck} (+.best)")
    for task in NTP_TASKS:
        for arm, drop in (("drop", 0.15), ("nodrop", 0.0)):
            for r in (1, 2):
                ck = f"{CKAB}/{task}_{arm}_r{r}.pt"
                tmp = f"{CKAB}/.tmp{tag}_{task}_{arm}_r{r}.pt"
                cmd = [PY, "-m", "ntp.train", "--data", f"{V2}/{task}_train.h5",
                       "--val-data", f"{V2}/{task}_test.h5", "--epochs", str(NTP_KIND_EPOCHS),
                       "--memory", "evomem", "--lag", "15",
                       "--delta-cache", f"{V2}/{task}_train.h5,{V2}/{task}_test.h5",
                       "--seed", str(r - 1), "--context-dropout", str(drop),
                       "--history-dropout", str(drop), "--clip-grad", "1.0", "--out", tmp]
                add(f"E1_train_{task}_{arm}_r{r}", cmd,
                    lambda t=False, c=ck, x=tmp, d=drop: valid_ckpt(
                        x if t else c, (x if t else c) + ".best", d),
                    lambda x=tmp, c=ck: (os.replace(x, c), os.replace(x + ".best", c + ".best")),
                    "train", f"{ck} (+.best)")

    # -- E1: closed-loop evals --------------------------------------------------------------
    for task in COUNT_TASKS:
        for r in (1, 2):
            for split, n_eps in (("val50", 50), ("ood", 10)):
                out = f"{AB}/evals_{task}_nodrop_r{r}_{split}.json"
                tmp = f"{AB}/.tmp{tag}_evals_{task}_nodrop_r{r}_{split}.json"
                cmd = [PY, "-m", "ntp.rollout", "--ckpt", f"{CKAB}/{task}_nodrop_r{r}.pt.best",
                       "--data", f"{D}/{task}_{split}.h5", "--memory", "evomem", "--lag", "25",
                       "--pair", "self", "--out", tmp]
                add(f"E1_eval_{task}_nodrop_r{r}_{split}", cmd,
                    lambda t=False, o=out, x=tmp, n=n_eps: valid_eval(x if t else o, n, pair="self"),
                    lambda x=tmp, o=out: os.replace(x, o), "eval", out)
    for task in NTP_TASKS:
        for arm in ("drop", "nodrop"):
            for r in (1, 2):
                out = f"{AB}/evals_{task}_{arm}_r{r}_test.json"
                tmp = f"{AB}/.tmp{tag}_evals_{task}_{arm}_r{r}_test.json"
                cmd = [PY, "-m", "ntp.rollout", "--ckpt", f"{CKAB}/{task}_{arm}_r{r}.pt.best",
                       "--data", f"{V2}/{task}_test.h5", "--memory", "evomem", "--lag", "15",
                       "--pair", "self", "--max-episodes", str(NTP_EVAL_EPISODES), "--out", tmp]
                add(f"E1_eval_{task}_{arm}_r{r}_test", cmd,
                    lambda t=False, o=out, x=tmp: valid_eval(x if t else o, NTP_EVAL_EPISODES, pair="self"),
                    lambda x=tmp, o=out: os.replace(x, o), "eval", out)

    # -- E3: teacher-forced diagnosis -------------------------------------------------------
    for task in COUNT_TASKS:
        ckpts = [f"{CK3}/{task}_cvc_r{r}.pt.best" for r in (1, 2)] + \
                [f"{CKAB}/{task}_nodrop_r{r}.pt.best" for r in (1, 2)]
        out = f"{AB}/e3_{task}.json"
        cmd = [PY, "tools/diagnose_cvc.py", "--ckpt", *ckpts, "--data", f"{D}/{task}_val50.h5",
               "--lag", "25", "--ntp", f"{CK3}/{task}_ntp_r1.pt.best",
               "--positions", "--first-step", "--json-out", out]
        add(f"E3_diag_{task}", cmd,
            lambda t=False, o=out: valid_diag(o, 5), lambda: None, "eval", out)
    for task in NTP_TASKS:
        ckpts = [f"{CKAB}/{task}_{arm}_r{r}.pt.best" for arm in ("drop", "nodrop") for r in (1, 2)] + \
                [f"{CK2}/{task}_cvc_r{r}.pt" for r in (1, 2)]
        out = f"{AB}/e3_{task}.json"
        cmd = [PY, "tools/diagnose_cvc.py", "--ckpt", *ckpts, "--data", f"{V2}/{task}_test.h5",
               "--lag", "15", "--ntp", f"{CKNTP}/{task}.pt",
               "--positions", "--first-step", "--json-out", out]
        add(f"E3_diag_{task}", cmd,
            lambda t=False, o=out: valid_diag(o, 7), lambda: None, "eval", out)

    # -- E6a: pair=task on the 12 scale-up models ------------------------------------------
    for task in COUNT_TASKS:
        for m in ("cvc", "ntp"):
            for r in (1, 2):
                out = f"{AB}/e6_pairtask_{task}_{m}_r{r}_val50.json"
                tmp = f"{AB}/.tmp{tag}_e6_pairtask_{task}_{m}_r{r}_val50.json"
                cmd = [PY, "-m", "ntp.rollout", "--ckpt", f"{CK3}/{task}_{m}_r{r}.pt.best",
                       "--data", f"{D}/{task}_val50.h5", "--pair", "task",
                       "--spec-data", f"{D}/{task}_train200.h5",
                       "--memory", "evomem" if m == "cvc" else "none", "--lag", "25", "--out", tmp]
                add(f"E6_pairtask_{task}_{m}_r{r}", cmd,
                    lambda t=False, o=out, x=tmp: valid_eval(x if t else o, 50, pair="task"),
                    lambda x=tmp, o=out: os.replace(x, o), "eval", out)

    # -- E6b: adversarial (p=0 control and p=0.25), stacking + sorting --------------------
    for task in NTP_TASKS:
        models = [(f"cvc_r{r}", f"{CK2}/{task}_cvc_r{r}.pt", "evomem") for r in (1, 2)] + \
                 [("ntp", f"{CKNTP}/{task}.pt", "none")]
        for label, ck, mem in models:
            for p in (0.0, 0.25):
                out = f"{AB}/e6_adv_{task}_{label}_p{int(p * 100)}.json"
                tmp = f"{AB}/.tmp{tag}_e6_adv_{task}_{label}_p{int(p * 100)}.json"
                cmd = [PY, "-m", "ntp.rollout", "--ckpt", ck, "--data", f"{V2}/{task}_test.h5",
                       "--memory", mem, "--lag", "15", "--pair", "self",
                       "--max-episodes", str(NTP_EVAL_EPISODES),
                       "--adversarial-p", str(p), "--adversarial-seed", "0", "--out", tmp]
                add(f"E6_adv_{task}_{label}_p{int(p * 100)}", cmd,
                    lambda t=False, o=out, x=tmp, pp=p: valid_eval(
                        x if t else o, NTP_EVAL_EPISODES, adv_p=pp, pair="self"),
                    lambda x=tmp, o=out: os.replace(x, o), "eval", out)

    # -- E4: component <-> counting analysis (runs last) ----------------------------------
    md, js = f"{AB}/e4_analysis.md", f"{AB}/e4_analysis.json"
    add("E4_analysis", [PY, "tools/ablation_e4.py", "--ab", AB, "--w", W,
                        "--out-md", md, "--out-json", js],
        lambda t=False, m=md, j=js: valid_analysis(m, j), lambda: None, "analysis", md)
    return stages


# ------------------------------------------------------------------------------------------------
# runner
# ------------------------------------------------------------------------------------------------

def run_phase(name: str, stages: list[Stage], workers: int) -> dict:
    todo = [s for s in stages if not s.done()]
    alog(f"phase '{name}': {len(todo)}/{len(stages)} stages to run, {workers} workers")
    save_status({"phase": name, "phase_total": len(stages), "phase_done": len(stages) - len(todo)})
    results = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_stage, s): s for s in todo}
        for fut in as_completed(futs):
            s = futs[fut]
            try:
                results[s.name] = fut.result()
            except Exception as e:                       # never lose the whole phase to one stage
                results[s.name] = "crashed"
                alog(f"{s.name}: CRASHED {type(e).__name__}: {e}")
            save_status({"phase_done": len(stages) - len([x for x in stages if not x.done()]),
                         "stages": {**STATUS_STATE.get("stages", {}), **results}})
    bad = [k for k, v in results.items() if v not in ("ok", "skipped")]
    alog(f"phase '{name}' complete: {len(results) - len(bad)} ok, {len(bad)} failed {bad}")
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    os.makedirs(AB, exist_ok=True)
    os.makedirs(CKAB, exist_ok=True)
    os.makedirs(LOGS, exist_ok=True)

    if args.status:
        print(json.dumps(json.load(open(STATUS)) if os.path.isfile(STATUS)
                         else {"error": "no status yet"}, indent=1))
        return

    stages = make_stages()
    if args.dry_run:
        for s in stages:
            print(f"{s.group:8s} {s.name:40s} {'DONE' if s.done() else 'TODO'}  {s.target}")
        print(f"{len(stages)} stages total")
        return

    # Exact-PID guard: refuse to start if another runner is alive (no pgrep -f self-match).
    if os.path.isfile(PIDFILE):
        try:
            old = int(open(PIDFILE).read().strip())
            if old != os.getpid() and os.path.exists(f"/proc/{old}"):
                alog(f"another runner is alive (pid {old}); exiting")
                return
        except (ValueError, OSError):
            pass
    with open(PIDFILE, "w") as f:
        f.write(str(os.getpid()))

    save_status({"pid": os.getpid(), "started": time.strftime("%F %T"),
                 "workers": args.workers, "finished": False,
                 "config": {"counting_lag": 25, "ntp_kind_lag": 15,
                            "counting_epochs": COUNT_EPOCHS, "ntp_kind_epochs": NTP_KIND_EPOCHS,
                            "ntp_eval_episodes": NTP_EVAL_EPISODES,
                            "dropout_arms": {"drop": 0.15, "nodrop": 0.0},
                            "adversarial_p": [0.0, 0.25]},
                 "stages": {}})
    alog(f"ABLATION ORCHESTRATOR START pid={os.getpid()} workers={args.workers} stages={len(stages)}")

    phases = [
        ("E1-train", [s for s in stages if s.group == "train"]),
        ("E1/E3/E6", [s for s in stages if s.group == "eval"]),
        ("E4-analysis", [s for s in stages if s.group == "analysis"]),
    ]
    for name, group in phases:
        run_phase(name, group, args.workers)

    failed = [s.name for s in stages if not s.done()]
    save_status({"finished": True, "phase": "done", "failed": failed})
    alog(f"ORCHESTRATOR DONE; {len(stages) - len(failed)}/{len(stages)} stages complete; "
         f"failed={failed}")
    try:
        os.remove(PIDFILE)
    except OSError:
        pass


if __name__ == "__main__":
    main()
