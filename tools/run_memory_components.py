#!/usr/bin/env python3
"""Trained single-component memory study (button + bowl).

Trains CVC models with exactly one active memory slot group (states / deltas / history),
two seeds per task, then evaluates every checkpoint on the same ID val50 and OOD sets as
the published full-memory models. RS1 only; no new data, fixed lag 25, no re-probing.

Resumable state machine: exact-PID liveness guard, offline HF env, per-stage logs,
PID-scoped temp outputs published atomically only after content validation.

Usage:
    python tools/run_memory_components.py --dry-run
    python tools/run_memory_components.py --status
    python tools/run_memory_components.py [--workers 1]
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
D = f"{W}/counting200/cvc_v3"
MC = f"{W}/memory_components"
CK = f"{MC}/checkpoints"
OUT = f"{MC}/evals"
LOGS = f"{MC}/logs"
STATUS = f"{MC}/status.json"
PIDFILE = f"{MC}/runner.pid"
REPORT_MD = f"{MC}/e_memory_components.md"
REPORT_JSON = f"{MC}/e_memory_components.json"
REF = f"{REPO}/results/cvc/latest"
TAG = os.getpid()

TASKS = ("button", "bowl")
ARMS = ("states", "deltas", "history")
SEEDS = (0, 1)
SPLITS = {"val50": 50, "ood": 10}
MAX_ATTEMPTS = 3
DROPOUT = 0.15


# ------------------------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------------------------

def env():
    e = dict(os.environ)
    e.pop("HF_TOKEN", None)          # stray ~/.bashrc token is expired and breaks gated DINOv3
    e.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
             HF_HOME=f"{REPO}/hf_cache", MUJOCO_GL="egl")
    return e


def alog(msg):
    line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    os.makedirs(LOGS, exist_ok=True)
    with open(f"{LOGS}/orchestrator.log", "a") as f:
        f.write(line + "\n")


_STATUS_LOCK = threading.Lock()
STATUS_STATE = {}


def save_status(patch):
    with _STATUS_LOCK:
        STATUS_STATE.update(patch)
        STATUS_STATE["updated"] = time.strftime("%F %T")
        os.makedirs(MC, exist_ok=True)
        tmp = STATUS + f".tmp.{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(STATUS_STATE, f, indent=1, default=str)
        os.replace(tmp, STATUS)


def sh(cmd, logpath):
    os.makedirs(os.path.dirname(logpath), exist_ok=True)
    with open(logpath, "a") as out:
        out.write(f"\n=== {time.strftime('%F %T')} === {' '.join(cmd)}\n")
        out.flush()
        r = subprocess.run(cmd, cwd=REPO, env=env(), stdout=out, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise RuntimeError(f"exit {r.returncode}: {' '.join(cmd[:8])} ... (see {logpath})")


# ------------------------------------------------------------------------------------------------
# validators (content, not existence)
# ------------------------------------------------------------------------------------------------

def _ck(path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=True)


def valid_ckpt(ck, best, arm, seed):
    try:
        a, b = _ck(ck), _ck(best)
        ea, eb = a["extra"], b["extra"]
        assert ea.get("components") == arm and eb.get("components") == arm
        assert ea.get("memory") == "evomem" and int(ea.get("lag", -1)) == 25
        assert int(ea.get("seed", -1)) == seed
        assert abs(float(ea.get("context_dropout", -1)) - DROPOUT) < 1e-9
        assert abs(float(ea.get("history_dropout", -1)) - DROPOUT) < 1e-9
        assert "best_epoch" in eb
        assert a.get("context_encoder", {}).get("components") == arm
        assert b.get("context_encoder", {}).get("components") == arm
        assert "state_dict" in a and "state_dict" in b
        return True
    except Exception:
        return False


def valid_eval(path, n_eps, arm):
    try:
        d = json.load(open(path))
        s = d["summary"]
        assert len(d["episodes"]) == n_eps and s["episodes"] == n_eps
        assert isinstance(s["success_rate"], (int, float)) and 0 <= s["success_rate"] <= 1
        assert "success_by_n" in s
        assert s.get("components") == arm
        return True
    except Exception:
        return False


def valid_report(md, js):
    try:
        d = json.load(open(js))
        assert len(d["rows"]) == len(TASKS) * (len(ARMS) + 2) * len(SEEDS)
        assert all(r["id"] is not None for r in d["rows"] if r["arm"] in ARMS)
        t = open(md, encoding="utf-8").read()
        assert len(t) > 500 and all(a in t for a in ARMS)
        return True
    except Exception:
        return False


# ------------------------------------------------------------------------------------------------
# stages
# ------------------------------------------------------------------------------------------------

@dataclass
class Stage:
    name: str
    cmd: list[str]
    validator: Callable[[bool], bool]   # True -> temp paths, False -> final paths
    publish: Callable[[], None]
    group: str
    target: str

    def done(self):
        return self.validator(False)


def train_stage(task, arm, seed):
    name = f"{task}_{arm}_r{seed + 1}"
    ck, best = f"{CK}/{name}.pt", f"{CK}/{name}.pt.best"
    tmp, tmpbest = f"{CK}/.tmp{TAG}_{name}.pt", f"{CK}/.tmp{TAG}_{name}.pt.best"
    cmd = [PY, "-m", "ntp.train",
           "--data", f"{D}/{task}_train200.h5", "--val-data", f"{D}/{task}_val50.h5",
           "--epochs", "100", "--memory", "evomem", "--lag", "25",
           "--delta-cache", f"{D}/{task}_train200.h5,{D}/{task}_val50.h5",
           "--seed", str(seed), "--context-dropout", str(DROPOUT),
           "--history-dropout", str(DROPOUT), "--clip-grad", "1.0",
           "--components", arm, "--out", tmp]

    def validator(is_tmp, c1=ck, b1=best, c2=tmp, b2=tmpbest, a=arm, s=seed):
        return valid_ckpt(c2 if is_tmp else c1, b2 if is_tmp else b1, a, s)

    def publish(c1=ck, b1=best, c2=tmp, b2=tmpbest):
        os.replace(c2, c1)
        os.replace(b2, b1)

    return Stage(f"train_{name}", cmd, validator, publish, "train", ck)


def eval_stage(task, arm, seed, split, n_eps):
    name = f"{task}_{arm}_r{seed + 1}"
    ck = f"{CK}/{name}.pt.best"
    out = f"{OUT}/{name}_{split}.json"
    tmp = f"{OUT}/.tmp{TAG}_{name}_{split}.json"
    cmd = [PY, "-m", "ntp.rollout", "--ckpt", ck,
           "--data", f"{D}/{task}_{split}.h5",
           "--memory", "evomem", "--lag", "25", "--pair", "self", "--out", tmp]

    def validator(is_tmp, o1=out, o2=tmp, n=n_eps, a=arm):
        return valid_eval(o2 if is_tmp else o1, n, a)

    def publish(o1=out, o2=tmp):
        os.replace(o2, o1)

    return Stage(f"eval_{name}_{split}", cmd, validator, publish, "eval", out)


def report_stage():
    tmpmd = f"{MC}/.tmp{TAG}_e_memory_components.md"
    tmpjs = f"{MC}/.tmp{TAG}_e_memory_components.json"
    cmd = [PY, "tools/run_memory_components.py", "--report-only",
           "--md", tmpmd, "--json", tmpjs]

    def validator(is_tmp, m1=REPORT_MD, j1=REPORT_JSON, m2=tmpmd, j2=tmpjs):
        return valid_report(m2 if is_tmp else m1, j2 if is_tmp else j1)

    def publish(m1=REPORT_MD, j1=REPORT_JSON, m2=tmpmd, j2=tmpjs):
        os.replace(m2, m1)
        os.replace(j2, j1)

    return Stage("report", cmd, validator, publish, "report", REPORT_MD)


def run_stage(stage):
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


def run_phase(name, stages, workers):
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
            except Exception as e:
                results[s.name] = "crashed"
                alog(f"{s.name}: CRASHED {type(e).__name__}: {e}")
            save_status({"phase_done": len(stages) - len([x for x in stages if not x.done()]),
                         "stages": {**STATUS_STATE.get("stages", {}), **results}})
    bad = [k for k, v in results.items() if v not in ("ok", "skipped")]
    alog(f"phase '{name}' complete: {len(results) - len(bad)} ok, {len(bad)} failed {bad}")
    return results


# ------------------------------------------------------------------------------------------------
# report
# ------------------------------------------------------------------------------------------------

def _summary(path):
    try:
        return json.load(open(path))["summary"]
    except Exception:
        return None


def build_report(md_path, js_path):
    rows = []
    for task in TASKS:
        for arm in ARMS:
            for r in (1, 2):
                name = f"{task}_{arm}_r{r}"
                rows.append(dict(task=task, arm=arm, seed=r,
                                 id=_summary(f"{OUT}/{name}_val50.json"),
                                 ood=_summary(f"{OUT}/{name}_ood.json")))
        for arm, model in (("all", "cvc"), ("none", "ntp")):
            for r in (1, 2):
                base = f"{REF}/evals3_{task}_{model}_r{r}"
                rows.append(dict(task=task, arm=arm, seed=r,
                                 id=_summary(base + "_val50.json"),
                                 ood=_summary(base + "_ood.json")))

    with open(js_path, "w") as f:
        json.dump(dict(arms=list(ARMS), tasks=list(TASKS), splits=SPLITS, rows=rows),
                  f, indent=1, default=str)

    def pct(x):
        return "—" if x is None else f"{100 * float(x):.0f}%"

    lines = ["# Trained single-component memory", "",
             "Closed-loop `env._check_success()`. `all` = published full-memory CVC, "
             "`none` = published memory-less NTP; both are existing controls on the same eval sets.",
             "",
             "| Task | Arm | Seed | ID val50 | n=1 | n=3 | OOD | count exact |",
             "|---|---|---|---|---|---|---|---|"]
    for row in rows:
        v, o = row["id"] or {}, row["ood"] or {}
        byn = v.get("success_by_n", {})
        lines.append("| {task} | {arm} | r{seed} | {idv} | {n1} | {n3} | {ood} | {ce} |".format(
            task=row["task"], arm=row["arm"], seed=row["seed"],
            idv=pct(v.get("success_rate")), n1=pct(byn.get("1", byn.get(1))),
            n3=pct(byn.get("3", byn.get(3))), ood=pct(o.get("success_rate")),
            ce=pct(v.get("count_exact"))))
    lines += ["", "## Reading", ""]
    for task in TASKS:
        cands = [(r["id"]["success_rate"], r["arm"], r["seed"]) for r in rows
                 if r["task"] == task and r["arm"] in ARMS and r["id"]]
        full = [r["id"]["success_rate"] for r in rows
                if r["task"] == task and r["arm"] == "all" and r["id"]]
        if cands:
            b = max(cands)
            lines.append(f"- {task}: best single-component arm is `{b[1]}` r{b[2]} at "
                         f"{100 * b[0]:.0f}% ID val50; full-memory CVC "
                         f"{', '.join(f'{100 * x:.0f}%' for x in full) or 'n/a'}.")
    lines += ["", "Teacher-forced accuracy does not discriminate here; ID n=3 is the decisive split.",
              "Eval artifacts: `results/cvc/latest/memory_component_ablation/` on GitHub and "
              "`results/latest/memory_component_ablation/` on the `CSC2626/cvc` dataset repo.",
              "Checkpoints: `latest/memory_component_ablation/` on the `CSC2626/cvc` model repo.", ""]
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ------------------------------------------------------------------------------------------------
# runner
# ------------------------------------------------------------------------------------------------

def make_stages():
    stages = [train_stage(t, a, s) for t in TASKS for a in ARMS for s in SEEDS]
    stages += [eval_stage(t, a, s, split, n)
               for t in TASKS for a in ARMS for s in SEEDS
               for split, n in SPLITS.items()]
    stages.append(report_stage())
    return stages


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=1, help="concurrent stages (1 GPU: keep at 1)")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--md", default=REPORT_MD)
    ap.add_argument("--json", default=REPORT_JSON)
    args = ap.parse_args()

    for d in (MC, CK, OUT, LOGS):
        os.makedirs(d, exist_ok=True)

    if args.report_only:
        build_report(args.md, args.json)
        print(f"report written: {args.md}")
        return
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
                 "config": {"tasks": list(TASKS), "arms": list(ARMS), "seeds": list(SEEDS),
                            "lag": 25, "epochs": 100, "dropout": DROPOUT,
                            "splits": SPLITS},
                 "total_stages": len(stages), "stages": {}})
    alog(f"SINGLE-COMPONENT ORCHESTRATOR START pid={os.getpid()} workers={args.workers} "
         f"stages={len(stages)}")

    for name, group in (("train", [s for s in stages if s.group == "train"]),
                        ("eval", [s for s in stages if s.group == "eval"]),
                        ("report", [s for s in stages if s.group == "report"])):
        run_phase(name, group, args.workers)

    failed = [s.name for s in stages if not s.done()]
    save_status({"finished": True, "phase": "done", "failed": failed,
                 "done_stages": len(stages) - len(failed)})
    alog(f"ORCHESTRATOR DONE; {len(stages) - len(failed)}/{len(stages)} stages complete; "
         f"failed={failed}")
    try:
        os.remove(PIDFILE)
    except OSError:
        pass


if __name__ == "__main__":
    main()
