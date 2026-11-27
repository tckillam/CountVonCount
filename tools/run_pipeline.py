#!/usr/bin/env python3
"""run_pipeline.py: resumable state-machine pipeline runner (replaces the bash orchestrators).

Each stage is idempotent: `done()` checks the filesystem (episode counts, output files,
checkpoints), so restarting the runner resumes exactly where it stopped. Stage `run()` blocks on
its subprocess; failures are retried with a growing backoff and recorded in a status JSON
(`/mnt/data/ramy/cvc/status_{plan}_{task}.json`) so `--status` always shows where things stand.

Usage:
    python tools/run_pipeline.py --plan counting_scaleup --task button --ood 76-80 --val-ids 71-75
    python tools/run_pipeline.py --plan cvc_recipe_v2 --task button
    python tools/run_pipeline.py --status --plan counting_scaleup --task button
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time
from dataclasses import dataclass
from typing import Callable

REPO = "/home/ramy/marcb/CountVonCount"
W = "/mnt/data/ramy/cvc/counting200"
D = "/mnt/data/ramy/cvc/counting200/cvc_v3"
CK = "/mnt/data/ramy/cvc/checkpoints_v3"
OUT = "/mnt/data/ramy/cvc"
LOGS = "/mnt/data/ramy/cvc/counting200_logs"
STATUS = "/mnt/data/ramy/cvc"
TFULL = {"button": "press_button", "bowl": "lift_bowl", "pepper": "pour_pepper"}
LAG = 25                      # the probed counting lag; policy: fixed, no re-probing
DROPOUT = ("--context-dropout", "0.15", "--history-dropout", "0.15")


PLAN_KEY = "plan"
TASK_KEY = "task"


def eps(path: str) -> int:
    try:
        import h5py
        with h5py.File(path, "r") as f:
            return len(f.keys())
    except Exception:
        return 0


def exists(path: str) -> bool:
    return os.path.isfile(path)


@dataclass
class Stage:
    name: str
    done: Callable[[], bool]
    run: Callable[[], None]
    target: str

    def run_with_retries(self, log, status) -> None:
        global SH_LOG
        attempt, backoff = 0, 60
        while not self.done():
            attempt += 1
            SH_LOG = f"{LOGS}/stage_{status[str(112)] if False else status[PLAN_KEY]}_{status[TASK_KEY]}_{self.name}.log"
            status["stage"] = self.name
            status["attempts"][self.name] = attempt
            status["updated"] = time.strftime("%F %T")
            json.dump(status, open(status["path"], "w"))
            log(f"stage '{self.name}' attempt {attempt}: {self.target}")
            try:
                self.run()
            except Exception as e:
                log(f"stage '{self.name}' attempt {attempt} failed: {type(e).__name__}: {e}")
                status["last_error"] = f"{type(e).__name__}: {e}"
            if self.done():
                break
            time.sleep(backoff)
            backoff = min(backoff * 2, 600)
        log(f"stage '{self.name}' done")


class Pipeline:
    def __init__(self, plan: str, task: str, stages: list[Stage]):
        self.plan, self.task, self.stages = plan, task, stages
        self.status = {"plan": plan, "task": task, "stage": "starting", "attempts": {},
                       "done": [], "last_error": None, "path": f"{STATUS}/status_{plan}_{task}.json"}
        if os.path.isfile(self.status["path"]):            # resume bookkeeping
            try:
                old = json.load(open(self.status["path"]))
                self.status["attempts"] = old.get("attempts", {})
                self.status["done"] = old.get("done", [])
            except Exception:
                pass

    def log(self, msg: str) -> None:
        line = f"[{self.plan}/{self.task} {time.strftime('%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        os.makedirs(LOGS, exist_ok=True)
        with open(f"{LOGS}/pipeline_{self.task}.log", "a") as f:
            f.write(line + "\n")

    def run(self) -> None:
        for stage in self.stages:
            self.log(f"entering stage '{stage.name}': {stage.target}")
            stage.run_with_retries(self.log, self.status)
            self.status["done"].append(stage.name)
            self.status["stage"] = stage.name
            self.status["updated"] = time.strftime("%F %T")
            json.dump(self.status, open(self.status["path"], "w"))
        self.log("ORCHESTRATOR DONE")

    def print_status(self) -> None:
        if not os.path.isfile(self.status["path"]):
            print(f"no runs yet for plan={self.plan} task={self.task}")
            return
        print(json.dumps(json.load(open(self.status["path"])), indent=1))


SH_LOG = None   # set per stage: stage output lands here instead of /dev/null


def sh(cmd: list[str]) -> None:
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               HF_HOME=f"{REPO}/hf_cache")
    env.pop("HF_TOKEN", None)
    out = open(SH_LOG, "a") if SH_LOG else None
    r = subprocess.run(cmd, cwd=REPO, env=env, stdout=out,
                       stderr=subprocess.STDOUT if out else None)
    if r.returncode != 0:
        raise RuntimeError(f"command exited {r.returncode}: {' '.join(cmd[:6])}... (see {SH_LOG})")


# --------------------------------------------------------------------------------------------
# plans
# --------------------------------------------------------------------------------------------

def plan_counting_scaleup(task: str, ood: str, val_ids: str) -> list[Stage]:
    tf = TFULL[task]
    py = f"{REPO}/.venv/bin/python"
    files = {k: f"{W}/{task}_{k}.h5" for k in ("train200", "val50", "ood")}
    eval_files = {k: f"{D}/{task}_{k}.h5" for k in ("val50", "ood")}
    cmds = {
        "collect_train200": [py, "datasets/collect_memory.py", "--task", tf, "--demos", "200",
                             "--seed0", "0", "--out", files["train200"]],
        "collect_val50": [py, "datasets/collect_memory.py", "--variants", val_ids, "--demos", "10",
                          "--seed0", "5000", "--out", files["val50"]],
        "collect_ood": [py, "datasets/collect_memory.py", "--variants", ood, "--demos", "2",
                        "--seed0", "9000", "--out", files["ood"]],
    }
    stages = []
    for key, target in (("train200", "200"), ("val50", "50"), ("ood", "10")):
        name = f"collect_{key}"
        stages.append(Stage(name, lambda f=files[key], t=target: eps(f) == int(t),
                            lambda c=cmds[name]: sh(c), f"{target} episodes in {files[key]}"))
    for key in ("train200", "val50", "ood"):
        name = f"tokenize_{key}"
        out = f"{D}/{task}_tokens.h5"
        stages.append(Stage(name, lambda k=key, o=out, f=files[key]: _tokens_done(o, f, task, k),
                            lambda k=key, o=out, f=files[key]: sh(
                                [py, "tools/compute_delta_tokens.py", "--data", W,
                                 "--pattern", f"{task}_{k}.h5", "--lag", str(LAG), "--out", o]),
                            "tokens for every episode"))
    stages.append(Stage("rebuild_keys", lambda: _keys_ok(f"{D}/{task}_tokens.h5"),
                        lambda: sh([py, "-c", _KEYS_FIX.format(cache=f"{D}/{task}_tokens.h5")]),
                        "keys index matches token groups"))
    for key in ("train200", "val50", "ood"):
        name = f"build_{key}"
        out = f"{D}/{task}_{key}.h5"
        stages.append(Stage(name, lambda o=out: exists(o) and eps(o) > 0,
                            lambda o=out, f=files[key]: sh(
                                [py, "tools/make_cvc_dataset.py", "--traces", f,
                                 "--out", o, "--cache", f"{D}/{task}_tokens.h5",
                                 "--lag", str(LAG)]),
                            f"{out} exists"))
    for r in (1, 2):
        name = f"train_cvc_r{r}"
        ck = f"{CK}/{task}_cvc_r{r}.pt"
        stages.append(Stage(name, lambda c=ck: exists(c),
                            lambda c=ck, r=r: sh([py, "-m", "ntp.train",
                                                  "--data", files["train200"],
                                                  "--val-data", files["val50"], "--epochs", "100",
                                                  "--memory", "evomem", "--lag", str(LAG),
                                                  "--delta-cache", f'{files["train200"]},{files["val50"]}',
                                                  "--seed", str(r - 1), *DROPOUT, "--out", c]),
                            f"{ck} (+ .best)"))
        name = f"train_ntp_r{r}"
        ck = f"{CK}/{task}_ntp_r{r}.pt"
        stages.append(Stage(name, lambda c=ck: exists(c),
                            lambda c=ck, r=r: sh([py, "-m", "ntp.train",
                                                  "--data", files["train200"],
                                                  "--val-data", files["val50"], "--epochs", "100",
                                                  "--memory", "none", "--seed", str(r - 1),
                                                  "--out", c]),
                            f"{ck}"))
    for r in (1, 2):
        for split in ("val50", "ood"):
            name = f"eval_cvc_r{r}_{split}"
            o = f"{OUT}/evals3_{task}_cvc_r{r}_{split}.json"
            stages.append(Stage(name, lambda o=o: exists(o),
                                lambda o=o, r=r, s=split: sh(
                                    [py, "-m", "ntp.rollout", "--ckpt", f"{CK}/{task}_cvc_r{r}.pt.best",
                                     "--data", f"{D}/{task}_{s}.h5", "--memory", "evomem", "--lag", str(LAG),
                                     "--out", o]),
                                o))
            name = f"eval_ntp_r{r}_{split}"
            o = f"{OUT}/evals3_{task}_ntp_r{r}_{split}.json"
            stages.append(Stage(name, lambda o=o: exists(o),
                                lambda o=o, r=r, s=split: sh(
                                    [py, "-m", "ntp.rollout", "--ckpt", f"{CK}/{task}_ntp_r{r}.pt.best",
                                     "--data", f"{D}/{task}_{s}.h5", "--out", o]),
                                o))
    return stages


def plan_cvc_recipe_v2(task: str) -> list[Stage]:
    """Retrain CVC with the recipe-v2 dropout on existing cvc_v3 data, then eval (no collection)."""
    py = f"{REPO}/.venv/bin/python"
    files = {k: f"{D}/{task}_{k}.h5" for k in ("train200", "val50", "ood")}
    stages = []
    for r in (1, 2):
        ck = f"{CK}/{task}_cvc_r{r}.pt"
        stages.append(Stage(f"train_cvc_r{r}", lambda c=ck: exists(c),
                            lambda c=ck, r=r: sh([py, "-m", "ntp.train",
                                                  "--data", files["train200"],
                                                  "--val-data", files["val50"], "--epochs", "100",
                                                  "--memory", "evomem", "--lag", str(LAG),
                                                  "--delta-cache", f'{files["train200"]},{files["val50"]}',
                                                  "--seed", str(r - 1), *DROPOUT, "--out", c]),
                            f"{ck} (+ .best)"))
    for r in (1, 2):
        for split in ("val50", "ood"):
            o = f"{OUT}/evals3_{task}_cvc_r{r}_{split}.json"
            stages.append(Stage(f"eval_cvc_r{r}_{split}", lambda o=o: exists(o),
                                lambda o=o, r=r, s=split: sh(
                                    [py, "-m", "ntp.rollout", "--ckpt", f"{CK}/{task}_cvc_r{r}.pt.best",
                                     "--data", f"{D}/{task}_{s}.h5", "--memory", "evomem", "--lag", str(LAG),
                                     "--out", o]),
                                o))
    return stages


def _tokens_done(cache: str, raw: str, task: str, key: str) -> bool:
    try:
        import h5py
        with h5py.File(cache, "r") as f, h5py.File(raw, "r") as g:
            stem = f"{task}_{key}"
            if stem not in f:
                return False
            return all("tokens_l25" in f[f"{stem}/{ep}"] for ep in g.keys())
    except Exception:
        return False


def _keys_ok(cache: str) -> bool:
    try:
        import h5py
        with h5py.File(cache, "r") as f:
            n_groups = sum(1 for s in f.keys() if s != "keys" for _ in f[s])
            n_keys = len([k for k in f["keys"][()]]) if "keys" in f else -1
            return n_groups == n_keys
    except Exception:
        return False


_KEYS_FIX = ("import h5py, numpy as np; f = h5py.File('{cache}', 'a'); "
             "keys = [f'{s}/{e}' for s in sorted(f.keys()) if s != 'keys' "
             "for e in sorted(f[s].keys()) if 'tokens_l25' in f[f'{s}/{e}']]; "
             "f.close()")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", choices=["counting_scaleup", "cvc_recipe_v2"], required=True)
    ap.add_argument("--task", required=True, choices=list(TFULL))
    ap.add_argument("--ood", default="76-80", help="OOD variant ids (counting_scaleup)")
    ap.add_argument("--val-ids", default="71-75", help="ID val variant ids (counting_scaleup)")
    ap.add_argument("--status", action="store_true", help="print the saved status and exit")
    args = ap.parse_args()
    if args.plan == "counting_scaleup":
        stages = plan_counting_scaleup(args.task, args.ood, args.val_ids)
    else:
        stages = plan_cvc_recipe_v2(args.task)
    pipe = Pipeline(args.plan, args.task, stages)
    if args.status:
        pipe.print_status()
        return
    pipe.run()


if __name__ == "__main__":
    main()
