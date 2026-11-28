#!/usr/bin/env python3
"""E4 analysis: cross the E3 teacher-forced component ablations with per-n closed-loop failures,
and assemble the E1 / E3 / E6 results into one report. Reads only finished JSON artifacts; missing
files are reported, never fatal (so the report can be regenerated while a run is in progress).

Usage:
    python tools/ablation_e4.py --ab /mnt/data/ramy/cvc/ablations \
        --w /mnt/data/ramy/cvc --out-md e4_analysis.md --out-json e4_analysis.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics

COUNT_TASKS = ("button", "bowl", "pepper")
NTP_TASKS = ("stack", "sort")
COMPONENTS = ("full", "no_memory", "no_history", "no_deltas", "no_states",
              "memory_from_other_ep", "spec_from_other_ep")


def load(path):
    try:
        return json.load(open(path))
    except Exception:
        return None


def pct(x):
    return "n/a" if x is None else f"{100 * x:.0f}%"


def summary(path):
    d = load(path)
    return d["summary"] if d else None


def by_n(path):
    """{n: (success_rate, mean_count_error)} from the per-episode records."""
    d = load(path)
    if not d:
        return {}
    out = {}
    for e in d["episodes"]:
        if "n" not in e:
            continue
        out.setdefault(int(e["n"]), []).append(e)
    return {n: (sum(x["success"] for x in v) / len(v),
                statistics.mean(x["count"] - x["n"] for x in v), len(v))
            for n, v in sorted(out.items())}


def diag_model(task, ab, stem):
    d = load(f"{ab}/e3_{task}.json")
    if not d:
        return None
    for k, v in d["models"].items():
        if k == stem or k.startswith(stem + "."):
            return v
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ab", required=True)
    ap.add_argument("--w", required=True)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--out-json", required=True)
    a = ap.parse_args()
    ab, w = a.ab, a.w
    report = {"e1": {}, "e3": {}, "e4": {}, "e6": {}, "missing": []}
    md = []
    md.append("# Ablation results (E1 / E3 / E4 / E6)\n")
    md.append("All runs: `.best` checkpoints, `pair=self` unless stated, fixed lags (counting 25, "
              "stacking/sorting 15), offline HF env, image-free `cvc_v3` counting sets. "
              "Stacking/sorting evals use the first 50 test episodes for every arm (sort_test has 100).\n")

    # ---------------------------------------------------------------- E1: dropout A/B
    md.append("\n## E1 — context/history dropout A/B (0.15/0.15 vs 0/0)\n")
    md.append("| task | seed | split | drop 0.15 | drop 0 | delta |\n|---|---|---|---|---|---|")
    for task in COUNT_TASKS:
        for r in (1, 2):
            for split in ("val50", "ood"):
                hi = summary(f"{w}/evals3_{task}_cvc_r{r}_{split}.json")
                lo = summary(f"{ab}/evals_{task}_nodrop_r{r}_{split}.json")
                if hi is None or lo is None:
                    report["missing"].append(f"E1 {task} r{r} {split}")
                    continue
                row = dict(hi=hi["success_rate"], lo=lo["success_rate"],
                           delta=lo["success_rate"] - hi["success_rate"],
                           hi_n=hi.get("success_by_n"), lo_n=lo.get("success_by_n"),
                           hi_err=hi.get("count_error_mean"), lo_err=lo.get("count_error_mean"))
                report["e1"][f"{task}_r{r}_{split}"] = row
                md.append(f"| {task} | {r} | {split} | {pct(row['hi'])} | {pct(row['lo'])} | "
                          f"{100 * row['delta']:+.0f} pp |")
    md.append("\nStacking/sorting (fresh trainings at 100 epochs, both arms):\n")
    md.append("| task | seed | drop 0.15 | drop 0 | delta |\n|---|---|---|---|---|")
    for task in NTP_TASKS:
        for r in (1, 2):
            hi = summary(f"{ab}/evals_{task}_drop_r{r}_test.json")
            lo = summary(f"{ab}/evals_{task}_nodrop_r{r}_test.json")
            if hi is None or lo is None:
                report["missing"].append(f"E1 {task} r{r} test")
                continue
            row = dict(hi=hi["success_rate"], lo=lo["success_rate"],
                       delta=lo["success_rate"] - hi["success_rate"])
            report["e1"][f"{task}_r{r}_test"] = row
            md.append(f"| {task} | {r} | {pct(row['hi'])} | {pct(row['lo'])} | "
                      f"{100 * row['delta']:+.0f} pp |")

    # ---------------------------------------------------------------- E3: shortcut signature
    md.append("\n## E3 — teacher-forced input ablations\n")
    md.append("`spec_from_other_ep` object accuracy collapsing is the memory-shortcut signature "
              "(the model reads the next block from memory instead of the demo). "
              "`no_memory` program accuracy near 100% means the core still works without memory.\n")
    md.append("| task | model | full prog | full obj | no_memory prog | no_memory obj | "
              "spec-swap obj | spec-swap Δ obj |\n|---|---|---|---|---|---|---|---|")
    for task in COUNT_TASKS + NTP_TASKS:
        d = load(f"{ab}/e3_{task}.json")
        if not d:
            report["missing"].append(f"E3 {task}")
            continue
        for name, m in sorted(d["models"].items()):
            full = m.get("full", {})
            nm = m.get("no_memory", {})
            sw = m.get("spec_from_other_ep", {})
            row = {c: {k: float(v) for k, v in m.get(c, {}).items()} for c in COMPONENTS}
            report["e3"][f"{task}/{name}"] = row
            fp, fo = full.get("acc/prog"), full.get("acc/arg_obj")
            np_, no = nm.get("acc/prog"), nm.get("acc/arg_obj")
            so = sw.get("acc/arg_obj")
            d_obj = None if so is None or fo is None else so - fo
            md.append(f"| {task} | `{name}` | {pct(fp)} | {pct(fo)} | {pct(np_)} | {pct(no)} | "
                      f"{pct(so)} | {'n/a' if d_obj is None else f'{100 * d_obj:+.0f} pp'} |")

    # ---------------------------------------------------------------- E4: component <-> counting
    md.append("\n## E4 — which memory component carries the count signal?\n")
    md.append("Per-n closed-loop success (mean count error in parentheses) against the teacher-forced "
              "program accuracy when each component is zeroed. ID n=1/3, OOD n=2/4/5.\n")
    md.append("| task | model | TF full prog | −history | −deltas | −states | "
              "ID n=1 | ID n=3 | OOD n=2/4/5 | mean count err |\n|---|---|---|---|---|---|---|---|---|---|")

    def cell(d, keys):
        vals = [d[k] for k in keys if k in d]
        return "n/a" if not vals else "/".join(f"{pct(v[0])}({v[1]:+.1f})" for v in vals)

    for task in COUNT_TASKS:
        for arm, stem, eval_dir in (
            ("drop", f"{task}_cvc_r{{r}}.pt.best", w),
            ("nodrop", f"{task}_nodrop_r{{r}}.pt.best", ab),
        ):
            for r in (1, 2):
                stem_r = stem.format(r=r)
                m = diag_model(task, ab, stem_r)
                if arm == "drop":
                    idp = f"{w}/evals3_{task}_cvc_r{r}_val50.json"
                    odp = f"{w}/evals3_{task}_cvc_r{r}_ood.json"
                else:
                    idp = f"{ab}/evals_{task}_nodrop_r{r}_val50.json"
                    odp = f"{ab}/evals_{task}_nodrop_r{r}_ood.json"
                idn, odn = by_n(idp), by_n(odp)
                if not idn and not odn:
                    report["missing"].append(f"E4 {stem_r} evals")
                row = {"teacher_forced": m, "id_by_n": idn, "ood_by_n": odn,
                       "id_count_error": summary(idp).get("count_error_mean") if summary(idp) else None,
                       "ood_count_error": summary(odp).get("count_error_mean") if summary(odp) else None}
                report["e4"][f"{task}_{arm}_r{r}"] = row

                tf = m or {}

                def c(name):
                    return pct(tf.get(name, {}).get("acc/prog"))

                err = row["id_count_error"]
                err_s = "n/a" if err is None else f"{err:+.1f}"
                md.append(f"| {task} | {arm} r{r} | {c('full')} | {c('no_history')} | "
                          f"{c('no_deltas')} | {c('no_states')} | {cell(idn, [1])} | "
                          f"{cell(idn, [3])} | {cell(odn, [2, 4, 5])} | {err_s} |")
    md.append("\n**Reading aid**: if `−history` or `−deltas` depresses teacher-forced program accuracy "
              "for the models that fail at n=4/5, the 16-slot history / delta album is where the count "
              "signal saturates. If teacher-forced metrics stay high while closed-loop OOD collapses, "
              "the failure is execution/generalization, not the memory representation.\n")

    # ---------------------------------------------------------------- E6: pair=task + adversarial
    md.append("\n## E6a — pair=task (spec demo from the training file) vs pair=self\n")
    md.append("| task | model | pair=self | pair=task | delta | spec fallbacks |\n|---|---|---|---|---|---|")
    for task in COUNT_TASKS:
        for m in ("cvc", "ntp"):
            for r in (1, 2):
                s0 = summary(f"{w}/evals3_{task}_{m}_r{r}_val50.json")
                s1 = summary(f"{ab}/e6_pairtask_{task}_{m}_r{r}_val50.json")
                if s0 is None or s1 is None:
                    report["missing"].append(f"E6a {task} {m} r{r}")
                    continue
                row = dict(pair_self=s0["success_rate"], pair_task=s1["success_rate"],
                           delta=s1["success_rate"] - s0["success_rate"],
                           fallbacks=s1.get("spec_fallbacks"))
                report["e6"][f"pairtask_{task}_{m}_r{r}"] = row
                md.append(f"| {task} | {m} r{r} | {pct(row['pair_self'])} | {pct(row['pair_task'])} | "
                          f"{100 * row['delta']:+.0f} pp | {row['fallbacks']} |")

    md.append("\n## E6b — eval-time adversarial forces (p=0 control vs p=0.25)\n")
    md.append("| task | model | p=0 | p=0.25 | delta | disturbances (p=0.25) |\n|---|---|---|---|---|---|")
    for task in NTP_TASKS:
        for label in ("cvc_r1", "cvc_r2", "ntp"):
            s0 = summary(f"{ab}/e6_adv_{task}_{label}_p0.json")
            s1 = summary(f"{ab}/e6_adv_{task}_{label}_p25.json")
            if s0 is None or s1 is None:
                report["missing"].append(f"E6b {task} {label}")
                continue
            row = dict(p0=s0["success_rate"], p25=s1["success_rate"],
                       delta=s1["success_rate"] - s0["success_rate"],
                       disturbances=s1.get("disturbances"))
            report["e6"][f"adv_{task}_{label}"] = row
            md.append(f"| {task} | {label} | {pct(row['p0'])} | {pct(row['p25'])} | "
                      f"{100 * row['delta']:+.0f} pp | {row['disturbances']} |")

    if report["missing"]:
        md.append(f"\n**Missing artifacts ({len(report['missing'])})**: " +
                  ", ".join(report["missing"]) + "\n")

    os.makedirs(os.path.dirname(a.out_md) or ".", exist_ok=True)
    text = "\n".join(md) + "\n"
    tmp_md, tmp_js = a.out_md + ".tmp", a.out_json + ".tmp"
    open(tmp_md, "w").write(text)
    with open(tmp_js, "w") as f:
        json.dump(report, f, indent=1, default=str)
    os.replace(tmp_js, a.out_json)
    os.replace(tmp_md, a.out_md)
    print(f"wrote {a.out_md} and {a.out_json} ({len(report['missing'])} missing artifacts)")


if __name__ == "__main__":
    main()
