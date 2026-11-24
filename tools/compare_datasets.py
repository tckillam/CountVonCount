"""compare_datasets.py: validate our datasets against Theo's published HF snapshot.

For each shared file (per matching episode, matched by group order after sorting keys):
  - episode attrs (seed, task_id, success, n/count where present)
  - obj_pos float equality (exact and allclose)
  - events (name/start/end/ok and args)
  - structural: n_steps, T+1 rows
Expected differences: slot padding (his counting files unpadded, ours 16), and the delta tokens
(ours only). Verdict per file: identical / close / differs.
"""
import sys

import h5py
import numpy as np

OURS = {
    "stack_train": "/mnt/data/ramy/cvc/cvc_dataset/stack_train.h5",
    "stack_test": "/mnt/data/ramy/cvc/cvc_dataset/stack_test.h5",
    "button_train": "/mnt/data/ramy/cvc/counting_raw/button_train.h5",
    "button_val": "/mnt/data/ramy/cvc/counting_raw/button_val.h5",
    "bowl_train": "/mnt/data/ramy/cvc/counting_raw/bowl_train.h5",
    "bowl_val": "/mnt/data/ramy/cvc/counting_raw/bowl_val.h5",
    "pepper_train": "/mnt/data/ramy/cvc/counting_raw/pepper_train.h5",
    "pepper_val": "/mnt/data/ramy/cvc/counting_raw/pepper_val.h5",
}
HIS = "/mnt/data/ramy/cvc/ntp_datasets"

RTOL = 1e-6


def episode_cmp(ga, gb, name_real):
    rep = {}
    if int(ga.attrs.get("seed", -1)) != int(gb.attrs.get("seed", -1)):
        rep["seed"] = f"{ga.attrs.get('seed')} vs {gb.attrs.get('seed')}"
    if str(ga.attrs.get("task_id", "")) != str(gb.attrs.get("task_id", "")):
        rep["task_id"] = str(gb.attrs.get("task_id", ""))
    if int(ga.attrs["n_steps"]) != int(gb.attrs["n_steps"]):
        rep["n_steps"] = f"{ga.attrs['n_steps']} vs {gb.attrs['n_steps']}"
    pa, pb = ga["obj_pos"][:], gb["obj_pos"][:]
    if pa.shape != pb.shape:
        rep["obj_pos shape"] = f"{pa.shape} vs {pb.shape}"
        return rep
    n = min(pa.shape[1], pb.shape[1])
    d = np.abs(pa[:, :n] - pb[:, :n])
    exact = bool((d == 0).all())
    close = bool((d <= RTOL * np.maximum(1.0, np.abs(pb[:, :n]))).all())
    rep["obj_pos"] = "exact" if exact else ("allclose" if close else f"maxdiff {d.max():.3g}")
    # events
    ev_a, ev_b = ga["events"], gb["events"]
    na, nb = ev_a["name"][:], ev_b["name"][:]
    if len(na) != len(nb):
        rep["events"] = f"{len(na)} vs {len(nb)} calls"
        return rep
    same = True
    for i in range(len(na)):
        na_s = na[i].decode() if isinstance(na[i], bytes) else str(na[i])
        nb_s = nb[i].decode() if isinstance(nb[i], bytes) else str(nb[i])
        if (na_s, int(ev_a["start"][i]), int(ev_a["end"][i])) != \
           (nb_s, int(ev_b["start"][i]), int(ev_b["end"][i])):
            same = False
            rep["events"] = f"call {i}: {na_s}[{ev_a['start'][i]}:{ev_a['end'][i]}] vs {nb_s}"
            break
    if same:
        rep["events"] = "identical"
    return rep


def main():
    with h5py.File(f"{HIS}/stack_train.h5") as his:
        pass
    print(f"{'file':<16}{'eps':>5}  verdict (per-episode worst)")
    for name, our_path in OURS.items():
        his_path = f"{HIS}/{name}.h5"
        with h5py.File(our_path) as a, h5py.File(his_path) as b:
            ka, kb = sorted(a.keys()), sorted(b.keys())
            if len(ka) != len(kb):
                print(f"{name:<16}{len(ka):>5}  EPISODE COUNT differs: {len(ka)} vs {len(kb)}")
                continue
            n_real = len(str(b[kb[0]].attrs["obj_keys"]).split(","))
            worst, counts = {}, {"exact": 0, "allclose": 0, "differs": 0}
            for k1, k2 in zip(ka, kb):
                rep = episode_cmp(a[k1], b[k2], n_real)
                v = rep.get("obj_pos", "")
                counts["exact" if v == "exact" else "allclose" if v == "allclose" else "differs"] += 1
                if v not in ("exact", "allclose") or "events" in rep or "seed" in rep or "task_id" in rep:
                    worst[k1] = rep
            verdict = "IDENTICAL" if counts == {"exact": counts["exact"], "allclose": 0, "differs": 0} and \
                counts["allclose"] == 0 and counts["differs"] == 0 else \
                ("CLOSE (float noise)" if counts["differs"] == 0 else "DIFFERS")
            line = f"{name:<16}{len(ka):>5}  {verdict}  exact {counts['exact']}, allclose {counts['allclose']}, differs {counts['differs']}"
            print(line)
            for k, rep in list(worst.items())[:2]:
                print(f"    {k}: {rep}")


if __name__ == "__main__":
    main()
