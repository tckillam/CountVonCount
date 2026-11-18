"""
ntp_samples.py: turn the program-trace HDF5 files written by collect.py / collect_ntp_stack.py /
collect_memory.py into NTP training samples (one sample per program call, as in Fig. 3 of the paper).

    python ntp_samples.py stack_train.h5            # -> stack_train_samples.h5 (+ prints a summary)
    python -c "from ntp_samples import build_samples_h5; print(build_samples_h5('stack_train.h5'))"

Sample = one call made by a parent program `P_in` over its demo slice (the "task spec"):
    spec        demo slice features, steps [spec_start, spec_end) of the episode
    state       features at the moment the child starts (t)
    prog_in     parent program id
    prog_out    child program id (a primitive API for leaf children)
    arg_obj/mode  API arguments (only for move_to; -1 otherwise)
    eop         True on the parent's last child (the parent then returns)
    scope_start/end  child's first/last step *relative to the slice* (targets for Start/End labels)

Features per timestep (gripper-relative, as in the NTP paper): [obj_pos_i - eef_pos for each slot (3N),
grip command (1)]. Absolute end-effector position is stored separately (`eef_pos`) in case you want it.

Notes
- Zero-length events (a move_to that was already within tolerance) have no frames to point at in the
  demo, so they are dropped (min_len=1). EOP is computed after dropping.
- A single-step child has Start == End; scope_labels() marks that step as Start only, and the End
  target is the same index.
- One task kind per file (object slots differ). To mix the stacking and counting data, build each file
  with the same pad_objs=N so feature widths match; the program / mode vocabularies below are the union.
"""
import json
import sys

import h5py
import numpy as np

PROGRAMS = [
    # NTP block stacking (collect.py)
    "block_stacking", "pick_and_place", "pick", "place", "move_to", "grip", "release",
    # counting tasks (collect_memory.py)
    "press_button", "press", "lift_bowl", "grasp", "lift", "pour_pepper", "shake", "place_left", "home",
]
MODES = ["above", "at", "stack", "safe",                       # stacking
         "press", "up", "over", "shake", "left_above", "left_at"]  # counting
PROG_ID = {p: i for i, p in enumerate(PROGRAMS)}
MODE_ID = {m: i for i, m in enumerate(MODES)}
SCOPE = {"start": 0, "end": 1, "inside": 2, "outside": 3}


def scope_labels(length, s, e):
    """Per-step Start/End/Inside/Outside labels for a slice of `length` steps and a child at [s, e]."""
    lab = np.full(length, SCOPE["outside"], dtype=np.int64)
    lab[s:e + 1] = SCOPE["inside"]
    lab[s] = SCOPE["start"]
    if e > s:
        lab[e] = SCOPE["end"]
    return lab


def _episode_samples(g, min_len, pad_objs):
    ev = g["events"]
    names = [n.decode() for n in ev["name"][:]]
    args = [json.loads(a.decode()) for a in ev["args"][:]]
    parent, start, end = ev["parent"][:], ev["start"][:], ev["end"][:]
    obj_keys = str(g.attrs["obj_keys"]).split(",")

    obj, eef, grip = g["obj_pos"][:], g["eef_pos"][:], g["grip"][:]
    T1, N = obj.shape[0], obj.shape[1]
    rel = obj - eef[:, None, :]
    if pad_objs and pad_objs > N:
        rel = np.concatenate([rel, np.zeros((T1, pad_objs - N, 3), rel.dtype)], axis=1)
    feat = np.concatenate([rel.reshape(T1, -1), grip[:, None]], axis=1).astype(np.float32)

    keep = (end - start) >= min_len
    kids = {}
    for i in range(len(names)):
        if keep[i] and parent[i] >= 0:
            kids.setdefault(int(parent[i]), []).append(i)

    rows = []
    for p, cs in kids.items():
        for k, c in enumerate(cs):
            a_obj = a_mode = -1
            if names[c] == "move_to":
                if "obj" in args[c]:
                    a_obj = obj_keys.index(args[c]["obj"])
                if "mode" in args[c]:
                    a_mode = MODE_ID[args[c]["mode"]]
            rows.append(dict(
                prog_in=PROG_ID[names[p]], prog_out=PROG_ID[names[c]],
                arg_obj=a_obj, arg_mode=a_mode, eop=int(k == len(cs) - 1),
                spec_start=int(start[p]), spec_end=int(end[p]), t=int(start[c]),
                scope_start=int(start[c] - start[p]), scope_end=int(end[c] - 1 - start[p]),
                depth=int(ev["depth"][c]), child_idx=k, n_children=len(cs)))
    rows.sort(key=lambda r: (r["t"], r["depth"]))
    return feat, eef.astype(np.float32), rows


def build_samples_h5(demo_path, out_path=None, min_len=1, pad_objs=None):
    out_path = out_path or demo_path.replace(".h5", "_samples.h5")
    feats, eefs, offs, rows_all = [], [], [0], []
    ep_task, ep_split = [], []
    with h5py.File(demo_path, "r") as f:
        for ei, k in enumerate(sorted(f)):
            g = f[k]
            feat, eef, rows = _episode_samples(g, min_len, pad_objs)
            feats.append(feat), eefs.append(eef), offs.append(offs[-1] + len(feat))
            ep_task.append(str(g.attrs.get("task_id", "")))
            ep_split.append(str(g.attrs.get("split", "")))
            for r in rows:
                r["ep"] = ei
            rows_all += rows
    with h5py.File(out_path, "w") as o:
        o.create_dataset("features", data=np.concatenate(feats), compression="gzip")
        o.create_dataset("eef_pos", data=np.concatenate(eefs), compression="gzip")
        o.create_dataset("ep_offsets", data=np.array(offs, dtype=np.int64))
        o.create_dataset("ep_task_id", data=np.array(ep_task, dtype="S"))
        o.create_dataset("ep_split", data=np.array(ep_split, dtype="S"))
        for key in rows_all[0]:
            o.create_dataset(key, data=np.array([r[key] for r in rows_all], dtype=np.int64))
        o.attrs.update(programs=json.dumps(PROGRAMS), modes=json.dumps(MODES),
                       feat_dim=feats[0].shape[1], demo_path=demo_path)
    counts = {}
    for r in rows_all:
        n = PROGRAMS[r["prog_out"]]
        counts[n] = counts.get(n, 0) + 1
    return dict(out=out_path, episodes=len(feats), samples=len(rows_all),
                feat_dim=int(feats[0].shape[1]), calls_by_program=counts)


class NTPSamples:
    """Random-access view of a samples file (torch Dataset-compatible: __len__ / __getitem__)."""

    def __init__(self, path):
        with h5py.File(path, "r") as o:
            self.d = {k: o[k][:] for k in o.keys()}
            self.feat_dim = int(o.attrs["feat_dim"])
        self.n = len(self.d["ep"])

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        d = self.d
        base = int(d["ep_offsets"][d["ep"][i]])
        s, e = base + int(d["spec_start"][i]), base + int(d["spec_end"][i])
        L = e - s
        return dict(
            spec=d["features"][s:e],                       # (L, F)
            state=d["features"][base + int(d["t"][i])],    # (F,)
            prog_in=int(d["prog_in"][i]), prog_out=int(d["prog_out"][i]),
            arg_obj=int(d["arg_obj"][i]), arg_mode=int(d["arg_mode"][i]), eop=int(d["eop"][i]),
            scope_start=int(d["scope_start"][i]), scope_end=int(d["scope_end"][i]),
            scope_labels=scope_labels(L, int(d["scope_start"][i]), int(d["scope_end"][i])))


def collate_pad(batch):
    """Pad variable-length specs; returns numpy arrays (wrap with torch.from_numpy). Padded steps get
    label Outside and mask 0."""
    B, Lmax, F = len(batch), max(len(b["spec"]) for b in batch), batch[0]["spec"].shape[1]
    out = dict(spec=np.zeros((B, Lmax, F), np.float32), mask=np.zeros((B, Lmax), bool),
               scope_labels=np.full((B, Lmax), SCOPE["outside"], np.int64))
    for i, b in enumerate(batch):
        L = len(b["spec"])
        out["spec"][i, :L], out["mask"][i, :L], out["scope_labels"][i, :L] = b["spec"], True, b["scope_labels"]
    for k in ("state", "prog_in", "prog_out", "arg_obj", "arg_mode", "eop", "scope_start", "scope_end"):
        out[k] = np.array([b[k] for b in batch])
    return out


if __name__ == "__main__":
    print(build_samples_h5(sys.argv[1], *(sys.argv[2:3])))
