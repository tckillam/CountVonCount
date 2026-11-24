import h5py
import numpy as np

HIS = "/mnt/data/ramy/cvc/ntp_datasets"
ABS_TOL = 1e-4          # 0.1 mm: below this = machine float noise

print("counting files, slots aligned to his (first N), tolerance 0.1 mm:")
for name in ("button_train", "button_val", "bowl_train", "bowl_val", "pepper_train", "pepper_val"):
    our_path = {"button_train": "/mnt/data/ramy/cvc/counting_raw/button_train.h5",
                "button_val": "/mnt/data/ramy/cvc/counting_raw/button_val.h5",
                "bowl_train": "/mnt/data/ramy/cvc/counting_raw/bowl_train.h5",
                "bowl_val": "/mnt/data/ramy/cvc/counting_raw/bowl_val.h5",
                "pepper_train": "/mnt/data/ramy/cvc/counting_raw/pepper_train.h5",
                "pepper_val": "/mnt/data/ramy/cvc/counting_raw/pepper_val.h5"}[name]
    with h5py.File(our_path) as a, h5py.File(f"{HIS}/{name}.h5") as b:
        ka, kb = sorted(a.keys()), sorted(b.keys())
        n_real = len(str(b.attrs.get("obj_keys", b[kb[0]].attrs.get("obj_keys", ""))).split(",")) \
            if "obj_keys" in b.attrs or "obj_keys" in b[kb[0]].attrs else None
        # his slot count from the array shape
        n_real = b[kb[0]]["obj_pos"].shape[1]
        seeds_a = [int(a[k].attrs["seed"]) for k in ka]
        seeds_b = [int(b[k].attrs["seed"]) for k in kb]
        same_seeds = seeds_a == seeds_b
        counts = {"exact": 0, "noise": 0, "diverged": 0, "shape": 0}
        worst = 0.0
        for k1, k2 in zip(ka, kb):
            pa = a[k1]["obj_pos"][:][:, :n_real]
            pb = b[k2]["obj_pos"][:]
            if pa.shape != pb.shape:
                counts["shape"] += 1
                continue
            d = float(np.abs(pa - pb).max())
            worst = max(worst, d)
            if d == 0:
                counts["exact"] += 1
            elif d <= ABS_TOL:
                counts["noise"] += 1
            else:
                counts["diverged"] += 1
        n_match_seeds = sum(1 for x, y in zip(seeds_a, seeds_b) if x == y)
        print(f"{name:<14} slots={n_real}  seeds-align: {n_match_seeds}/{len(ka)}  "
              f"exact {counts['exact']}, <=0.1mm {counts['noise']}, diverged {counts['diverged']}, "
              f"worst {worst*1000:.2f} mm")
