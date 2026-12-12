"""Fit, calibrate and evaluate the prespecified frozen-brain-tumor reference probes."""

import argparse
import csv
import warnings
from pathlib import Path

import nibabel as nib
import numpy as np
import sklearn
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from audit_brats_tc import dice, fingerprint
from extract_brats2021_tc_reference import OUT, BASELINE, MANIFEST, DEFAULT_DATA_ROOT, read_json, write_json
from brats2020.compare import paired_interval
from brats2020.metrics import binary_metrics
from brats2021.data import load_manifest

DIMS = {"score": 1, "local": 5, "reference": 9}


def read_features(phase, case):
    with np.load(OUT / "features" / phase / (case + ".npz"), allow_pickle=False) as z:
        return z["x"], z["y"], z["ref_counts"], z["totals"]


def case_seed(case, stream):
    return np.random.default_rng([42, int(case.rsplit("_", 1)[1]), stream])


def train(protocol):
    rows, labels, weights = [], [], []
    detail = []
    for case in protocol["train"]:
        x, y, counts, _ = read_features("train", case)
        rng = case_seed(case, 1)
        record = {"patient_id": case, "reference_counts": counts.tolist(), "sampled": [0, 0]}
        if min(counts) >= 32:
            selected = []
            for i, label in enumerate([1, 2]):
                eligible = np.flatnonzero(y == label)
                picked = rng.choice(eligible, min(1000, len(eligible)), replace=False)
                record["sampled"][i] = len(picked)
                selected.extend(picked)
            if selected:
                rows.append(x[selected])
                labels.append(y[selected] == 1)
                weights.append(np.full(len(selected), 1000.0 / len(selected)))
        detail.append(record)
    x, y, weights = np.concatenate(rows).astype(np.float64), np.concatenate(labels), np.concatenate(weights)
    models = {}
    for arm, dim in DIMS.items():
        scaler = StandardScaler().fit(x[:, :dim], sample_weight=weights)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            reg = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")
            reg.fit(scaler.transform(x[:, :dim]), y, sample_weight=weights)
        models[arm] = {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
                       "coefficients": reg.coef_[0].tolist(), "intercept": float(reg.intercept_[0])}
    return {"models": models, "train_cases": detail, "scikit_learn": sklearn.__version__}


def predict(x, counts, model):
    if min(counts) < 32:
        return np.zeros(len(x))
    n = len(model["mean"])
    return expit(((x[:, :n] - model["mean"]) / model["scale"]) @ model["coefficients"] + model["intercept"])


def calibration(protocol, fitted):
    thresholds = protocol["thresholds"]
    scores = {arm: [] for arm in DIMS}
    for case in protocol["calibrate"]:
        x, y, counts, (old_tp, pred, true) = read_features("calibrate", case)
        truth_tc = (y == 1) | (y == 4)
        for arm in DIMS:
            p = predict(x, counts, fitted["models"][arm])
            case_scores = []
            for t in thresholds:
                choose = p > t
                case_scores.append(dice(old_tp + truth_tc[choose].sum(), pred + choose.sum(), true))
            scores[arm].append(case_scores)
    result = {}
    for arm in DIMS:
        means = np.mean(scores[arm], axis=0)
        best = max(range(len(thresholds)), key=lambda i: (means[i], thresholds[i]))
        result[arm] = {"threshold": thresholds[best], "mean_tc_dice": means.tolist(),
                       "per_calibration_patient_tc_dice": scores[arm]}
    return result


def pairs(x, y, case):
    groups = np.floor(x[:, 0].astype(np.float64) / 0.1).astype(int)
    # Sort once to avoid traversing all original edema voxels for every bin.
    valid = np.flatnonzero((y == 1) | (y == 2))
    order = valid[np.argsort(groups[valid], kind="stable")]
    breaks = np.flatnonzero(np.diff(groups[order])) + 1
    pos, neg = [], []
    rng = case_seed(case, 2)
    for ids in np.split(order, breaks):
        a, b = ids[y[ids] == 1], ids[y[ids] == 2]
        n = min(len(a), len(b), 32)
        if n:
            pos.extend(rng.choice(a, n, replace=False))
            neg.extend(rng.choice(b, n, replace=False))
    return np.asarray(pos, dtype=np.int64), np.asarray(neg, dtype=np.int64)


def evaluate_case(case, fitted, thresholds, baseline, label_path):
    x, y, counts, (old_tp, pred_size, true_size) = read_features("holdout", case)
    pred = np.asarray(nib.load(str(BASELINE / "predictions" / (case + ".nii.gz"))).dataobj)
    gt = nib.load(str(label_path))
    truth = np.asarray(gt.dataobj)
    edema = pred == 2
    true_tc = (truth == 1) | (truth == 4)
    assert np.array_equal(y, truth[edema])
    old_tc = (pred == 1) | (pred == 4)
    gt_spacing = gt.header.get_zooms()[:3]
    original = binary_metrics(old_tc, true_tc, gt_spacing)
    assert original["dice"] == float(baseline["TC_dice"])
    assert original["hd95_mm"] == float(baseline["TC_hd95_mm"])
    assert (int(np.count_nonzero(old_tc & true_tc)), int(old_tc.sum()), int(true_tc.sum())) == (old_tp, pred_size, true_size)
    if min(counts) >= 32:
        pos, neg = pairs(x, y, case)
    else:
        pos = neg = np.array([], dtype=np.int64)
    if len(pos):
        assert np.max(np.abs(x[pos, 0].astype(float) - x[neg, 0])) <= 0.100001
    base_macro = np.mean([float(baseline[reg + "_dice"]) for reg in ("WT", "TC", "ET")])
    row = {"patient_id": case, "original_edema_voxels": int(edema.sum()),
           "confident_core_voxels": int(counts[0]), "confident_edema_voxels": int(counts[1]),
           "matched_pairs": len(pos), "baseline_tc_tp": int(old_tp), "baseline_tc_fp": int(pred_size - old_tp),
           "baseline_tc_dice": original["dice"], "baseline_tc_hd95_mm": original["hd95_mm"],
           "baseline_macro_dice": base_macro}
    changes = {}
    for arm in DIMS:
        p = predict(x, counts, fitted["models"][arm])
        rank = float(np.mean((p[pos] > p[neg]).astype(float) + 0.5 * (p[pos] == p[neg]))) if len(pos) else None
        changed = p > thresholds[arm]["threshold"]
        changes[arm] = np.packbits(changed, bitorder="big")
        add = np.bincount(y[changed], minlength=5)
        tp, fp = int(add[1] + add[4]), int(add[2] + add[0])
        assert tp + fp == int(changed.sum())
        new = pred.copy()
        new[edema] = np.where(changed, 1, 2)
        assert np.array_equal(new == 4, pred == 4) and np.array_equal(new != 0, pred != 0)
        if changed.any():
            new_tc = (new == 1) | (new == 4)
            metrics = binary_metrics(new_tc, true_tc, gt_spacing)
        else:
            metrics = original
        assert metrics["dice"] == dice(old_tp + tp, pred_size + tp + fp, true_size)
        values = {"match": rank, "tc_dice": metrics["dice"], "tc_hd95_mm": metrics["hd95_mm"],
                  "macro_dice": base_macro + (metrics["dice"] - original["dice"]) / 3,
                  "added_tp": tp, "added_fp": fp, "added_true_1": int(add[1]), "added_true_4": int(add[4]),
                  "added_false_2": int(add[2]), "added_false_0": int(add[0])}
        row.update({arm + "_" + key: val for key, val in values.items()})
    path = OUT / "changes" / (case + ".npz")
    with path.open("wb") as stream:
        np.savez_compressed(stream, **changes)
    return row


def interval(values):
    return paired_interval(values, 10000, 42)


def summary(rows):
    output = {"patients": len(rows), "matched_patients": sum(r["matched_pairs"] > 0 for r in rows),
              "matched_pairs": sum(r["matched_pairs"] for r in rows),
              "missing_reference": sum(min(r["confident_core_voxels"], r["confident_edema_voxels"]) < 32 for r in rows)}
    for key in ["tc_dice", "tc_hd95_mm", "macro_dice"]:
        output["baseline_" + key] = float(np.mean([r["baseline_" + key] for r in rows]))
    for arm in DIMS:
        arm_summary = {}
        for key in ["tc_dice", "tc_hd95_mm", "macro_dice"]:
            scale = 1 if key == "tc_hd95_mm" else 100
            arm_summary[key] = float(np.mean([r[arm + "_" + key] for r in rows]))
            arm_summary[key + "_delta"] = interval([scale * (r[arm+"_"+key] - r["baseline_"+key]) for r in rows])
        for key in ["added_tp","added_fp","added_true_1","added_true_4","added_false_2","added_false_0"]:
            arm_summary[key] = sum(r[arm+"_"+key] for r in rows)
        coords = [r[arm+"_match"] for r in rows if r["matched_pairs"]]
        arm_summary["match"] = float(np.mean(coords)) if coords else None
        diff = np.array([r[arm+"_tc_dice"] - r["baseline_tc_dice"] for r in rows])
        arm_summary["improved_worsened_tied"] = [int((diff>0).sum()), int((diff<0).sum()), int((diff==0).sum())]
        output[arm] = arm_summary
    for a,b in [("reference","local"), ("reference","score"), ("local","score")]:
        output[a + "_minus_" + b + "_match_pp"] = interval([100*(r[a+"_match"]-r[b+"_match"])
                                                            for r in rows if r["matched_pairs"]])
    return output


def evaluate(protocol, freeze):
    fitted, thresholds = freeze["fitted"], freeze["calibration"]
    manifest = load_manifest(MANIFEST)
    with (BASELINE / "per_patient.csv").open() as stream:
        old = {row["patient_id"]:row for row in csv.DictReader(stream)}
    (OUT / "changes").mkdir(exist_ok=True)
    rows = []
    for i, case in enumerate(protocol["holdout"]):
        row = evaluate_case(case, fitted, thresholds, old[case], DEFAULT_DATA_ROOT / manifest["cases"][case]["label"])
        row["historical_low_tc"] = int(case in protocol["historical_low"])
        rows.append(row)
        print("evaluate", i+1, case, flush=True)
    with (OUT / "per_patient.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    write_json(OUT / "summary.json", {"protocol": fingerprint(OUT / "protocol.json"),
               "frozen_models": fingerprint(OUT / "models.json"), "per_patient": fingerprint(OUT / "per_patient.csv"),
               "packbits": "changes/<patient>.npz keys score/local/reference. np.unpackbits(arr,bitorder='big')[:(pred==2).sum()] is the vector of promotions, in XYZ C-order of original edema mask.",
               "all": summary(rows), "historical_low_tc": summary([r for r in rows if r["historical_low_tc"]])})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fit","evaluate"])
    args = parser.parse_args()
    protocol = read_json(OUT / "protocol.json")
    path = OUT / "models.json"
    if args.action == "fit":
        if path.exists():
            raise FileExistsError(path)
        fitted = train(protocol)
        write_json(path, {"protocol":fingerprint(OUT / "protocol.json"), "evaluator":fingerprint(Path(__file__)),
                          "fitted":fitted, "calibration":calibration(protocol, fitted)})
    else:
        if (OUT / "summary.json").exists():
            raise FileExistsError("Completed evaluation exists")
        freeze = read_json(path)
        assert freeze["protocol"] == fingerprint(OUT / "protocol.json")
        assert freeze["evaluator"] == fingerprint(Path(__file__))
        evaluate(protocol, freeze)
