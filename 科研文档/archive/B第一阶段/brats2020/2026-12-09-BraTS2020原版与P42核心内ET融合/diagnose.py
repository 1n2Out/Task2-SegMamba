"""Assess whether development margins reliably rank ET flips after an equal-weight failure."""

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.stats import rankdata

from attribute import OUTPUT, check_geometry, fingerprint, labels, provenance, write_csv
from brats2020.data import write_json
from calibrate import counts_dice

EDGES = (0.0, 0.5, 1.0, 2.0, 4.0)
DIRECTIONS = ("add", "remove")
RANKINGS = ("relative_margin", "p42_margin", "weak_original_margin", "margin_difference")


def mean(values):
    return float(np.mean(values)) if values else None


def read_patient(paths):
    for key in ("truth", "baseline", "core_margins"):
        if fingerprint(Path(paths[key]["path"])) != paths[key]:
            raise ValueError(f"Changed validation input: {paths[key]['path']}")
    ref = nib.load(paths["truth"]["path"])
    baseline = nib.load(paths["baseline"]["path"])
    check_geometry(baseline, ref, paths["baseline"]["path"])
    truth = labels(ref, paths["truth"]["path"]) == 4
    original = labels(baseline, paths["baseline"]["path"])
    core = (original == 1) | (original == 4)
    with np.load(paths["core_margins"]["path"], allow_pickle=False) as arrays:
        a, b = arrays["m0"], arrays["mp"]
    if a.shape != (int(core.sum()),) or a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Invalid development margin arrays")
    return truth[core], original[core] == 4, int(truth.sum()), a, b


def auc(values, correct):
    positive, negative = int(correct.sum()), int((~correct).sum())
    if positive == 0 or negative == 0:
        return None
    return float((rankdata(values)[correct].sum() - positive * (positive + 1) / 2) / (positive * negative))


def audit_patient(patient, y, original, n_true, a, b):
    n_pred = int(original.sum())
    tp = int(np.count_nonzero(original & y))
    baseline = counts_dice(n_true, n_pred, tp)
    rows = []
    for name, selected in (("add", (~original) & (b > 0)), ("remove", original & (b < 0))):
        base, p42 = np.abs(a[selected]), np.abs(b[selected])
        relative = np.divide(p42, base, out=np.full(base.shape, np.inf, dtype=float), where=base != 0)
        correct = y[selected] if name == "add" else ~y[selected]
        rankings = (relative, p42, -base, p42 - base)
        row = {"patient_id": patient, "direction": name,
               **{f"auc_{key}": auc(score, correct) for key, score in zip(RANKINGS, rankings)}}
        for index, low in enumerate(EDGES):
            keep = relative >= low
            band = keep & (relative < EDGES[index + 1]) if index + 1 < len(EDGES) else keep
            correct_kept = int(np.count_nonzero(keep & correct))
            wrong_kept = int(np.count_nonzero(keep & ~correct))
            if name == "add":
                new_pred, new_tp = n_pred + correct_kept + wrong_kept, tp + correct_kept
            else:
                new_pred, new_tp = n_pred - correct_kept - wrong_kept, tp - wrong_kept
            row.update({
                f"correct_band_{index}": int(np.count_nonzero(band & correct)),
                f"wrong_band_{index}": int(np.count_nonzero(band & ~correct)),
                f"et_dice_delta_pp_at_or_above_{index}": 100 * (counts_dice(n_true, new_pred, new_tp) - baseline),
            })
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", type=Path, default=OUTPUT / "validation/summary.json")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT / "validation/diagnosis")
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    summary = json.loads(args.validation.read_text(encoding="utf-8"))
    if summary["split"] != "val" or summary["n_patients"] != 55 or summary["gate"]["passed"]:
        raise ValueError("Expected the complete failed equal-weight development evaluation")
    input_record = summary["outputs"]["patient_artifacts"]
    path = Path(input_record["path"])
    if fingerprint(path) != input_record:
        raise ValueError("Validation artifact inventory changed")
    inputs = json.loads(path.read_text(encoding="utf-8"))
    if len(inputs) != 55:
        raise ValueError("Expected all 55 validation patients for diagnosis")
    rows = [row for patient, paths in inputs.items() for row in audit_patient(patient, *read_patient(paths))]
    directions = {}
    for name in DIRECTIONS:
        group = [row for row in rows if row["direction"] == name]
        aucs = {key: [row[f"auc_{key}"] for row in group if row[f"auc_{key}"] is not None] for key in RANKINGS}
        directions[name] = {
            "auc_patient_equal": {key: {"mean": mean(values), "n_patients": len(values)} for key, values in aucs.items()},
            "bands": [
                {"ratio_start": low, "ratio_end_exclusive": EDGES[i + 1] if i + 1 < len(EDGES) else None,
                 "correct_voxels": sum(row[f"correct_band_{i}"] for row in group),
                 "wrong_voxels": sum(row[f"wrong_band_{i}"] for row in group),
                 "direction_only_et_dice_delta_pp_at_or_above": mean(
                     [row[f"et_dice_delta_pp_at_or_above_{i}"] for row in group])}
                for i, low in enumerate(EDGES)],
        }
    args.output_dir.mkdir(parents=True)
    table = args.output_dir / "per_patient.csv"
    write_csv(table, rows)
    write_json(args.output_dir / "summary.json", {
        **provenance(), "source_code": fingerprint(Path(__file__)), "validation": fingerprint(args.validation),
        "input_inventory": input_record, "output_table": fingerprint(table), "split": "val", "n_patients": 55,
        "scope": "original TC, P42 ET-vs-core sign proposes flipping the original label",
        "auc": "within-patient ranking of correct vs harmful proposed flips, then mean across evaluable patients",
        "dose_response": "apply one direction alone at each lower margin-ratio bound for diagnosis",
        "directions": directions,
    })
    print(f"Development margin diagnosis: {args.output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
