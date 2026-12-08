"""Audit and compare the frozen P42 and original SegMamba validation runs."""

import argparse
import csv
import json
import math
from pathlib import Path
import sys

import nibabel as nib
import numpy as np

REPO = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(REPO), str(REPO.parent / "common")]

from brats2020.compare import paired_interval, read_report
from brats2020.data import RAW_LABELS, UNIT_SCALE_MM, load_manifest, write_json
from brats2020.metrics import REGIONS
from evaluate_brats2020 import sha256


RESULTS = REPO / "results/brats2020"
RUN = RESULTS / "segmamba-confusion-pair-seed42"
BASELINE = RESULTS / "analysis/2026-12-02-small-et-val/baseline"
CANONICAL_BASELINE = RESULTS / "segmamba-baseline/evaluation/val"
GROUPS = Path(__file__).resolve().parents[1] / "2026-12-02-BraTS2020小增强区漏检诊断/patients.csv"
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 42
LABEL_INDEX = {label: i for i, label in enumerate(RAW_LABELS)}


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def checked_labels(image, path):
    array = np.asanyarray(image.dataobj)
    if not np.isin(array, RAW_LABELS).all():
        raise ValueError(f"Invalid BraTS label in {path}")
    return array.astype(np.uint8, copy=False)


def metrics_from_prediction(directory, case, reference, truth, score, voxel_volume):
    path = directory / "predictions" / f"{case}.nii.gz"
    image = nib.load(str(path))
    if (image.shape != reference.shape
            or image.header.get_xyzt_units()[0] != reference.header.get_xyzt_units()[0]
            or not np.allclose(image.affine, reference.affine, rtol=0, atol=1e-4)
            or not np.allclose(image.header.get_zooms()[:3], reference.header.get_zooms()[:3], rtol=0, atol=1e-6)):
        raise ValueError(f"Prediction geometry differs from ground truth: {path}")
    prediction = checked_labels(image, path)
    codes = 5 * truth + prediction
    full = np.bincount(codes.ravel(), minlength=25).reshape(5, 5)
    matrix = full[np.ix_(RAW_LABELS, RAW_LABELS)]

    values = {}
    for region, labels in REGIONS.items():
        indices = [LABEL_INDEX[label] for label in labels]
        target_size = int(matrix[indices, :].sum())
        predicted_size = int(matrix[:, indices].sum())
        overlap = int(matrix[np.ix_(indices, indices)].sum())
        dice = 2 * overlap / (target_size + predicted_size) if target_size + predicted_size else 1.0
        if not math.isclose(dice, score["dice"][region], rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"Saved {region} mask and score disagree for {path}")
        values[f"{region}_dice_percent"] = 100 * dice
        values[f"{region}_hd95_mm"] = score["hd95_mm"][region]
    et_index = LABEL_INDEX[4]
    target_size = int(matrix[et_index, :].sum())
    predicted_size = int(matrix[:, et_index].sum())
    overlap = int(matrix[et_index, et_index])
    if (target_size, predicted_size) != (score["et"]["target_voxels"], score["et"]["prediction_voxels"]):
        raise ValueError(f"Saved ET counts and score disagree for {path}")
    values.update(
        macro_dice_percent=float(np.mean([values[f"{region}_dice_percent"] for region in REGIONS])),
        macro_hd95_mm=float(np.mean([values[f"{region}_hd95_mm"] for region in REGIONS])),
        ET_precision_percent=100 * (overlap / predicted_size if predicted_size else (target_size == 0)),
        ET_recall_percent=100 * (overlap / target_size if target_size else (predicted_size == 0)),
        ET_predicted_voxels=predicted_size,
        ET_overlap_voxels=overlap,
        ET_false_positive_mm3=(predicted_size - overlap) * voxel_volume,
        positive_empty_prediction=(target_size > 0 and predicted_size == 0),
        positive_zero_overlap=(target_size > 0 and overlap == 0),
        negative_false_positive=(target_size == 0 and predicted_size > 0),
    )
    return values, matrix


def metric(rows, key):
    reference = [row[f"baseline_{key}"] for row in rows]
    candidate = [row[f"candidate_{key}"] for row in rows]
    return {
        "baseline": float(np.mean(reference)), "candidate": float(np.mean(candidate)),
        **paired_interval([b - a for a, b in zip(reference, candidate)], BOOTSTRAP_DRAWS, BOOTSTRAP_SEED),
    }


def event(rows, key):
    before = {row["patient_id"] for row in rows if row[f"baseline_{key}"]}
    after = {row["patient_id"] for row in rows if row[f"candidate_{key}"]}
    return {
        "denominator": len(rows), "baseline": len(before), "candidate": len(after),
        "new": sorted(after - before), "resolved": sorted(before - after), "persistent": sorted(before & after),
        "rate_delta_pp": paired_interval(
            [100 * (int(row["patient_id"] in after) - int(row["patient_id"] in before)) for row in rows],
            BOOTSTRAP_DRAWS, BOOTSTRAP_SEED),
    }


def row_normalized_confusions(matrices):
    output = []
    for true_index, label in enumerate(RAW_LABELS):
        present = [pair for pair in matrices if pair["baseline"][true_index].sum() > 0]
        for pred_index, predicted in enumerate(RAW_LABELS):
            before, after = [
                [100 * pair[model][true_index, pred_index] / pair[model][true_index].sum()
                 for pair in present] for model in ("baseline", "candidate")
            ]
            output.append({
                "true_label": label, "predicted_label": predicted, "n_patients": len(present),
                "baseline_percent": float(np.mean(before)), "candidate_percent": float(np.mean(after)),
                **paired_interval([b - a for a, b in zip(before, after)], BOOTSTRAP_DRAWS, BOOTSTRAP_SEED),
            })
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, default=RUN / "evaluation/val")
    parser.add_argument("--output-dir", type=Path, default=RUN / "comparison/validation")
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    candidate_report, candidate = read_report(args.candidate)
    base_report, baseline = read_report(BASELINE)
    canonical_report, canonical = read_report(CANONICAL_BASELINE)
    assert baseline == canonical and base_report["checkpoint"] == canonical_report["checkpoint"]
    source = candidate_report["source_config"]
    data_root = Path(source["data_root"])
    manifest = load_manifest(data_root / "split_seed42.json")
    patients = manifest["splits"]["val"]
    with GROUPS.open(newline="", encoding="utf-8") as stream:
        group_rows = list(csv.DictReader(stream))
    groups = {row["patient_id"]: row for row in group_rows}
    assert len(patients) == len(groups) == len(group_rows) == 55
    assert set(patients) == set(groups) == set(baseline) == set(candidate)
    assert candidate_report["training"]["finished"] and candidate_report["checkpoint_load"] == "strict_parent"
    assert candidate_report["checkpoint"]["epoch"] == candidate_report["training"]["best_validation_epoch"]
    for report in (base_report, candidate_report):
        assert report["split"] == "val" and not report["partial_evaluation"] and not report["smoke_checkpoint"]
        assert report["manifest_sha256"] == manifest["sha256"] and report["protocol"] == base_report["protocol"]
        assert sha256(Path(report["checkpoint"]["path"])) == report["checkpoint"]["sha256"]
    for key in ("precision", "roi_size", "window_batch_size", "overlap", "blend_mode", "output_device", "tta"):
        assert base_report["efficiency"]["protocol"][key] == candidate_report["efficiency"]["protocol"][key]

    rows, matrices, confusion_rows = [], [], []
    for case in patients:
        truth_path = data_root / manifest["cases"][case]["label"]
        reference = nib.load(str(truth_path))
        truth = checked_labels(reference, truth_path)
        spacing = np.array(reference.header.get_zooms()[:3]) * UNIT_SCALE_MM[reference.header.get_xyzt_units()[0]]
        voxel_volume = float(np.prod(spacing))
        target_count = int(np.count_nonzero(truth == 4))
        assert target_count == int(groups[case]["gt_et_voxels"])
        row = {"patient_id": case, "et_group": groups[case]["et_group"], "ET_target_voxels": target_count,
               "voxel_volume_mm3": voxel_volume}
        pair = {}
        for model, directory, scores in (("baseline", BASELINE, baseline), ("candidate", args.candidate, candidate)):
            values, pair[model] = metrics_from_prediction(directory, case, reference, truth, scores[case], voxel_volume)
            row.update({f"{model}_{key}": value for key, value in values.items()})
            confusion_rows.append({"patient_id": case, "model": model, **{
                f"{label}_to_{predicted}": int(pair[model][i, j])
                for i, label in enumerate(RAW_LABELS) for j, predicted in enumerate(RAW_LABELS)
            }})
        assert np.array_equal(pair["baseline"].sum(axis=1), pair["candidate"].sum(axis=1))
        for key in ("macro_dice_percent", *(f"{region}_dice_percent" for region in REGIONS), "ET_false_positive_mm3"):
            row[f"{key}_delta"] = row[f"candidate_{key}"] - row[f"baseline_{key}"]
        rows.append(row)
        matrices.append(pair)

    positive = [row for row in rows if row["ET_target_voxels"] > 0]
    negative = [row for row in rows if row["ET_target_voxels"] == 0]
    small = [row for row in positive if row["et_group"] == "small"]
    assert (len(positive), len(negative), len(small)) == (50, 5, 25)
    overall = {f"{name}_{key}": metric(rows, f"{name}_{key}") for name in ("macro", *REGIONS)
               for key in ("dice_percent", "hd95_mm")}
    for model, report in (("baseline", base_report), ("candidate", candidate_report)):
        assert math.isclose(overall["macro_dice_percent"][model] / 100, report["mean_dice"], abs_tol=1e-12)
        assert math.isclose(overall["macro_hd95_mm"][model], report["mean_hd95_mm"], abs_tol=1e-12)
    positive_metrics = {key: metric(positive, key) for key in ("macro_dice_percent", "ET_dice_percent", "ET_hd95_mm")}
    small_metrics = {f"ET_{key}": metric(small, f"ET_{key}") for key in
                     ("dice_percent", "precision_percent", "recall_percent", "hd95_mm")}
    events = {key: event(positive, key) for key in ("positive_empty_prediction", "positive_zero_overlap")}
    events["negative_false_positive"] = event(negative, "negative_false_positive")
    negative_fp = {model: math.fsum(row[f"{model}_ET_false_positive_mm3"] for row in negative)
                   for model in ("baseline", "candidate")}
    negative_fp_delta = paired_interval([row["ET_false_positive_mm3_delta"] for row in negative],
                                        BOOTSTRAP_DRAWS, BOOTSTRAP_SEED)
    rankings = sorted(rows, key=lambda row: (-row["macro_dice_percent_delta"], row["patient_id"]))
    deltas = np.array([row["macro_dice_percent_delta"] for row in rows])
    checks = {
        "overall_macro_dice_gain_at_least_0_50_pp": overall["macro_dice_percent"]["mean_delta"] >= 0.50,
        "positive_macro_dice_improves": positive_metrics["macro_dice_percent"]["mean_delta"] > 0,
        "small_et_dice_delta_at_least_minus_0_50_pp": small_metrics["ET_dice_percent"]["mean_delta"] >= -0.50,
        **{f"{key}_does_not_increase": counts["candidate"] <= counts["baseline"] for key, counts in events.items()},
        "negative_fp_volume_at_most_110_percent": negative_fp["candidate"] <= 1.1 * negative_fp["baseline"],
        "positive_et_hd95_at_most_110_percent": (
            positive_metrics["ET_hd95_mm"]["candidate"] <= 1.1 * positive_metrics["ET_hd95_mm"]["baseline"]),
    }
    confusion = row_normalized_confusions(matrices)
    outcome = {
        "split": "val", "n_patients": len(rows), "manifest_sha256": manifest["sha256"],
        "bootstrap": {"draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED, "direction": "P42 minus baseline"},
        "checkpoints": {"baseline": base_report["checkpoint"], "candidate": candidate_report["checkpoint"]},
        "scoring_sources": {"baseline": str(BASELINE), "candidate": str(args.candidate.resolve())},
        "fixed_et_groups": {"path": str(GROUPS), "sha256": sha256(GROUPS)},
        "overall": overall, "positive_et": positive_metrics, "small_et": small_metrics,
        "et_events": events,
        "negative_et_fp_mm3": {**negative_fp, "limit": 1.1 * negative_fp["baseline"],
                              "total_delta": negative_fp["candidate"] - negative_fp["baseline"],
                              "total_delta_ci95": [value * len(negative) for value in negative_fp_delta["ci95"]],
                              "by_case": {row["patient_id"]: {model: row[f"{model}_ET_false_positive_mm3"]
                                          for model in ("baseline", "candidate")} for row in negative}},
        "macro_dice_patient_deltas_pp": {
            "improved": int(np.count_nonzero(deltas > 1e-12)), "declined": int(np.count_nonzero(deltas < -1e-12)),
            "tied": int(np.count_nonzero(np.abs(deltas) <= 1e-12)),
            "quantiles": dict(zip(("min", "q25", "median", "q75", "max"),
                                  np.percentile(deltas, [0, 25, 50, 75, 100]).tolist())),
            "top_three": [{"patient_id": row["patient_id"], "delta_pp": row["macro_dice_percent_delta"]}
                          for row in rankings[:3]],
            "worst_three": [{"patient_id": row["patient_id"], "delta_pp": row["macro_dice_percent_delta"]}
                            for row in reversed(rankings[-3:])],
            "after_excluding_top_three": metric(rankings[3:], "macro_dice_percent"),
        },
        "confusion_mean_percent_by_true_label": confusion,
        "screening": {"all_passed": all(checks.values()), "checks": checks},
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_csv(args.output_dir / "paired_patients.csv", rows)
    write_csv(args.output_dir / "confusion_by_patient.csv", confusion_rows)
    write_json(args.output_dir / "comparison.json", outcome)
    print(json.dumps({"screening": outcome["screening"], "overall_macro_dice": overall["macro_dice_percent"],
                      "output": str(args.output_dir)}, indent=2))


if __name__ == "__main__":
    main()
