"""Evaluate frozen core-only B/C calibrators against their exact same-pass baseline A."""

import argparse
import csv
import json
import tempfile
from pathlib import Path
from statistics import mean

import numpy as np

from evaluate_brats2020 import PROJECT, sha256
from fit_core_et import BASELINE_SHA, load_fitted, predict_core_labels
from brats2020.compare import paired_interval, read_report
from brats2020.data import RAW_LABELS, check_cache, load_manifest, open_case, save_prediction, write_json
from brats2020.metrics import METRICS, REGIONS, binary_metrics, evaluate_regions
GROUPS = PROJECT / "科研文档/experiments/brats2020/2026-12-02-BraTS2020小增强区漏检诊断/patients.csv"
REFERENCE = PROJECT / "results/brats2020/segmamba-baseline/evaluation/val"
ARMS = ("A", "B", "C")
EVENTS = ("positive_empty_prediction", "positive_zero_overlap", "absent_false_positive")


def check_sources(export, fitted, manifest, smoke):
    ids = export["case_ids"]
    val = manifest["splits"]["val"]
    train = manifest["splits"]["train"]
    if (export["schema_version"] != 1 or export["split"] != "val" or not ids
            or ids != val[:len(ids)] or export["partial"] is not (len(ids) < len(val))):
        raise ValueError("Expected a completed validation export in fixed manifest order")
    fit_ids = fitted["train_case_ids"]
    if not fit_ids or fit_ids != train[:len(fit_ids)] or set(fit_ids).intersection(ids):
        raise ValueError("Fitted patients differ from the fixed training cohort")
    if (fitted["smoke"] is not smoke or export["partial"] is not smoke
            or (len(fit_ids) < len(train)) != smoke):
        raise ValueError("Training fit, evaluation export, and smoke/formal mode must agree")
    if (export["checkpoint_sha256"] != BASELINE_SHA or fitted["checkpoint_sha256"] != BASELINE_SHA
            or export["epoch"] != 100 or export["manifest_sha256"] != manifest["sha256"]
            or fitted["manifest_sha256"] != manifest["sha256"]):
        raise ValueError("Checkpoint or split differs from the planned baseline")


def collect_groups(path, val_ids):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    groups = {row["patient_id"]: row["et_group"] for row in rows}
    if (len(rows) != len(val_ids) or set(groups) != set(val_ids)
            or sorted(groups.values()) != ["absent"] * 5 + ["large"] * 25 + ["small"] * 25):
        raise ValueError("Expected the fixed 55 validation patients and 25/25/5 ET groups")
    return groups


def corrected_mask(baseline, core_index, replacement):
    before = baseline.ravel()[core_index]
    if replacement.shape != before.shape or not np.isin(replacement, (1, 4)).all():
        raise ValueError("Correction must supply one original core label (1/4) per core voxel")
    corrected = baseline.copy(order="C")
    corrected.ravel()[core_index] = replacement
    if not (np.array_equal(corrected != 0, baseline != 0)
            and np.array_equal(np.isin(corrected, (1, 4)), np.isin(baseline, (1, 4)))):
        raise ValueError("Correction changed a WT/TC mask voxel")
    return corrected


def summarize_flips(before, after, target_et):
    promote = (before == 1) & (after == 4)
    demote = (before == 4) & (after == 1)
    return {
        "1_to_4_corrected_et": int(np.count_nonzero(promote & target_et)),
        "1_to_4_introduced_et_error": int(np.count_nonzero(promote & ~target_et)),
        "4_to_1_corrected_et": int(np.count_nonzero(demote & ~target_et)),
        "4_to_1_introduced_et_error": int(np.count_nonzero(demote & target_et)),
    }


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_case(case_id, group, package, metadata, image, target, fitted, output, reference, save_masks):
    baseline = package["baseline"]
    core = package["core_index"]
    m, x, y = (package[key] for key in ("m", "x", "y"))
    if (baseline.shape != target.shape or baseline.dtype != np.uint8
            or not np.isin(baseline, RAW_LABELS).all()
            or core.dtype != np.int32 or not np.array_equal(core, np.flatnonzero(np.isin(baseline, (1, 4))))):
        raise ValueError(f"Invalid baseline shape/labels or core index: {case_id}")
    before = baseline.ravel()[core]
    core_et = target.ravel()[core] == 4
    coords = np.unravel_index(core, target.shape)
    cache_t1ce = image[coords[0], 1, coords[1], coords[2]]
    if (m.dtype != np.float32 or x.dtype != np.float32 or y.dtype != np.uint8
            or m.shape != core.shape or not np.isfinite(m).all() or not np.isfinite(x).all()
            or not np.array_equal(x, cache_t1ce) or not np.array_equal(y, core_et)
            or not np.array_equal(before == 4, m > 0)):
        raise ValueError(f"Misaligned margin/T1ce/GT data: {case_id}")
    truth_xyz = np.moveaxis(target, 0, -1)
    truth_et = truth_xyz == 4
    target_count = int(truth_et.sum())
    if target_count != reference["et"]["target_voxels"] or (group == "absent") != (target_count == 0):
        raise ValueError(f"Ground truth/reference group mismatch: {case_id}")
    paired = {"patient_id": case_id, "et_group": group, "ET_target_voxels": target_count, "core_voxels": len(core)}
    for arm in ARMS:
        if arm == "A":
            replacement, mask = before, baseline
        else:
            replacement = predict_core_labels(arm, fitted, m, x, before)
            mask = corrected_mask(baseline, core, replacement)
        mask_xyz = np.moveaxis(mask, 0, -1)
        et = mask_xyz == 4
        if arm == "A":
            baseline_scores = evaluate_regions(mask_xyz, truth_xyz, metadata["spacing_xyz_mm"])
            scores = baseline_scores
        else:
            # WT and TC masks were checked voxel-for-voxel above.
            scores = dict(baseline_scores, ET=binary_metrics(et, truth_et, metadata["spacing_xyz_mm"]))
        if save_masks:
            save_prediction(mask_xyz, metadata, output / arm / "predictions" / (case_id + ".nii.gz"))
        overlap = int(np.count_nonzero(truth_et & et))
        predicted = int(et.sum())
        if arm == "A":
            for region in REGIONS:
                paired[f"A_minus_historical_{region}_dice_pp"] = 100 * (scores[region]["dice"] - reference["dice"][region])
                paired[f"A_minus_historical_{region}_hd95_mm"] = scores[region]["hd95_mm"] - reference["hd95_mm"][region]
        values = {f"{region}_{metric}": scores[region][metric] for region in REGIONS for metric in METRICS}
        values.update(summarize_flips(before, replacement, core_et))
        values.update({
            "macro_dice": mean(scores[region]["dice"] for region in REGIONS),
            "ET_prediction_voxels": predicted, "ET_overlap_voxels": overlap,
            "ET_false_positive_voxels": predicted - overlap,
            "positive_empty_prediction": int(target_count > 0 and predicted == 0),
            "positive_zero_overlap": int(target_count > 0 and overlap == 0),
            "absent_false_positive": int(target_count == 0 and predicted > 0),
        })
        paired.update({f"{arm}_{key}": value for key, value in values.items()})
    return paired


def summarize_pairs(rows, smoke):
    small = [r for r in rows if r["et_group"] == "small"]
    positive = [r for r in rows if r["ET_target_voxels"] > 0]
    negative = [r for r in rows if r["ET_target_voxels"] == 0]
    measures = {
        "macro_dice_pp": (rows, "macro_dice", 100),
        "small_et_dice_pp": (small, "ET_dice", 100),
        "small_et_precision_pp": (small, "ET_precision", 100),
        "small_et_recall_pp": (small, "ET_recall", 100),
        "positive_et_hd95_mm": (positive, "ET_hd95_mm", 1),
        "absent_et_fp_voxels_per_patient": (negative, "ET_false_positive_voxels", 1),
    }
    means, events, deltas = {}, {}, {}
    for arm in ARMS:
        means[arm] = {name: (mean(r[f"{arm}_{key}"] * scale for r in group) if group else None)
                      for name, (group, key, scale) in measures.items()}
        events[arm] = {key: [r["patient_id"] for r in rows if r[f"{arm}_{key}"]] for key in EVENTS}
    for a, b in (("A", "B"), ("A", "C"), ("B", "C")):
        deltas[f"{b}_minus_{a}"] = {}
        for name, (group, key, scale) in measures.items():
            diffs = [(r[f"{b}_{key}"] - r[f"{a}_{key}"]) * scale for r in group]
            interval = paired_interval(diffs, draws=10000, seed=42)
            interval.update(increased_numeric=sum(d > 0 for d in diffs), decreased_numeric=sum(d < 0 for d in diffs))
            deltas[f"{b}_minus_{a}"][name] = interval
    checks = None
    if not smoke:
        checks = {"small_et_gain_vs_A_at_least_1pp": deltas["C_minus_A"]["small_et_dice_pp"]["mean_delta"] >= 1.0,
                  "macro_dice_vs_A_non_decreasing": deltas["C_minus_A"]["macro_dice_pp"]["mean_delta"] >= 0,
                  "small_et_gain_vs_B_at_least_half_pp": deltas["C_minus_B"]["small_et_dice_pp"]["mean_delta"] >= 0.5}
        checks.update({f"{key}_vs_A_non_increasing": len(events["C"][key]) <= len(events["A"][key]) for key in EVENTS})
    return {"n_patients": len(rows), "n_small_et": len(small), "n_positive": len(positive), "n_absent": len(negative),
            "means": means, "event_patients": events, "paired_deltas": deltas,
            "bootstrap": {"draws": 10000, "seed": 42, "unit": "patient", "interval": "95% percentile"},
            "numeric_screening_checks": checks, "passed_numeric_gates": None if smoke else all(checks.values())}


def evaluate(args):
    export_path = args.export_dir / "export.json"
    export = json.loads(export_path.read_text(encoding="utf-8"))
    fitted = load_fitted(args.calibrator)
    manifest = load_manifest(export["manifest_path"])
    check_sources(export, fitted, manifest, args.smoke)
    groups = collect_groups(args.groups, manifest["splits"]["val"])
    if args.groups.resolve() != GROUPS.resolve() and groups != collect_groups(GROUPS, manifest["splits"]["val"]):
        raise ValueError("ET groups differ from the registered fixed list")
    reference_summary, reference = read_report(args.reference_dir)
    if (reference_summary["split"] != "val" or reference_summary["partial_evaluation"]
            or reference_summary["smoke_checkpoint"] or reference_summary["checkpoint"]["sha256"] != BASELINE_SHA
            or reference_summary["manifest_sha256"] != manifest["sha256"] or set(reference) != set(groups)):
        raise ValueError("Expected the formal full validation reference for the original baseline")
    cache, root = Path(export["cache_dir"]), Path(export["data_root"])
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix="." + output.name + "-") as stage:
        staging = Path(stage) / "results"
        staging.mkdir()
        rows = []
        for case_id in export["case_ids"]:
            metadata = check_cache(cache, manifest["cases"][case_id], root)
            image, target = open_case(cache, case_id)
            with np.load(args.export_dir / "cases" / (case_id + ".npz"), allow_pickle=False) as package:
                rows.append(evaluate_case(case_id, groups[case_id], package, metadata, image, target, fitted, staging,
                                          reference[case_id], not args.skip_predictions))
        summary = summarize_pairs(rows, args.smoke)
        summary.update(split="val", smoke=args.smoke, manifest_sha256=manifest["sha256"], checkpoint_sha256=BASELINE_SHA,
                       calibrator_sha256=sha256(args.calibrator), export_sha256=sha256(export_path),
                       export_dir=str(args.export_dir.resolve()), calibrator_path=str(args.calibrator.resolve()),
                       reference_dir=str(args.reference_dir.resolve()), groups_sha256=sha256(args.groups),
                       wt_tc_voxelwise_identical=True, saved_predictions=not args.skip_predictions)
        write_csv(staging / "paired_patients.csv", rows)
        write_json(staging / "summary.json", summary)
        staging.rename(output)
    print(f"{len(rows)} validation patients | smoke={args.smoke} | {output / 'summary.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-dir", type=Path, required=True)
    parser.add_argument("--calibrator", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--groups", type=Path, default=GROUPS)
    parser.add_argument("--reference-dir", type=Path, default=REFERENCE)
    parser.add_argument("--smoke", action="store_true", help="Require a partial validation export and smoke calibrator")
    parser.add_argument("--skip-predictions", action="store_true", help="Skip writing A/B/C NIfTI masks")
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
