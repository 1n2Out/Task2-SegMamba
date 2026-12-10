"""Evaluate five frozen BraTS2020 rules and apply the development and internal-test gates."""

import argparse
import json
import math
import time
from contextlib import ExitStack
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from attribute import GROUPS, OUTPUT, check_geometry, fingerprint, labels, provenance, read_groups, spacing, write_csv
from brats2020.compare import paired_interval
from brats2020.data import load_manifest, save_prediction, write_json
from brats2020.metrics import PROTOCOL, REGIONS, evaluate_regions
from calibrate import EVENTS, event_flags, reference_from_manifest
from infer import (
    NAMES, RULES, Inference, add_input_arguments, argmax_xyz, assert_preserved, core_margin, core_mask,
    historical_reports, relabel,
)

MODELS = ("baseline", "p42", "calibrated", "ordinary", "candidate")
BOOTSTRAP = {"draws": 10_000, "seed": 42}
TEST_SMALL_RULE = "smallest 25 ET-positive test cases by GT physical ET volume, ties by patient ID"
COLUMNS = [f"{r}_{m}" for r in REGIONS for m in ("dice", "hd95_mm")]
ET_EXPLANATIONS = ("ET_dice", "ET_hd95_mm", "ET_precision", "ET_recall")


def synthetic_checks():
    original = np.array([0, 1, 2, 4, 1, 4], dtype=np.uint8).reshape(1, 2, 3)
    core = core_mask(original)
    scores = np.array([0, 0, 1, -1], dtype=np.float32)
    out = relabel(original, core, scores, 0.0)
    expected = np.array([0, 1, 2, 4, 4, 1], dtype=np.uint8).reshape(original.shape)
    np.testing.assert_array_equal(out, expected)
    assert_preserved(original, out)
    np.testing.assert_array_equal(relabel(original, core, scores + 0.25, 0.25), expected)
    empty = np.array([0, 2], dtype=np.uint8).reshape(1, 1, 2)
    np.testing.assert_array_equal(relabel(empty, core_mask(empty), np.array([]), 0.0), empty)
    logits = torch.zeros((4, 1, 1, 4))
    for channel in range(4):
        logits[channel, 0, 0, channel] = 1
    np.testing.assert_array_equal(argmax_xyz(logits).ravel(), [0, 1, 2, 4])
    a = nib.Nifti1Image(original, np.eye(4))
    affine = np.eye(4)
    affine[0, 3] = 2
    b = nib.Nifti1Image(original, affine)
    for image in (a, b):
        image.header.set_xyzt_units("mm")
    check_geometry(a, a, "matching synthetic geometry")
    try:
        check_geometry(b, a, "shifted synthetic geometry")
    except ValueError:
        pass
    else:
        raise AssertionError("Geometry mismatch was accepted")
    print("Synthetic tie, empty TC, label mapping, exchange, and geometry checks passed")


def code_files():
    here = Path(__file__).resolve().parent
    from attribute import REPO
    files = [here / name for name in ("attribute.py", "infer.py", "calibrate.py", "evaluate.py")]
    files += [REPO / name for name in ("evaluate_brats2020.py", "train_brats2020.py", "model_segmamba/experiment.py",
                                      "model_segmamba/segmamba.py")]
    files += [REPO.parent / "common/brats2020" / name for name in ("compare.py", "data.py", "metrics.py")]
    return [fingerprint(path) for path in files]


def is_current(saved):
    return fingerprint(Path(saved["path"])) == saved


def mean(values):
    return math.fsum(values) / len(values) if len(values) else None


def metric(rows, model, key, reference="baseline", interval=False):
    before, after = ([row[f"{name}_{key}"] for row in rows] for name in (reference, model))
    deltas = [b - a for a, b in zip(before, after)]
    if key.endswith("dice"):
        deltas = [value * 100 for value in deltas]
    result = {"n_patients": len(rows), "reference": mean(before), "model": mean(after), "delta": mean(deltas),
              "delta_units": "percentage points" if key.endswith("dice") else
                             ("mm" if key.endswith("hd95_mm") else "fraction")}
    if interval:
        result["ci95"] = paired_interval(deltas, **BOOTSTRAP)["ci95"]
    return result


def events(rows, model):
    out = {}
    for flag in EVENTS:
        positive = flag != "negative_false_positive"
        group = [row for row in rows if (row["ET_target_voxels"] > 0) == positive]
        before, after = [{row["patient_id"] for row in group if row[f"{name}_{flag}"]}
                         for name in ("baseline", model)]
        out[flag] = {"n_patients": len(group), "baseline": len(before), "model": len(after),
                     "new": sorted(after - before), "resolved": sorted(before - after),
                     "persistent": sorted(before & after)}
    return out


def score(raw, truth, spacing_mm):
    scores = evaluate_regions(raw, truth, spacing_mm)
    true_et, pred_et = truth == 4, raw == 4
    n_true, n_pred = int(true_et.sum()), int(pred_et.sum())
    overlap = int(np.count_nonzero(true_et & pred_et))
    return {
        **{f"{r}_{m}": scores[r][m] for r in REGIONS for m in ("dice", "hd95_mm", "precision", "recall")},
        "ET_prediction_voxels": n_pred, "ET_overlap_voxels": overlap,
        "ET_false_positive_mm3": (n_pred - overlap) * float(np.prod(spacing_mm)),
        **dict(zip(EVENTS, event_flags(n_true, n_pred, overlap))),
    }


def diagnostic(a, b, original_inside, true_inside, scale):
    """Describe correct and harmful flips by direction and strength on development data."""
    fused = (a + b) * 0.5
    target_a = original_inside == 4
    target_b = (fused > 0) | ((fused == 0) & target_a)
    additions, deletions = target_b & ~target_a, target_a & ~target_b
    stats = {}
    for name, selection in (("weak", np.abs(fused) <= scale), ("strong", np.abs(fused) > scale)):
        for kind, flipped in (("added", additions), ("removed", deletions)):
            correct = true_inside if kind == "added" else ~true_inside
            stats[f"{name}_{kind}_correct"] = int(np.count_nonzero(selection & flipped & correct))
            stats[f"{name}_{kind}_wrong"] = int(np.count_nonzero(selection & flipped & ~correct))
    return stats


def summarize(rows, phase):
    positive = [row for row in rows if row["ET_target_voxels"] > 0]
    negative = [row for row in rows if row["ET_target_voxels"] == 0]
    small = [row for row in rows if row["et_group"] == "small"]
    overall = {model: {key: metric(rows, model, key, interval=key in ("ET_dice", "ET_hd95_mm"))
                       for key in COLUMNS} for model in MODELS}
    group_metrics = {
        name: {model: {key: metric(group, model, key) for key in ET_EXPLANATIONS} for model in MODELS}
        for name, group in (("positive", positive), ("small", small), ("negative", negative))
    }
    changes = {model: events(rows, model) for model in MODELS}
    ranking = sorted(rows, key=lambda row: (row["baseline_ET_dice"] - row["candidate_ET_dice"], row["patient_id"]))
    preserved = {
        "candidate_wt_tc_masks_identical": all(row["wt_tc_masks_identical"] for row in rows),
        **{f"candidate_{key}_identical": all(row[f"candidate_{key}"] == row[f"baseline_{key}"] for row in rows)
           for key in COLUMNS if not key.startswith("ET")},
    }
    gain = overall["candidate"]["ET_dice"]["delta"]
    calibration = metric(rows, "candidate", "ET_dice", "calibrated", interval=True)
    checks = {
        "et_dice_threshold": gain >= 0.50 if phase == "val" else gain > 0,
        "et_hd95_does_not_increase": overall["candidate"]["ET_hd95_mm"]["delta"] <= 0,
        **preserved,
        **{f"{flag}_does_not_increase": item["model"] <= item["baseline"]
           for flag, item in changes["candidate"].items()},
    }
    if phase == "val":
        checks["et_dice_higher_than_threshold_control"] = calibration["delta"] > 0
    return {
        "n_patients": len(rows), "n_positive": len(positive), "n_small": len(small), "n_negative": len(negative),
        "small_et_patients": [row["patient_id"] for row in small], "overall": overall, "subgroups": group_metrics,
        "candidate_vs_ordinary": {key: metric(rows, "candidate", key, "ordinary") for key in COLUMNS},
        "candidate_vs_calibrated_et_dice": calibration,
        "events": changes,
        "negative_fp_volume_mm3": {
            model: {"total": math.fsum(row[f"{model}_ET_false_positive_mm3"] for row in negative),
                    "by_case": {row["patient_id"]: row[f"{model}_ET_false_positive_mm3"] for row in negative}}
            for model in MODELS
        },
        "top_three": [{"patient_id": row["patient_id"],
                       "et_dice_gain_pp": 100 * (row["candidate_ET_dice"] - row["baseline_ET_dice"])}
                      for row in ranking[:3]],
        "after_excluding_top_three": {key: metric(ranking[3:], "candidate", key) for key in ("ET_dice", "ET_hd95_mm")},
        "gate": {"checks": checks, "passed": all(checks.values()),
                 "fusion_increment_supported": all(checks.values()) and calibration["delta"] > 0},
    }


def history_for_case(args, patient, reference, row, predictions, prior_scores):
    for name in NAMES:
        directory = getattr(args, f"{name}_report")
        path = directory / "predictions" / f"{patient}.nii.gz"
        saved = nib.load(str(path))
        check_geometry(saved, reference, path)
        row[f"{name}_historical_label_differences"] = int(np.count_nonzero(predictions[name] != labels(saved, path)))
        for key in COLUMNS:
            region, measurement = key.split("_", 1)
            row[f"{name}_historical_{key}_delta"] = row[f"{name}_{key}"] - prior_scores[name][patient][measurement][region]


def cached_reference(engine, manifest, patient, truth, metadata):
    path, ref, unit_sources = reference_from_manifest(engine.data_root, manifest["cases"][patient])
    if (tuple(metadata["shape_xyz"]) != ref.shape
            or metadata["spatial_unit"] != ref.header.get_xyzt_units()[0]
            or not np.allclose(metadata["affine"], ref.affine, rtol=0, atol=1e-4)
            or not np.allclose(metadata["spacing_xyz_mm"], spacing(ref), rtol=0, atol=1e-6)
            or not np.array_equal(truth, labels(ref, path))):
        raise ValueError(f"Cached truth or geometry mismatch: {path}")
    return path, ref, unit_sources


def get_frozen(args):
    if not args.confirm_test or args.frozen is None:
        raise ValueError("Internal test requires --confirm-test and a frozen configuration")
    frozen = json.loads(args.frozen.read_text(encoding="utf-8"))
    if (frozen["code"] != code_files() or frozen["threshold"] != fingerprint(args.threshold)
            or frozen["manifest"] != fingerprint(args.manifest) or frozen["rules"] != RULES
            or not is_current(frozen["validation"])):
        raise ValueError("Frozen inference, threshold, validation or study manifest changed")
    for parent in frozen["parents"].values():
        checkpoint = {key: parent["checkpoint"][key] for key in ("path", "sha256")}
        if not is_current(checkpoint) or not is_current(parent["run"]):
            raise ValueError("Frozen parent files changed")
    return frozen


def freeze(args):
    summary = json.loads(args.validation.read_text(encoding="utf-8"))
    if (summary["split"] != "val" or not summary["gate"]["passed"] or summary["n_patients"] != 55
            or summary["code"] != code_files() or summary["threshold"] != fingerprint(args.threshold)
            or summary["manifest"] != fingerprint(args.manifest) or summary["inference"] != RULES):
        raise ValueError("A complete passing validation under the current code and threshold is required")
    if args.frozen.exists():
        raise FileExistsError(args.frozen)
    write_json(args.frozen, {
        **provenance(), "validation": fingerprint(args.validation), "manifest": summary["manifest"],
        "threshold": summary["threshold"], "threshold_value": summary["threshold_value"],
        "rules": RULES, "candidate": "equal_weight_core_only", "parents": summary["parents"], "code": code_files(),
        "et_protection_events": EVENTS, "test_small_et_rule": TEST_SMALL_RULE,
        "test_hard_gate": "ET Dice strictly higher, ET HD95 non-increasing, WT and TC masks and metrics equal, "
                          "all three ET event counts non-increasing",
        "bootstrap": BOOTSTRAP, "test_cohort_history": "fixed internal test previously used in model comparisons",
    })
    print(f"Frozen configuration: {args.frozen}", flush=True)


def run(args, phase):
    frozen = get_frozen(args) if phase == "test" else None
    calibration = json.loads(args.threshold.read_text(encoding="utf-8"))
    if (calibration["split"] != "train" or calibration["n_patients"] != 259
            or calibration["manifest"] != fingerprint(args.manifest)):
        raise ValueError("Expected a frozen threshold from the full training split")
    threshold = calibration["selected"]
    if frozen is not None and threshold != frozen["threshold_value"]:
        raise ValueError("Frozen threshold value changed")
    attribution = json.loads(args.attribution.read_text(encoding="utf-8"))
    smoke = json.loads(args.smoke.read_text(encoding="utf-8"))
    if not attribution["passed"] or not smoke["wt_tc_identical"] or not smoke["nifti_roundtrip"]:
        raise ValueError("Attribution and real-case smoke gates must pass")
    manifest = load_manifest(args.manifest)
    patients = manifest["splits"][phase]
    if len(patients) != 55 or len(set(patients)) != 55:
        raise ValueError(f"Expected 55 unique {phase} patients")
    groups = read_groups(args.groups, patients) if phase == "val" else None
    reports, prior_scores = historical_reports(args, manifest)
    started = time.perf_counter()
    rows, files, diagnostics = [], {}, {}
    output = args.output_dir or OUTPUT / ("validation" if phase == "val" else "test")
    with ExitStack() as stack:
        engine = Inference(args, NAMES, stack, manifest, reports)
        if calibration["parent"] != engine.parents["baseline"] or smoke["parents"] != engine.parents:
            raise ValueError("Parents differ from the threshold or smoke run")
        if frozen is not None and frozen["parents"] != engine.parents:
            raise ValueError("Parents differ from the frozen internal-test config")
        output.mkdir(parents=True, exist_ok=False)
        if phase == "val":
            (output / "core_margins").mkdir()
        for index, patient in enumerate(patients, 1):
            image, truth, metadata = engine.read(manifest, patient, allow_prepare=phase == "test")
            path, ref, unit_sources = cached_reference(engine, manifest, patient, truth, metadata)
            if index == 1:
                for name in NAMES:
                    engine.run(name, image)
            a, original, cost_a = engine.run("baseline", image)
            b, p42, cost_b = engine.run("p42", image)
            start = time.perf_counter()
            core = core_mask(original)
            m0, mp = core_margin(a, core), core_margin(b, core)
            predictions = {
                "baseline": original, "p42": p42, "calibrated": relabel(original, core, m0, threshold),
                "ordinary": argmax_xyz((a + b) * 0.5),
                "candidate": relabel(original, core, (m0 + mp) * 0.5, 0.0),
            }
            fusion_seconds = time.perf_counter() - start
            del a, b
            assert_preserved(original, predictions["calibrated"])
            assert_preserved(original, predictions["candidate"])
            spacing_mm = spacing(ref)
            true_count = int(np.count_nonzero(truth == 4))
            if groups is not None and true_count != int(groups[patient]["gt_et_voxels"]):
                raise ValueError(f"Fixed ET group has different GT volume: {patient}")
            row = {
                "patient_id": patient, "ET_target_voxels": true_count,
                "ET_target_mm3": true_count * float(np.prod(spacing_mm)),
                "et_group": groups[patient]["et_group"] if groups else ("large" if true_count else "absent"),
                "wt_tc_masks_identical": True, "fusion_seconds": fusion_seconds,
                **{f"{name}_inference_{key}": value for name, cost in (("baseline", cost_a), ("p42", cost_b))
                   for key, value in cost.items()},
            }
            files[patient] = {"truth": fingerprint(path)}
            if unit_sources:
                files[patient]["truth_unit_recovered_from_registered_mri"] = unit_sources
            for name, prediction in predictions.items():
                row.update({f"{name}_{key}": value for key, value in score(prediction, truth, spacing_mm).items()})
                destination = output / name / "predictions" / f"{patient}.nii.gz"
                save_prediction(prediction, metadata, destination)
                files[patient][name] = fingerprint(destination)
            if phase == "val":
                history_for_case(args, patient, ref, row, predictions, prior_scores)
                diagnostics[patient] = diagnostic(m0, mp, original[core], truth[core] == 4, calibration["scale"])
                margins = output / "core_margins" / f"{patient}.npz"
                np.savez_compressed(margins, m0=m0, mp=mp)
                files[patient]["core_margins"] = fingerprint(margins)
            rows.append(row)
            print(f"{phase} {index}/55 | {patient} | {cost_a['seconds'] + cost_b['seconds']:.3f}s dual inference",
                  flush=True)
    if phase == "test":
        for row in sorted((row for row in rows if row["ET_target_voxels"] > 0),
                          key=lambda row: (row["ET_target_mm3"], row["patient_id"]))[:25]:
            row["et_group"] = "small"
    table, artifacts = output / "per_patient.csv", output / "patient_artifacts.json"
    write_csv(table, rows)
    write_json(artifacts, files)
    extra = {}
    if phase == "val":
        diagnosis = output / "per_patient_flips.csv"
        write_csv(diagnosis, [{"patient_id": patient, **stats} for patient, stats in diagnostics.items()])
        extra = {"groups": fingerprint(args.groups), "flip_diagnostics": fingerprint(diagnosis),
                 "historical_replay": {
                     name: {"patients_with_label_differences": sum(row[f"{name}_historical_label_differences"] > 0 for row in rows),
                            "label_differences": sum(row[f"{name}_historical_label_differences"] for row in rows),
                            "max_abs_score_diff": {key: max(abs(row[f"{name}_historical_{key}_delta"]) for row in rows)
                                                   for key in COLUMNS}}
                     for name in NAMES
                 }}
    summary = summarize(rows, phase)
    write_json(output / "summary.json", {
        **engine.environment, **summary, **extra,
        "split": phase, "manifest": fingerprint(args.manifest), "parents": engine.parents,
        "threshold": fingerprint(args.threshold), "threshold_value": threshold, "code": code_files(),
        "attribution": fingerprint(args.attribution), "smoke": fingerprint(args.smoke),
        "frozen": fingerprint(args.frozen) if frozen else None,
        "outputs": {"table": fingerprint(table), "patient_artifacts": fingerprint(artifacts)},
        "protocol": PROTOCOL, "bootstrap": BOOTSTRAP,
        "timing": {
            "scope": "warm in-memory inference with both models resident, excludes NIfTI I/O and scoring",
            "mean_baseline_seconds": mean([row["baseline_inference_seconds"] for row in rows]),
            "mean_p42_seconds": mean([row["p42_inference_seconds"] for row in rows]),
            "mean_dual_inference_seconds": mean([row["baseline_inference_seconds"] + row["p42_inference_seconds"] for row in rows]),
            "mean_all_fusion_rules_seconds": mean([row["fusion_seconds"] for row in rows]),
            "peak_allocated_gib": max(row[f"{name}_inference_peak_allocated_gib"] for row in rows for name in NAMES),
            "peak_reserved_gib": max(row[f"{name}_inference_peak_reserved_gib"] for row in rows for name in NAMES),
            "wall_seconds": time.perf_counter() - started,
        },
    })
    print(f"{phase}: {summary['gate']} | {output / 'summary.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("self-check", "validate", "freeze", "test"))
    add_input_arguments(parser)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--groups", type=Path, default=GROUPS)
    parser.add_argument("--threshold", type=Path, default=OUTPUT / "calibration/threshold.json")
    parser.add_argument("--attribution", type=Path, default=OUTPUT / "attribution/summary.json")
    parser.add_argument("--smoke", type=Path, default=OUTPUT / "smoke/summary.json")
    parser.add_argument("--validation", type=Path, default=OUTPUT / "validation/summary.json")
    parser.add_argument("--frozen", type=Path, default=OUTPUT / "frozen.json")
    parser.add_argument("--confirm-test", action="store_true")
    args = parser.parse_args()
    if args.phase == "self-check":
        synthetic_checks()
    elif args.phase == "freeze":
        freeze(args)
    else:
        run(args, "val" if args.phase == "validate" else "test")


if __name__ == "__main__":
    main()
