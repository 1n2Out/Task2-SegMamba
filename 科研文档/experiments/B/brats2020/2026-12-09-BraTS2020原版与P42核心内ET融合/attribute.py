"""Attribute original/P42 ET disagreements on the fixed BraTS2020 validation set."""

import argparse
import csv
import json
import platform
import shlex
import socket
import subprocess
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import scipy

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))

from evaluate_brats2020 import sha256
from brats2020.compare import read_report
from brats2020.data import RAW_LABELS, UNIT_SCALE_MM, load_manifest, write_json

P42_SHA256 = "e6727b94b6c5950cf31c7a9c9abc8a4b05cef382b9fa2ccb4f23d9829ea322de"
GROUPS = REPO / "科研文档/experiments/brats2020/2026-12-02-BraTS2020小增强区漏检诊断/patients.csv"
RESULTS = REPO / "results/brats2020"
BASELINE_RUN = RESULTS / "segmamba-baseline"
P42_RUN = RESULTS / "segmamba-confusion-pair-seed42"
BASELINE_REPORT = RESULTS / "analysis/2026-12-02-small-et-val/baseline"
P42_REPORT = P42_RUN / "evaluation/val"
OUTPUT = RESULTS / "analysis/2026-12-09-core-et-p42-fusion"


def exact_ids(ids, expected, source):
    if len(ids) != len(expected) or set(ids) != set(expected):
        raise ValueError(f"{source}: missing {sorted(set(expected) - set(ids))}, "
                         f"extra {sorted(set(ids) - set(expected))}, got {len(ids)} rows")


def spacing(image):
    units = image.header.get_xyzt_units()[0]
    if units not in UNIT_SCALE_MM:
        raise ValueError(f"Unknown spatial unit: {units!r}")
    values = np.asarray(image.header.get_zooms()[:3]) * UNIT_SCALE_MM[units]
    if (len(image.shape) != 3 or not np.isfinite(image.affine).all()
            or not np.isfinite(values).all() or (values <= 0).any()
            or not np.allclose(np.linalg.norm(image.affine[:3, :3], axis=0) * UNIT_SCALE_MM[units],
                               values, rtol=0, atol=1e-4)):
        raise ValueError("Invalid NIfTI shape, affine or spacing")
    return values


def check_geometry(image, reference, source):
    if (image.shape != reference.shape
            or image.header.get_xyzt_units()[0] != reference.header.get_xyzt_units()[0]
            or not np.allclose(image.affine, reference.affine, rtol=0, atol=1e-4)
            or not np.allclose(spacing(image), spacing(reference), rtol=0, atol=1e-6)):
        raise ValueError(f"Geometry mismatch: {source}")


def labels(image, source):
    values = np.asanyarray(image.dataobj)
    if not np.isin(values, RAW_LABELS).all():
        raise ValueError(f"Expected raw labels 0,1,2,4: {source}")
    return values.astype(np.uint8, copy=False)


def read_groups(path, patients):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    exact_ids([row["patient_id"] for row in rows], patients, path)
    groups = {row["patient_id"]: row for row in rows}
    if sum(row["et_group"] == "small" for row in rows) != 25:
        raise ValueError("Fixed small-ET group must contain 25 patients")
    return groups


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fingerprint(path):
    return {"path": str(path.resolve()), "sha256": sha256(path)}


def provenance():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=REPO, text=True).strip()

    return {
        "command": shlex.join([sys.executable, *sys.argv]), "cwd": str(Path.cwd()),
        "git_head": git("rev-parse", "HEAD"), "git_status": git("status", "--porcelain", "-uall"),
        "host": socket.gethostname(), "python": platform.python_version(),
        "numpy": np.__version__, "nibabel": nib.__version__, "scipy": scipy.__version__,
    }


def attribute(original, p42, true_et):
    original_et = original == 4
    p42_et = p42 == 4
    changed = original_et ^ p42_et
    added = p42_et[changed]
    target = true_et[changed]
    in_core = (original[changed] == 1) | (original[changed] == 4)
    kinds = {
        "recovered_false_negative": added & target,
        "removed_false_positive": ~added & ~target,
        "introduced_false_positive": added & ~target,
        "introduced_false_negative": ~added & target,
    }
    counts = {}
    for location, subset in (("inside_tc", in_core), ("outside_tc", ~in_core)):
        for kind, mask in kinds.items():
            counts[f"{location}_{kind}"] = int(np.count_nonzero(mask & subset))
    n_changed = int(np.count_nonzero(changed))
    if (sum(counts.values()) != n_changed
            or sum(counts[f"{location}_{kind}"] for location in ("inside_tc", "outside_tc")
                   for kind in ("recovered_false_negative", "introduced_false_positive")) != int(added.sum())):
        raise RuntimeError("Disagreement counts do not reconcile")

    recover = counts["inside_tc_recovered_false_negative"]
    remove = counts["inside_tc_removed_false_positive"]
    true_count = int(true_et.sum())
    base_count, p42_count = int(original_et.sum()), int(p42_et.sum())
    base_tp = int(np.count_nonzero(original_et & true_et))
    p42_tp = int(np.count_nonzero(p42_et & true_et))

    def dice(pred_count, tp):
        return 2 * tp / (pred_count + true_count) if pred_count + true_count else 1.0

    base_dice = dice(base_count, base_tp)
    ideal_dice = dice(base_count + recover - remove, base_tp + recover)
    return {
        "target_et_voxels": true_count, "baseline_et_voxels": base_count, "p42_et_voxels": p42_count,
        "baseline_et_tp_voxels": base_tp, "p42_et_tp_voxels": p42_tp,
        "et_disagreement_voxels": n_changed, **counts,
        "ideal_flips_voxels": recover + remove,
        "baseline_et_dice": base_dice, "p42_et_dice": dice(p42_count, p42_tp),
        "ideal_et_dice": ideal_dice, "ideal_et_dice_gain_pp": 100 * (ideal_dice - base_dice),
    }


def summarize(rows):
    return {
        "n_patients": len(rows),
        "disagreement_patients": sum(row["et_disagreement_voxels"] > 0 for row in rows),
        "ideal_flip_patients": sum(row["ideal_flips_voxels"] > 0 for row in rows),
        "improved_dice_patients": sum(row["ideal_et_dice_gain_pp"] > 0 for row in rows),
        **{key: sum(row[key] for row in rows) for key in rows[0]
           if key.startswith(("inside_tc_", "outside_tc_")) or key in ("et_disagreement_voxels", "ideal_flips_voxels")},
        **{key: float(np.mean([row[key] for row in rows])) for key in (
            "baseline_et_dice", "p42_et_dice", "ideal_et_dice", "ideal_et_dice_gain_pp")},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "data-root", "baseline-masks", "p42-masks"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--baseline-report", type=Path, default=BASELINE_REPORT)
    parser.add_argument("--p42-report", type=Path, default=P42_REPORT)
    parser.add_argument("--baseline-run", type=Path, default=BASELINE_RUN)
    parser.add_argument("--p42-run", type=Path, default=P42_RUN)
    parser.add_argument("--groups", type=Path, default=GROUPS)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT / "attribution")
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    started = time.perf_counter()
    manifest = load_manifest(args.manifest)
    patients = manifest["splits"]["val"]
    if len(patients) != 55 or len(set(patients)) != 55:
        raise ValueError("Expected 55 unique validation patients")
    groups = read_groups(args.groups, patients)
    scoring, paths, sources = {}, {}, {}
    for name in ("baseline", "p42"):
        report_path = getattr(args, f"{name}_report")
        run = getattr(args, f"{name}_run")
        mask_dir = getattr(args, f"{name}_masks")
        report, scoring[name] = read_report(report_path)
        exact_ids(list(scoring[name]), patients, report_path)
        paths[name] = {file.name[:-7]: file for file in mask_dir.glob("*.nii.gz")}
        exact_ids(list(paths[name]), patients, mask_dir)
        checkpoint = fingerprint(run / "best.pth")
        if (report["split"] != "val" or report["partial_evaluation"] or report["smoke_checkpoint"]
                or report["manifest_sha256"] != manifest["sha256"]
                or report["checkpoint"]["sha256"] != checkpoint["sha256"]
                or (name == "p42" and checkpoint["sha256"] != P42_SHA256)):
            raise ValueError(f"Historical report, checkpoint and fixed split disagree: {report_path}")
        sources[name] = {
            "checkpoint": checkpoint, "run": fingerprint(run / "run.json"),
            "report": fingerprint(report_path / "summary.json"),
            "patient_scores": fingerprint(report_path / "per_patient.csv"),
            "predictions": str(mask_dir.resolve()),
        }

    rows, patient_inputs = [], {}
    for index, patient in enumerate(patients, 1):
        truth_path = args.data_root / manifest["cases"][patient]["label"]
        ref = nib.load(str(truth_path))
        voxel_mm3 = float(np.prod(spacing(ref)))
        truth = labels(ref, truth_path)
        arrays = {}
        for name in paths:
            path = paths[name][patient]
            image = nib.load(str(path))
            check_geometry(image, ref, path)
            arrays[name] = labels(image, path)
        result = attribute(arrays["baseline"], arrays["p42"], truth == 4)
        group = groups[patient]
        if (result["target_et_voxels"] != int(group["gt_et_voxels"])
                or (group["et_group"] == "absent") != (result["target_et_voxels"] == 0)):
            raise ValueError(f"Fixed group disagrees with ET truth: {patient}")
        for name in paths:
            expected = scoring[name][patient]["et"]
            if (result["target_et_voxels"] != expected["target_voxels"]
                    or result[f"{name}_et_voxels"] != expected["prediction_voxels"]
                    or result[f"{name}_et_dice"] != expected["dice"]):
                raise ValueError(f"{name} mask differs from historical ET score: {patient}")
        rows.append({"patient_id": patient, "et_group": group["et_group"], "voxel_volume_mm3": voxel_mm3, **result})
        patient_inputs[patient] = {"truth": fingerprint(truth_path),
                                   **{name: fingerprint(paths[name][patient]) for name in paths}}
        print(f"{index}/55 | {patient}", flush=True)

    positive = [row for row in rows if row["target_et_voxels"]]
    small = [row for row in positive if row["et_group"] == "small"]
    negative = [row for row in rows if not row["target_et_voxels"]]
    if (len(positive), len(small), len(negative)) != (50, 25, 5):
        raise ValueError("Unexpected validation group denominators")
    ranked = sorted(rows, key=lambda row: (-row["ideal_et_dice_gain_pp"], row["patient_id"]))
    all_patients = summarize(rows)
    excluded = summarize(ranked[3:])
    checks = {
        "ideal_gain_at_least_0_50_pp": all_patients["ideal_et_dice_gain_pp"] >= 0.50,
        "positive_after_excluding_top_three": excluded["ideal_et_dice_gain_pp"] > 0,
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    table = args.output_dir / "per_patient.csv"
    inputs = args.output_dir / "patient_inputs.json"
    write_csv(table, rows)
    write_json(inputs, patient_inputs)
    summary = {
        **provenance(), "device": "CPU", "wall_seconds": time.perf_counter() - started,
        "split": "val", "manifest": {**fingerprint(args.manifest), "split_sha256": manifest["sha256"]},
        "data_root": str(args.data_root.resolve()), "inputs": sources, "groups": fingerprint(args.groups),
        "source_code": fingerprint(Path(__file__)),
        "outputs": {"per_patient": fingerprint(table), "patient_inputs": fingerprint(inputs)},
        "all": all_patients, "positive": summarize(positive), "small": summarize(small), "negative": summarize(negative),
        "top_three": [{key: row[key] for key in ("patient_id", "ideal_et_dice_gain_pp", "ideal_flips_voxels")}
                      for row in ranked[:3]],
        "excluding_top_three": excluded, "checks": checks, "passed": all(checks.values()),
    }
    write_json(args.output_dir / "summary.json", summary)
    print(json.dumps({"ideal_gain_pp": all_patients["ideal_et_dice_gain_pp"],
                      "excluding_top_three_pp": excluded["ideal_et_dice_gain_pp"],
                      "passed": summary["passed"], "output": str(args.output_dir)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
