"""Audit TC false negatives from frozen BraTS validation masks on CPU."""

import argparse
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage


PROJECT = Path(__file__).resolve().parents[4]
DATASETS = {
    "brats2020": ("BraTS2020", 55, "947f8678605903ce2abf686cf93eddfb4a4357d9c6539ddd67f983fddd5d8ca7"),
    "brats2021": ("BraTS2021", 187, "a27e07f4fb5a1290ee0c4542c21993249afc73d399cb43d67e83fdb648ac1def"),
}
CONNECTIVITY = ndimage.generate_binary_structure(3, 1)
NEAR_INTERFACE_MM = 2.0
SOURCES = ("all", "inside_wt", "outside_wt")
COMPONENT_COLUMNS = (
    "patient_id", "source", "component_id", "voxels", "volume_mm3", "inside_wt_voxels",
    "outside_wt_voxels", "nonenhancing_voxels", "et_voxels", "within_2mm_voxels",
    "mean_interface_mm", "max_interface_mm", "bbox_xyz",
)


def dice(tp, pred_size, true_size):
    return 2 * tp / (pred_size + true_size) if pred_size + true_size else 1.0


def overlap(truth, prediction):
    return tuple(np.count_nonzero(mask) for mask in (truth & prediction, prediction, truth))


def component_rows(patient, source, mask, inside, outside, truth, spacing, distances):
    rows = []
    voxel_volume = float(np.prod(spacing))
    components, _ = ndimage.label(mask, structure=CONNECTIVITY)
    for index, bounds in enumerate(ndimage.find_objects(components), 1):
        region = components[bounds] == index
        voxels = np.count_nonzero(region)
        values = distances[bounds][region] if distances is not None else None
        rows.append({
            "patient_id": patient, "source": source, "component_id": index,
            "voxels": voxels, "volume_mm3": voxels * voxel_volume,
            "inside_wt_voxels": np.count_nonzero(inside[bounds] & region),
            "outside_wt_voxels": np.count_nonzero(outside[bounds] & region),
            "nonenhancing_voxels": np.count_nonzero((truth[bounds] == 1) & region),
            "et_voxels": np.count_nonzero((truth[bounds] == 4) & region),
            "within_2mm_voxels": None if values is None else np.count_nonzero(values <= NEAR_INTERFACE_MM),
            "mean_interface_mm": None if values is None else float(values.mean()),
            "max_interface_mm": None if values is None else float(values.max()),
            "bbox_xyz": ";".join(f"{axis.start}:{axis.stop}" for axis in bounds),
        })
    return rows


def audit_case(patient, truth, prediction, spacing):
    true_et, pred_et = truth == 4, prediction == 4
    true_tc, pred_tc = (truth == 1) | true_et, (prediction == 1) | pred_et
    true_wt, pred_wt = truth != 0, prediction != 0
    missed = true_tc & ~pred_tc
    inside, outside = missed & pred_wt, missed & ~pred_wt
    # Place the interface on both sides of face-adjacent core / edema pairs.
    edema = truth == 2
    interface = ((ndimage.binary_dilation(true_tc, structure=CONNECTIVITY) & edema)
                 | (ndimage.binary_dilation(edema, structure=CONNECTIVITY) & true_tc))
    distances = None
    if missed.any() and interface.any():
        distances = ndimage.distance_transform_edt(~interface, sampling=spacing)

    tc, wt, et = overlap(true_tc, pred_tc), overlap(true_wt, pred_wt), overlap(true_et, pred_et)
    row = {"patient_id": patient, "tc_fp_voxels": tc[1] - tc[0], "tc_fn_voxels": tc[2] - tc[0],
           "tc_error_voxels": tc[1] + tc[2] - 2 * tc[0], "true_inner_interface": bool(interface.any()),
           "wt_dice": dice(*wt), "tc_dice": dice(*tc), "et_dice": dice(*et)}
    row["macro_dice"] = (row["wt_dice"] + row["tc_dice"] + row["et_dice"]) / 3
    all_components = []
    for source, mask in zip(SOURCES, (missed, inside, outside)):
        components = component_rows(patient, source, mask, inside, outside, truth, spacing, distances)
        all_components.extend(components)
        n = np.count_nonzero(mask)
        wt_added = np.count_nonzero(mask & outside)
        # Assign repaired voxels to label 1, preserving the existing ET prediction.
        tc_delta = dice(tc[0] + n, tc[1] + n, tc[2]) - row["tc_dice"]
        wt_delta = dice(wt[0] + wt_added, wt[1] + wt_added, wt[2]) - row["wt_dice"]
        row.update({
            f"{source}_fn_voxels": n,
            f"{source}_nonenhancing_fn_voxels": np.count_nonzero(mask & (truth == 1)),
            f"{source}_et_fn_voxels": np.count_nonzero(mask & true_et),
            f"{source}_components": len(components),
            f"{source}_largest_component_mm3": max((part["volume_mm3"] for part in components), default=0.0),
            f"{source}_near_interface_voxels": (sum(part["within_2mm_voxels"] for part in components)
                                               if distances is not None else None),
            f"{source}_oracle_tc_dice_delta": tc_delta,
            f"{source}_oracle_wt_dice_delta": wt_delta,
            f"{source}_oracle_macro_dice_delta": (tc_delta + wt_delta) / 3,
        })
    return row, all_components


def summarize(rows, *, partial):
    by_error = sorted(rows, key=lambda r: (-r["tc_error_voxels"], r["patient_id"]))
    groups = {"all": rows}
    if not partial:
        ranked = sorted(rows, key=lambda r: (r["tc_dice"], r["patient_id"]))
        cut = len(rows) // 5
        groups.update(low_tc=ranked[:cut], remaining=ranked[cut:], excluding_top3_error=by_error[3:])
    summary = {}
    all_errors = sum(row["tc_error_voxels"] for row in rows)
    for name, group in groups.items():
        errors = sum(row["tc_error_voxels"] for row in group)
        record = {"patients": len(group), "tc_fp_voxels": sum(row["tc_fp_voxels"] for row in group),
                  "tc_fn_voxels": sum(row["tc_fn_voxels"] for row in group),
                  "share_of_cohort_tc_errors": errors / all_errors if all_errors else None,
                  "macro_dice_percent": 100 * float(np.mean([row["macro_dice"] for row in group])),
                  "tc_dice_percent": 100 * float(np.mean([row["tc_dice"] for row in group]))}
        for source in SOURCES:
            source_voxels = sum(row[f"{source}_fn_voxels"] for row in group)
            ranked_source = sorted((row[f"{source}_fn_voxels"] for row in group), reverse=True)
            with_distances = [row for row in group if row[f"{source}_near_interface_voxels"] is not None]
            known_voxels = sum(row[f"{source}_fn_voxels"] for row in with_distances)
            record[source] = {
                "fn_voxels": source_voxels,
                "patient_mean_share_of_tc_fn": (
                    float(np.mean([row[f"{source}_fn_voxels"] / row["tc_fn_voxels"]
                                   for row in group if row["tc_fn_voxels"]])) if record["tc_fn_voxels"] else None),
                "patients_with_fn": sum(value > 0 for value in ranked_source),
                "components": sum(row[f"{source}_components"] for row in group),
                "et_fn_voxels": sum(row[f"{source}_et_fn_voxels"] for row in group),
                "median_largest_component_mm3_in_affected_patients": (
                    float(np.median([row[f"{source}_largest_component_mm3"] for row in group
                                     if row[f"{source}_fn_voxels"]])) if source_voxels else None),
                "fn_voxels_with_interface_distance": known_voxels,
                "within_2mm_share": (sum(row[f"{source}_near_interface_voxels"] for row in with_distances)
                                     / known_voxels if known_voxels else None),
                "top3_patient_share": sum(ranked_source[:3]) / source_voxels if source_voxels else None,
                **{f"oracle_{region}_dice_delta_pp":
                   100 * float(np.mean([row[f"{source}_oracle_{region}_dice_delta"] for row in group]))
                   for region in ("tc", "wt", "macro")},
            }
        summary[name] = record
    return summary, [row["patient_id"] for row in by_error[:3]]


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path.resolve()), "sha256": digest.hexdigest()}


def load_masks(truth_path, prediction_path, unit_scale):
    import nibabel as nib

    truth, prediction = [nib.load(path) for path in (truth_path, prediction_path)]
    unit = truth.header.get_xyzt_units()[0]
    basis = truth.affine[:3, :3]
    if (len(truth.shape) != 3 or truth.shape != prediction.shape or unit not in unit_scale
            or prediction.header.get_xyzt_units()[0] != unit or not np.isfinite(truth.affine).all()
            or not np.allclose(truth.affine, prediction.affine, rtol=0, atol=1e-4)):
        raise ValueError(f"Incompatible NIfTI masks: {truth_path}, {prediction_path}")
    spacing = np.linalg.norm(basis, axis=0) * unit_scale[unit]
    if ((spacing <= 0).any() or not np.allclose(basis.T @ basis, np.diag(np.sum(basis**2, axis=0)),
                                             atol=1e-5, rtol=0)):
        raise ValueError(f"Distances require an orthogonal NIfTI grid: {truth_path}")
    labels = [np.asanyarray(image.dataobj) for image in (truth, prediction)]
    if any(not np.isin(array, (0, 1, 2, 4)).all() for array in labels):
        raise ValueError(f"Expected labels 0/1/2/4: {truth_path}, {prediction_path}")
    return (*labels, spacing)


def read_baseline(report_dir, patients, manifest_sha):
    report = json.loads((report_dir / "summary.json").read_text(encoding="utf-8"))
    config = report.get("effective_config", {})
    if (report["split"] != "val" or report["manifest_sha256"] != manifest_sha
            or report["n_patients"] != len(patients) or report["partial_evaluation"]
            or report["smoke_checkpoint"] or report["checkpoint"]["epoch"] != 100
            or report.get("surgery") or any(report.get("effective_modules", {}).values())
            or config.get("loss") or config.get("model_name")):
        raise ValueError("Expected a full frozen original SegMamba validation report at epoch 100")
    with (report_dir / "per_patient.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    scores = {row["patient_id"]: row for row in rows}
    if len(rows) != len(patients) or set(scores) != set(patients):
        raise ValueError("Validation scoring IDs differ from the manifest")
    return report, scores


def write_csv(path, columns, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default="brats2021")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--baseline-report", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--limit", type=int, help="Smoke audit of the first N validation IDs")
    args = parser.parse_args(argv)
    if args.output_dir.exists():
        parser.error(f"Output already exists: {args.output_dir}")

    sys.path.insert(0, str(PROJECT.parent / "common"))
    from brats2020.data import UNIT_SCALE_MM
    if args.dataset == "brats2021":
        from brats2021.data import load_manifest
    else:
        from brats2020.data import load_manifest

    directory, expected_count, expected_sha = DATASETS[args.dataset]
    data_root = args.data_root or PROJECT.parent / "datasets" / directory
    manifest_path = args.manifest or data_root / "split_seed42.json"
    manifest = load_manifest(manifest_path)
    patients = manifest["splits"]["val"]
    if manifest["sha256"] != expected_sha or len(patients) != expected_count or len(set(patients)) != expected_count:
        raise ValueError(f"Expected the historical fixed validation split for {directory}")
    if args.limit is not None and not 1 <= args.limit < expected_count:
        parser.error(f"--limit must be between 1 and {expected_count - 1}")
    report, scores = read_baseline(args.baseline_report, patients, expected_sha)

    patient_rows, components, inputs = [], [], []
    selected = patients[:args.limit]
    for index, patient in enumerate(selected, 1):
        truth_path = data_root / manifest["cases"][patient]["label"]
        pred_path = args.baseline_report / "predictions" / f"{patient}.nii.gz"
        row, regions = audit_case(patient, *load_masks(truth_path, pred_path, UNIT_SCALE_MM))
        for region in ("WT", "TC", "ET"):
            if not np.isclose(row[f"{region.lower()}_dice"], float(scores[patient][f"{region}_dice"]),
                              rtol=0, atol=1e-7):
                raise ValueError(f"{patient}: recomputed {region} Dice differs from the historical score")
        patient_rows.append(row)
        components.extend(regions)
        inputs.append({"patient_id": patient, "truth": fingerprint(truth_path), "prediction": fingerprint(pred_path)})
        print(f"{index}/{len(selected)} {patient}", flush=True)

    groups, top3 = summarize(patient_rows, partial=args.limit is not None)
    summary = {"dataset": args.dataset, "split": "val", "partial": args.limit is not None,
               "manifest_split_sha256": expected_sha, "manifest": fingerprint(manifest_path),
               "baseline_checkpoint": report["checkpoint"], "baseline_report": {
                   key: fingerprint(args.baseline_report / key) for key in ("summary.json", "per_patient.csv")},
               "audit_code": fingerprint(Path(__file__)), "python": sys.version, "host": platform.node(),
               "connectivity": 6, "near_interface_mm": NEAR_INTERFACE_MM, "oracle_label": 1,
               "top3_error_patient_ids": top3, "groups": groups}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_csv(args.output_dir / "per_patient.csv", list(patient_rows[0]), patient_rows)
    write_csv(args.output_dir / "components.csv", COMPONENT_COLUMNS, components)
    (args.output_dir / "inputs.json").write_text(json.dumps(inputs, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
