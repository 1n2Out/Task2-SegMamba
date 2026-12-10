"""Freeze a training-only threshold on the original BraTS2020 ET margin."""

import argparse
import csv
import json
import math
import time
from pathlib import Path

import nibabel as nib
import numpy as np

from attribute import OUTPUT, check_geometry, exact_ids, fingerprint, labels, provenance, spacing, write_csv
from brats2020.data import load_manifest, write_json
from brats2020.metrics import binary_metrics

GRID_FACTORS = (-2.0, -1.0, -0.5, -0.25, -0.125, 0.0, 0.125, 0.25, 0.5, 1.0, 2.0)
PILOT_COUNT = 8
EVENTS = ("positive_empty_prediction", "positive_zero_overlap", "negative_false_positive")


def event_flags(n_true, n_pred, overlap):
    return (n_true > 0 and n_pred == 0, n_true > 0 and overlap == 0, n_true == 0 and n_pred > 0)


def counts_dice(n_true, n_pred, overlap):
    return 2 * overlap / (n_true + n_pred) if n_true + n_pred else 1.0


def decision(original_et, margin, threshold):
    return (margin > threshold) | ((margin == threshold) & original_et)


def read_inputs(root, manifest, manifest_path):
    patients = manifest["splits"]["train"]
    if len(patients) != 259 or len(set(patients)) != 259:
        raise ValueError("Expected the full fixed 259-patient training split")
    shards = sorted(root.glob("shard-*/summary.json"))
    if not shards:
        raise FileNotFoundError(f"No complete shards under {root}")
    shard_inputs, inputs, parent = [], {}, None
    for path in shards:
        summary = json.loads(path.read_text(encoding="utf-8"))
        source = summary["parents"]["baseline"]
        if (summary["manifest"]["sha256"] != fingerprint(manifest_path)["sha256"]
                or summary["shards"] != len(shards) or (parent is not None and source != parent)):
            raise ValueError(f"Incompatible training margin shard: {path}")
        parent = source
        table = path.with_name("per_patient.csv")
        if fingerprint(table) != summary["patient_table"]:
            raise ValueError(f"Margin shard table changed: {path}")
        with table.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        exact_ids([row["patient_id"] for row in rows], summary["patients"], table)
        for row in rows:
            patient = row["patient_id"]
            if patient in inputs:
                raise ValueError(f"Duplicated training export: {patient}")
            margin = path.parent / f"{patient}.npz"
            if fingerprint(margin)["sha256"] != row["margin_sha256"]:
                raise ValueError(f"Changed training margin file: {margin}")
            inputs[patient] = margin
        shard_inputs.append(fingerprint(path))
    exact_ids(list(inputs), patients, root)
    return patients, inputs, shard_inputs, parent


def read_margin(path, reference=None):
    with np.load(path, allow_pickle=False) as data:
        values = {key: data[key] for key in ("indices", "et", "margin", "shape", "spacing_mm")}
    margin, et, indices = (values[key] for key in ("margin", "et", "indices"))
    if (margin.dtype != np.float32 or not np.isfinite(margin).all() or et.dtype != bool
            or margin.shape != et.shape or margin.shape != indices.shape
            or indices.ndim != 1 or indices.dtype != np.uint32
            or (indices.size and (indices[-1] >= np.prod(values["shape"]) or np.any(indices[1:] <= indices[:-1])))
            or not np.array_equal(et, decision(et, margin, 0.0))):
        raise ValueError(f"Invalid threshold-zero replay or margin export: {path}")
    if reference is not None and (tuple(values["shape"]) != reference.shape
                                  or not np.array_equal(values["spacing_mm"], spacing(reference))):
        raise ValueError(f"Training margin geometry differs from NIfTI: {path}")
    return values



def reference_from_manifest(data_root, case):
    truth_path = data_root / case["label"]
    reference = nib.load(str(truth_path))
    unit_sources = {}
    if reference.header.get_xyzt_units()[0] == "unknown":
        # Match the original cache convention using the co-registered MRI headers.
        image_paths = {key: data_root / value for key, value in case["images"].items()}
        t1 = nib.load(str(image_paths["t1"]))
        spacing(t1)
        reference.header.set_xyzt_units(t1.header.get_xyzt_units()[0])
        for key, path in image_paths.items():
            check_geometry(nib.load(str(path)), reference, path)
            unit_sources[key] = fingerprint(path)
    return truth_path, reference, unit_sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, default=OUTPUT / "calibration")
    args = parser.parse_args()
    started = time.perf_counter()
    out = args.input_dir / "threshold.json"
    if out.exists():
        raise FileExistsError(out)
    manifest = load_manifest(args.manifest)
    patients, inputs, shards, parent = read_inputs(args.input_dir, manifest, args.manifest)
    pilot = patients[:PILOT_COUNT]
    absolute = np.concatenate([np.abs(read_margin(inputs[patient])["margin"]) for patient in pilot])
    scale = float(np.quantile(absolute[absolute > 0], 0.10))
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Expected a finite positive training margin scale")
    # Freeze the actual FP32 comparisons, including both endpoints and exactly zero.
    grid = [float(np.float32(scale * factor)) for factor in GRID_FACTORS]
    data_root = Path(parent["effective_config"]["data_root"])
    scores = {t: [] for t in grid}
    processed = []
    for index, patient in enumerate(patients, 1):
        truth_path, reference, unit_sources = reference_from_manifest(data_root, manifest["cases"][patient])
        truth = labels(reference, truth_path) == 4
        n_true = int(truth.sum())
        values = read_margin(inputs[patient], reference)
        et, margin, indices = (values[key] for key in ("et", "margin", "indices"))
        target_inside = truth.ravel()[indices]
        for threshold in grid:
            pred = decision(et, margin, threshold)
            n_pred = int(pred.sum())
            overlap = int(np.count_nonzero(pred & target_inside))
            scores[threshold].append((counts_dice(n_true, n_pred, overlap), *event_flags(n_true, n_pred, overlap)))
        processed.append({"patient_id": patient, "truth": fingerprint(truth_path), "unit_sources": unit_sources})
        print(f"train grid {index}/{len(patients)} | {patient}", flush=True)

    def hd95s(threshold):
        result = []
        for record in processed:
            patient = record["patient_id"]
            path = Path(record["truth"]["path"])
            if fingerprint(path) != record["truth"]:
                raise RuntimeError(f"Truth changed during threshold fitting: {path}")
            _, reference, unit_sources = reference_from_manifest(data_root, manifest["cases"][patient])
            if unit_sources != record["unit_sources"]:
                raise RuntimeError(f"MRI geometry inputs changed during threshold fitting: {patient}")
            truth = labels(reference, path) == 4
            values = read_margin(inputs[patient], reference)
            mask = np.zeros(truth.shape, dtype=bool)
            mask.ravel()[values["indices"]] = decision(values["et"], values["margin"], threshold)
            result.append(binary_metrics(mask, truth, values["spacing_mm"])["hd95_mm"])
        print(f"train HD95 | t={threshold:.9g} | {np.mean(result):.6f} mm", flush=True)
        return result

    frozen_grid = {}
    for threshold, per_case in scores.items():
        frozen_grid[threshold] = {
            "threshold": threshold, "et_dice": math.fsum(row[0] for row in per_case) / len(patients),
            "events": {key: sum(row[i] for row in per_case) for i, key in enumerate(EVENTS, 1)},
            "et_hd95_mm": None,
        }
    original = frozen_grid[0.0]
    original_hd = hd95s(0.0)
    original["et_hd95_mm"] = math.fsum(original_hd) / len(patients)
    rankings = sorted(grid, key=lambda t: (-frozen_grid[t]["et_dice"], abs(t), t))
    for t in rankings:
        row = frozen_grid[t]
        if any(row["events"][name] > original["events"][name] for name in EVENTS):
            row["status"] = "event protection failed"
            continue
        selected_hd = original_hd if t == 0.0 else hd95s(t)
        row["et_hd95_mm"] = math.fsum(selected_hd) / len(patients)
        if row["et_hd95_mm"] <= original["et_hd95_mm"]:
            selected = t
            row["status"] = "selected"
            break
        row["status"] = "HD95 protection failed"
    for row in frozen_grid.values():
        row.setdefault("status", "ranked below selected threshold")

    table = out.with_name("threshold_per_patient.csv")
    write_csv(table, [{"patient_id": patient, "truth_sha256": processed[i]["truth"]["sha256"],
                       "baseline_et_dice": scores[0.0][i][0], "calibrated_et_dice": scores[selected][i][0],
                       "baseline_et_hd95_mm": original_hd[i], "calibrated_et_hd95_mm": selected_hd[i],
                       **{f"{label}_{flag}": scores[t][i][j] for label, t in (("baseline", 0.0), ("calibrated", selected))
                          for j, flag in enumerate(EVENTS, 1)}}
                      for i, patient in enumerate(patients)])
    write_json(out, {
        **provenance(), "source_code": fingerprint(Path(__file__)), "manifest": fingerprint(args.manifest),
        "training_shards": shards, "parent": parent, "split": "train", "n_patients": len(patients),
        "pilot_ids": pilot, "scale_definition": "10th percentile of nonzero |m0| within original TC, first 8 train IDs",
        "scale": scale, "grid_factors": GRID_FACTORS, "grid": list(frozen_grid.values()), "selected": selected,
        "original": original, "calibrated": frozen_grid[selected],
        "fitting": "maximize Dice with HD95 and event protection, tie-break by absolute threshold then threshold",
        "training_patients_seen_by_original_parent": True, "patient_table": fingerprint(table),
        "truth_unit_recovered_from_registered_mri": {row["patient_id"]: row["unit_sources"] for row in processed
                                                     if row["unit_sources"]},
        "wall_seconds": time.perf_counter() - started,
    })
    print(f"Frozen threshold {selected:.9g}: {out}", flush=True)


if __name__ == "__main__":
    main()
