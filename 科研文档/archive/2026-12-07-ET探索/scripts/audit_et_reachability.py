"""CPU-only ET error attribution and oracle opportunity audit on frozen TRAIN exports.

Oracle results use ground truth and are NOT deployable correction performance.
The candidate rule itself uses only distance to predicted ET (1/2/5 mm).
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import sys
import tempfile
import time

import numpy as np
import scipy
from scipy import ndimage

PROJECT = Path(__file__).resolve().parent
BASELINE_SHA = "c169a9a70ec315ef1ad2528b53e9da6422b0e46f4409f9d44766c61ec83d047d"
MANIFEST_SHA = "947f8678605903ce2abf686cf93eddfb4a4357d9c6539ddd67f983fddd5d8ca7"
RADII = (1, 2, 5)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dice(tp, predicted, target):
    return 2 * tp / (predicted + target) if predicted + target else 1.0


def analyze_case(patient_id, prediction, truth, spacing_xyz):
    """Arrays must be aligned XYZ original labels 0/1/2/4, spacing in mm."""
    spacing = np.asarray(spacing_xyz, dtype=float)
    if (prediction.ndim != 3 or prediction.shape != truth.shape or not prediction.size
            or spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0)
            or not np.isin(prediction, (0, 1, 2, 4)).all()
            or not np.isin(truth, (0, 1, 2, 4)).all()):
        raise ValueError("Expected aligned nonempty 3D raw-label arrays and positive XYZ spacing")
    gt, pred = truth == 4, prediction == 4
    target, predicted = int(gt.sum()), int(pred.sum())
    overlap = int(np.count_nonzero(gt & pred))
    original_dice = dice(overlap, predicted, target)
    components, count = ndimage.label(gt, structure=np.ones((3, 3, 3), dtype=np.uint8))
    hit_ids = np.zeros(count + 1, dtype=bool)
    hit_ids[np.unique(components[gt & pred])] = True
    hit_ids[0] = False
    fn = gt & ~pred
    hit_fn = fn & hit_ids[components]
    missed_fn = fn & ~hit_ids[components]
    outside_core_fn = fn & np.isin(prediction, (0, 2))
    # EDT on an all-true array measures distance to an implicit exterior zero;
    # empty ET predictions must instead have no reachable voxels at any radius.
    distance = (ndimage.distance_transform_edt(~pred, sampling=spacing)
                if predicted else np.full(prediction.shape, np.inf))
    bins = (("0_to_1mm", (distance > 0) & (distance <= 1)),
            ("1_to_2mm", (distance > 1) & (distance <= 2)),
            ("2_to_5mm", (distance > 2) & (distance <= 5)),
            ("over_5mm", (distance > 5) & np.isfinite(distance)),
            ("no_predicted_et", ~np.isfinite(distance)))
    attribution = []
    for kind, mask in (("hit_lesion_gap", hit_fn), ("missed_lesion", missed_fn)):
        for label in (0, 1, 2):
            selected = mask & (prediction == label)
            for band, band_mask in bins:
                voxels = int(np.count_nonzero(selected & band_mask))
                attribution.append(dict(patient_id=patient_id, lesion_status=kind,
                                        predicted_label=label, distance_band=band, fn_voxels=voxels,
                                        recall_loss_pp=100 * voxels / target if target else 0.0))
    if sum(row["fn_voxels"] for row in attribution) != target - overlap:
        raise AssertionError("FN attribution does not partition all missed ET voxels")
    opportunities = []
    for radius in RADII:
        candidate = ~pred & (distance <= radius)
        recovered = int(np.count_nonzero(candidate & fn))
        hit_recovered = int(np.count_nonzero(candidate & hit_fn))
        outside_hit = int(np.count_nonzero(candidate & hit_fn & outside_core_fn))
        candidates = int(candidate.sum())
        opportunities.append(dict(
            patient_id=patient_id, radius_mm=radius, candidate_voxels=candidates,
            candidate_true_et=recovered, candidate_non_et=candidates - recovered,
            candidate_hit_gap_et=hit_recovered, candidate_outside_core_hit_gap_et=outside_hit,
            oracle_all_fn_gain_pp=100 * (dice(overlap + recovered, predicted + recovered, target) - original_dice),
            oracle_hit_gap_gain_pp=100 * (dice(overlap + hit_recovered, predicted + hit_recovered, target) - original_dice),
            oracle_outside_core_hit_gap_gain_pp=100 * (dice(overlap + outside_hit, predicted + outside_hit, target) - original_dice),
            candidate_true_fraction=recovered / candidates if candidates else None,
        ))
    patient = dict(patient_id=patient_id, gt_et_voxels=target, predicted_et_voxels=predicted,
                   overlap_voxels=overlap, baseline_et_dice=original_dice, fn_voxels=target - overlap,
                   hit_gap_fn_voxels=int(hit_fn.sum()), missed_lesion_fn_voxels=int(missed_fn.sum()),
                   core_fn_voxels=int(np.count_nonzero(fn & (prediction == 1))),
                   outside_core_fn_voxels=int(outside_core_fn.sum()),
                   positive_empty_prediction=int(target > 0 and predicted == 0),
                   positive_zero_overlap=int(target > 0 and overlap == 0),
                   absent_false_positive=int(target == 0 and predicted > 0))
    return patient, attribution, opportunities


def summarize(patients, attribution, opportunities, smoke):
    positive = sorted((p for p in patients if p["gt_et_voxels"]),
                      key=lambda p: (p["gt_et_voxels"], p["patient_id"]))
    small_ids = {p["patient_id"] for p in positive[:len(positive) // 2]}
    groups = {p["patient_id"]: ("absent" if not p["gt_et_voxels"] else
                               "small" if p["patient_id"] in small_ids else "large") for p in patients}
    for row in patients + attribution + opportunities:
        row["et_group"] = groups[row["patient_id"]]
    small = [p for p in patients if p["patient_id"] in small_ids]
    counts = {name: sum(p["et_group"] == name for p in patients) for name in ("small", "large", "absent")}
    small_totals = {key: sum(p[key] for p in small) for key in
                    ("fn_voxels", "core_fn_voxels", "outside_core_fn_voxels")}
    if not smoke and (counts != dict(small=120, large=121, absent=18)
                      or small_totals != dict(fn_voxels=127614, core_fn_voxels=50628,
                                              outside_core_fn_voxels=76986)):
        raise ValueError("Training group/FN totals differ from the registered 2026-12-06 diagnosis; investigate provenance")
    cells = []
    for group in ("small", "large", "absent"):
        size = counts[group]
        for kind in ("hit_lesion_gap", "missed_lesion"):
            for label in (0, 1, 2):
                for band in ("0_to_1mm", "1_to_2mm", "2_to_5mm", "over_5mm", "no_predicted_et"):
                    rows = [r for r in attribution if r["et_group"] == group and r["lesion_status"] == kind
                            and r["predicted_label"] == label and r["distance_band"] == band]
                    cells.append(dict(et_group=group, lesion_status=kind, predicted_label=label,
                                      distance_band=band, fn_voxels=sum(r["fn_voxels"] for r in rows),
                                      affected_patients=sum(r["fn_voxels"] > 0 for r in rows),
                                      patient_mean_recall_loss_pp=sum(r["recall_loss_pp"] for r in rows) / size if size else None))
    curve = []
    for group in ("small", "large", "absent"):
        for radius in RADII:
            rows = [r for r in opportunities if r["et_group"] == group and r["radius_mm"] == radius]
            if not rows:
                continue
            gains = np.asarray([r["oracle_hit_gap_gain_pp"] for r in rows])
            curve.append(dict(et_group=group, radius_mm=radius, n_patients=len(rows),
                              mean_oracle_hit_gap_gain_pp=float(gains.mean()),
                              median_oracle_hit_gap_gain_pp=float(np.median(gains)),
                              mean_oracle_all_fn_gain_pp=float(np.mean([r["oracle_all_fn_gain_pp"] for r in rows])),
                              mean_oracle_outside_core_hit_gap_gain_pp=float(np.mean([r["oracle_outside_core_hit_gap_gain_pp"] for r in rows])),
                              patients_with_reachable_hit_gap=sum(r["candidate_hit_gap_et"] > 0 for r in rows),
                              mean_gain_excluding_top3_pp=float(np.sort(gains)[:-3].mean()) if len(rows) > 3 else None,
                              median_candidate_voxels=float(np.median([r["candidate_voxels"] for r in rows])),
                              p90_candidate_voxels=float(np.percentile([r["candidate_voxels"] for r in rows], 90)),
                              candidate_non_et_total=sum(r["candidate_non_et"] for r in rows)))
    primary = next((r for r in curve if r["et_group"] == "small" and r["radius_mm"] == 2), None)
    gates = None if smoke else dict(
        mean_oracle_at_least_2pp=primary["mean_oracle_hit_gap_gain_pp"] >= 2.0,
        at_least_half_patients_reachable=primary["patients_with_reachable_hit_gap"] >= counts["small"] / 2,
        excluding_top3_mean_at_least_1pp=primary["mean_gain_excluding_top3_pp"] >= 1.0)
    return dict(smoke=smoke, n_patients=len(patients), groups=counts, small_et_totals=small_totals,
                primary_radius_mm=2, radii_mm=list(RADII), opportunity_curve=curve,
                opportunity_gates=gates, proceed_to_separability_diagnostic=None if smoke else all(gates.values()),
                interpretation="Ground-truth oracle, add-only, fixed prediction; NOT achievable performance or evidence of generalization"), cells


def validate_source(source, manifest, smoke):
    ids = source["case_ids"]
    train = manifest["splits"]["train"]
    if (source["schema_version"] != 1 or source["split"] != "train" or not ids
            or source["epoch"] != 100 or source["checkpoint_sha256"] != BASELINE_SHA
            or source["manifest_sha256"] != MANIFEST_SHA or manifest["sha256"] != MANIFEST_SHA
            or len(train) != 259 or len(set(ids)) != len(ids) or ids != train[:len(ids)]
            or source["partial"] is not smoke or (len(ids) < len(train)) != smoke):
        raise ValueError("Expected the registered original baseline TRAIN export and matching smoke/formal mode")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    started = time.perf_counter()
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(output)
    sys.path.insert(0, str(PROJECT.parent / "common"))
    from brats2020.data import check_cache, load_manifest, open_case
    source_path = args.train_export / "export.json"
    source = json.loads(source_path.read_text(encoding="utf-8"))
    manifest = load_manifest(source["manifest_path"])
    validate_source(source, manifest, args.smoke)
    cache, root = Path(source["cache_dir"]), Path(source["data_root"])
    patients, attributions, opportunities, inputs = [], [], [], []
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".et-reachability-") as temp:
        staging = Path(temp) / "report"
        staging.mkdir()
        for index, case in enumerate(source["case_ids"], 1):
            metadata = check_cache(cache, manifest["cases"][case], root)
            image, target = open_case(cache, case)
            del image
            package_path = args.train_export / "cases" / (case + ".npz")
            with np.load(package_path, allow_pickle=False) as package:
                prediction = package["baseline"]
                core = package["core_index"]
                if (prediction.shape != target.shape or prediction.dtype != np.uint8
                        or not np.array_equal(core, np.flatnonzero(np.isin(prediction, (1, 4))))
                        or not np.array_equal(package["y"], target.ravel()[core] == 4)):
                    raise ValueError(f"Misaligned frozen export/target: {case}")
            p, a, o = analyze_case(case, np.moveaxis(prediction, 0, -1),
                                   np.moveaxis(target, 0, -1), metadata["spacing_xyz_mm"])
            patients.append(p)
            attributions.extend(a)
            opportunities.extend(o)
            inputs.append(dict(patient_id=case, export_sha256=sha256(package_path),
                               spacing_xyz_mm=list(map(float, metadata["spacing_xyz_mm"]))))
            print(f"train {index}/{len(source['case_ids'])} {case}", flush=True)
        summary, cells = summarize(patients, attributions, opportunities, args.smoke)
        for name, rows in (("patients", patients), ("attribution", attributions),
                           ("opportunities", opportunities), ("attribution_summary", cells)):
            write_csv(staging / (name + ".csv"), rows)
        summary.update(source_export=str(source_path.resolve()), source_export_sha256=sha256(source_path),
                       manifest_sha256=MANIFEST_SHA, checkpoint_sha256=BASELINE_SHA,
                       script_sha256=sha256(__file__), input_files=inputs, python=platform.python_version(),
                       numpy=np.__version__, scipy=scipy.__version__, elapsed_seconds=time.perf_counter() - started)
        (staging / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        staging.rename(output)
    print(f"Saved {output}; opportunity only, no model training or deployable performance claim", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-export", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="Partial TRAIN export; no go/no-go conclusion")
    run(parser.parse_args())
