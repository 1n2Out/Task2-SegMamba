"""Define ET proposals, extract local evidence and compare scores on held-out patients."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy import ndimage, optimize, special


SEED = 42
FP_PER_PATIENT = 100
RING_MM = 3.0
MIN_RING = 32
CONNECTIVITY = np.ones((3, 3, 3), dtype=bool)
BASE_FEATURES = ("mean_margin", "log_volume")
EVIDENCE_FEATURES = BASE_FEATURES + ("paired_contrast", "positive_contrast_fraction", "extent", "ring_available")


def bounds(box):
    return {f"{axis}_{name}": getattr(span, name) for axis, span in zip("xyz", box)
            for name in ("start", "stop")}


def image_evidence(region, t1, t1ce, spacing):
    distance = ndimage.distance_transform_edt(~region, sampling=spacing)
    ring = (~region & (distance <= RING_MM) & (t1 != 0) & (t1ce != 0))
    if ring.sum() < MIN_RING:
        return 0.0, 0.0, 0
    relative = []
    for image in (t1, t1ce):
        q25, center, q75 = np.percentile(image[ring], [25, 50, 75])
        if q75 - q25 < 1e-3:
            return 0.0, 0.0, 0
        relative.append(np.clip((image[region] - center) / (q75 - q25), -5, 5))
    paired = relative[1] - relative[0]
    return float(paired.mean()), float(np.mean(paired > 0)), 1


def extract_regions(patient, baseline, p42, truth, margin, t1, t1ce, spacing):
    """Extract proposal features from predictions and images, then score their overlap with truth."""
    spacing = np.asarray(spacing, dtype=float)
    if (baseline.ndim != 3 or any(a.shape != baseline.shape for a in (p42, truth, margin, t1, t1ce))
            or spacing.shape != (3,) or not np.isfinite(spacing).all() or (spacing <= 0).any()
            or any(not np.isfinite(a).all() for a in (margin, t1, t1ce))):
        raise ValueError(f"Invalid geometry or image values: {patient}")
    baseline_et = baseline == 4
    p42_et = p42 == 4
    tc = (baseline == 1) | baseline_et
    additions = p42_et & ~baseline_et
    proposal_ids, _ = ndimage.label(additions, CONNECTIVITY)
    padding = np.ceil(RING_MM / spacing).astype(int)
    voxel_volume = float(np.prod(spacing))
    features, outcomes = [], []
    for index, box in enumerate(ndimage.find_objects(proposal_ids), start=1):
        tight_region = proposal_ids[box] == index
        n = int(tight_region.sum())
        crop = tuple(slice(max(0, axis.start - pad), min(length, axis.stop + pad))
                     for axis, pad, length in zip(box, padding, baseline.shape))
        region = proposal_ids[crop] == index
        paired, fraction, available = image_evidence(region, t1[crop], t1ce[crop], spacing)
        region_id = f"{patient}:{index}"
        features.append({
            "patient_id": patient, "region_id": region_id, "voxels": n,
            "voxel_mm3": voxel_volume,
            "mean_margin": float(margin[box][tight_region].mean(dtype=np.float64)),
            "log_volume": float(np.log1p(n * voxel_volume)),
            "paired_contrast": paired, "positive_contrast_fraction": fraction,
            "extent": n / tight_region.size, "ring_available": available,
            "outside_tc_voxels": int(np.count_nonzero(tight_region & ~tc[box])),
            **bounds(box),
        })
        true = (truth[box] == 4) & tight_region
        tp = int(true.sum())
        outcomes.append({"region_id": region_id, "tp_voxels": tp, "fp_voxels": n - tp,
                         "tp_outside_tc_voxels": int(np.count_nonzero(true & ~tc[box]))})
    true_et = truth == 4
    missed = true_et & ~baseline_et
    uncovered = missed & ~p42_et
    uncovered_ids, uncovered_count = ndimage.label(uncovered, CONNECTIVITY)
    missed_regions = []
    for index, box in enumerate(ndimage.find_objects(uncovered_ids), start=1):
        region = uncovered_ids[box] == index
        missed_regions.append({
            "patient_id": patient, "missed_region_id": f"{patient}:{index}",
            "voxels": int(region.sum()), "outside_tc_voxels": int(np.count_nonzero(region & ~tc[box])),
            **bounds(box),
        })
    audit = {
        "patient_id": patient, "true_et_voxels": int(true_et.sum()),
        "baseline_et_voxels": int(baseline_et.sum()),
        "baseline_missed_voxels": int(missed.sum()), "both_missed_voxels": int(uncovered.sum()),
        "both_missed_outside_tc_voxels": int(np.count_nonzero(uncovered & ~tc)),
        "both_missed_regions": uncovered_count,
        "largest_both_missed_region_voxels": max((row["voxels"] for row in missed_regions), default=0),
        "proposal_tp_voxels": sum(row["tp_voxels"] for row in outcomes),
        "proposal_fp_voxels": sum(row["fp_voxels"] for row in outcomes),
        "proposal_tp_outside_tc_voxels": sum(row["tp_outside_tc_voxels"] for row in outcomes),
    }
    if audit["proposal_tp_voxels"] + audit["both_missed_voxels"] != audit["baseline_missed_voxels"]:
        raise RuntimeError(f"Missed ET accounting does not reconcile: {patient}")
    return features, outcomes, audit, missed_regions


def read_table(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_table(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def write_summary(path, record):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def split_patients(audit):
    """Split by patient and stratify by ET presence. Truth only defines strata."""
    rng = np.random.default_rng(SEED)
    discovery, held_out = [], []
    for positive in (False, True):
        ids = sorted(patient for patient, row in audit.items() if (row["true_et_voxels"] > 0) == positive)
        ordered = rng.permutation(ids).tolist()
        discovery.extend(ordered[:(len(ids) + 1) // 2])
        held_out.extend(ordered[(len(ids) + 1) // 2:])
    return sorted(discovery), sorted(held_out)


def fit_score(rows, columns):
    matrix = np.asarray([[float(row[key]) for key in columns] for row in rows])
    patients, counts = np.unique([row["patient_id"] for row in rows], return_counts=True)
    weight_by_patient = dict(zip(patients, 1.0 / counts))
    weight = np.asarray([weight_by_patient[row["patient_id"]] for row in rows])
    weight /= weight.sum()
    truth_fraction = np.asarray([row["tp_voxels"] / row["voxels"] for row in rows])
    center = np.average(matrix, axis=0, weights=weight)
    scale = np.sqrt(np.average((matrix - center) ** 2, axis=0, weights=weight))
    scale[scale < 1e-8] = 1
    design = np.column_stack([np.ones(len(rows)), (matrix - center) / scale])

    def loss(params):
        logits = design @ params
        penalty = 0.01
        value = weight @ (np.logaddexp(0, logits) - truth_fraction * logits)
        grad = design.T @ (weight * (special.expit(logits) - truth_fraction))
        grad[1:] += penalty * params[1:]
        return value + 0.5 * penalty * (params[1:] @ params[1:]), grad

    fit = optimize.minimize(loss, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise RuntimeError(f"Region score did not converge: {fit.message}")
    return {"features": list(columns), "center": center.tolist(), "scale": scale.tolist(),
            "coefficients": fit.x.tolist()}


def score_rows(rows, model):
    matrix = np.asarray([[float(row[key]) for key in model["features"]] for row in rows])
    coefficients = np.array(model["coefficients"])
    return coefficients[0] + (matrix - model["center"]) / model["scale"] @ coefficients[1:]


def budget_threshold(scores, false_positives, cap):
    """Accept complete tied score groups, with the same discovery false-positive cap."""
    order = np.argsort(-scores, kind="stable")
    ordered_scores = scores[order]
    inclusive_end = np.r_[ordered_scores[1:] != ordered_scores[:-1], True]
    within = inclusive_end & (np.cumsum(false_positives[order]) <= cap)
    return float(ordered_scores[np.flatnonzero(within)[-1]]) if within.any() else None


def paired_interval(values):
    rng = np.random.default_rng(SEED)
    indices = rng.integers(len(values), size=(10000, len(values)))
    return np.percentile(values[indices].mean(axis=1), [2.5, 97.5]).tolist()


def evaluate_holdout(rows, audit):
    discovery, held_out = split_patients(audit)
    if not discovery or not held_out:
        raise ValueError("Discovery and held-out subsets must both contain patients")
    discovered = [row for row in rows if row["patient_id"] in discovery]
    held = [row for row in rows if row["patient_id"] in held_out]
    if (not held or not any(row["tp_voxels"] for row in discovered)
            or not any(row["fp_voxels"] for row in discovered)):
        return {"status": "insufficient_proposals", "passed": False, "discovery": discovery, "held_out": held_out}, [], []

    recorded, selections = {}, {}
    region_rows = [{"region_id": row["region_id"], "patient_id": row["patient_id"],
                    "tp_voxels": row["tp_voxels"], "fp_voxels": row["fp_voxels"]} for row in held]
    patient_rows = [dict(audit[patient]) for patient in held_out]
    patient_by_id = {row["patient_id"]: row for row in patient_rows}
    for name, features in (("control", BASE_FEATURES), ("evidence", EVIDENCE_FEATURES)):
        model = fit_score(discovered, features)
        fp = np.asarray([row["fp_voxels"] for row in discovered])
        model["threshold"] = budget_threshold(score_rows(discovered, model), fp, FP_PER_PATIENT * len(discovery))
        recorded[name] = model
        scores = score_rows(held, model)
        selected = scores >= model["threshold"] if model["threshold"] is not None else np.zeros(len(held), dtype=bool)
        selections[name] = selected
        for row in patient_rows:
            for field in ("tp_voxels", "fp_voxels", "tp_outside_tc_voxels"):
                row[f"{name}_{field}"] = 0
        for row, region, score, include in zip(held, region_rows, scores, selected):
            region.update({f"{name}_score": float(score), f"{name}_selected": int(include)})
            if include:
                for field in ("tp_voxels", "fp_voxels", "tp_outside_tc_voxels"):
                    patient_by_id[row["patient_id"]][f"{name}_{field}"] += row[field]

    eligible = [row for row in patient_rows if row["baseline_missed_voxels"] > 0]
    if not eligible:
        return {"status": "no_held_out_et_misses", "passed": False, "discovery": discovery,
                "held_out": held_out, "models": recorded}, patient_rows, region_rows
    for row in patient_rows:
        missed = row["baseline_missed_voxels"]
        for name in recorded:
            row[f"{name}_recovery_pct"] = 100 * row[f"{name}_tp_voxels"] / missed if missed else None
        row["recovery_gain_pp"] = row["evidence_recovery_pct"] - row["control_recovery_pct"] if missed else None
    differences = np.array([row["recovery_gain_pp"] for row in eligible])
    small = [row["recovery_gain_pp"] for row in eligible if row["et_group"] == "small"]
    without_top_three = float(np.sort(differences)[:-3].mean()) if len(differences) > 3 else None
    totals = {name: {field: sum(row[f"{name}_{field}"] for row in patient_rows)
                     for field in ("tp_voxels", "fp_voxels", "tp_outside_tc_voxels")}
              for name in recorded}
    new_negative_events = [
        row["patient_id"] for row in patient_rows if not row["true_et_voxels"]
        and row["evidence_fp_voxels"] and not row["control_fp_voxels"]
    ]
    new_empty_to_fp_events = [
        row["patient_id"] for row in patient_rows if not row["true_et_voxels"]
        and not row["baseline_et_voxels"] and row["evidence_fp_voxels"]
    ]
    checks = {
        "held_out_fp_voxels_non_increasing": totals["evidence"]["fp_voxels"] <= totals["control"]["fp_voxels"],
        "held_out_tp_voxels_increase": totals["evidence"]["tp_voxels"] > totals["control"]["tp_voxels"],
        "held_out_recovery_gain_at_least_one_pp": bool(differences.mean() >= 1.0),
        "positive_gain_without_top_three": without_top_three is not None and without_top_three > 0,
        "no_additional_negative_fp_events_vs_control": not new_negative_events,
        "no_new_false_positive_cases_vs_original": not new_empty_to_fp_events,
    }
    return {
        "status": "evaluated", "passed": all(checks.values()), "checks": checks,
        "discovery": discovery, "held_out": held_out, "models": recorded, "totals": totals,
        "discovery_fp_cap_per_patient_voxels": FP_PER_PATIENT, "new_negative_fp_events_vs_control": new_negative_events,
        "new_empty_to_fp_events_vs_original": new_empty_to_fp_events,
        "n_held_out_with_baseline_miss": len(eligible), "n_improved_patients": int((differences > 0).sum()),
        "mean_recovery_gain_pp": float(differences.mean()), "paired_ci95_pp": paired_interval(differences),
        "small_et_with_baseline_miss": len(small), "small_et_recovery_gain_pp": float(np.mean(small)) if small else None,
        "recovery_gain_excluding_top_three_pp": without_top_three,
        "n_held_out_proposals_selected": {name: int(selected.sum()) for name, selected in selections.items()},
    }, patient_rows, region_rows


def analyze(export, output):
    coverage = read_table(export / "coverage.csv")
    summary = json.loads((export / "export.json").read_text(encoding="utf-8"))
    if (summary["split"] != "val" or summary["smoke"] or len(coverage) != 55 or len(summary["patients"]) != 55
            or len(set(summary["patients"])) != 55 or {row["patient_id"] for row in coverage} != set(summary["patients"])):
        raise ValueError("Analysis requires a complete fixed 55-patient validation export")
    audit = {
        row["patient_id"]: {key: value if key in ("patient_id", "et_group") else int(value)
                            for key, value in row.items()}
        for row in coverage
    }
    discovery, held_out = split_patients(audit)
    partition = json.loads((export / "partition.json").read_text(encoding="utf-8"))
    if partition != {"seed": SEED, "discovery": discovery, "held_out": held_out}:
        raise ValueError("Export partition does not match the fixed patient split")
    feature_rows = read_table(export / "review_regions.csv")
    outcome_rows = read_table(export / "region_outcomes.csv")
    outcomes = {row["region_id"]: row for row in outcome_rows}
    ids = {row["region_id"] for row in feature_rows}
    if len(ids) != len(feature_rows) or len(outcomes) != len(outcome_rows) or ids != set(outcomes):
        raise ValueError("Feature and outcome IDs must match one-to-one")
    rows = []
    for row in feature_rows:
        region = {**row, **outcomes[row["region_id"]]}
        for field in ("voxels", "tp_voxels", "fp_voxels", "tp_outside_tc_voxels"):
            region[field] = int(region[field])
        if (region["patient_id"] not in audit or region["voxels"] <= 0 or region["fp_voxels"] < 0
                or region["tp_voxels"] + region["fp_voxels"] != region["voxels"]
                or not 0 <= region["tp_outside_tc_voxels"] <= region["tp_voxels"]
                or not np.isfinite([float(region[key]) for key in EVIDENCE_FEATURES]).all()):
            raise ValueError(f"Invalid proposal row: {region['region_id']}")
        rows.append(region)
    counts = {patient: np.zeros(3, dtype=int) for patient in audit}
    for row in rows:
        counts[row["patient_id"]] += [row[key] for key in ("tp_voxels", "fp_voxels", "tp_outside_tc_voxels")]
    for patient, row in audit.items():
        expected = [row[f"proposal_{key}"] for key in ("tp_voxels", "fp_voxels", "tp_outside_tc_voxels")]
        if not np.array_equal(counts[patient], expected):
            raise ValueError(f"Proposal summaries do not reconcile: {patient}")
    result, patients, regions = evaluate_holdout(rows, audit)
    result["source_export"] = str(export.resolve())
    output.mkdir(parents=True, exist_ok=False)
    write_table(output / "held_out_patients.csv", patients)
    write_table(output / "held_out_regions.csv", regions)
    write_summary(output / "summary.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
