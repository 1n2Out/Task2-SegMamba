"""Patient-fold audit of score-only versus score plus distance for fixed ET additions."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import platform
import tempfile
import time

import numpy as np
import scipy
from scipy.special import expit
from threadpoolctl import threadpool_limits

from audit_et_reachability import BASELINE_SHA, sha256, write_csv
from export_et_candidate_scores import (
    RADIUS_MM, STAGE1_SHA, original_case, read_stage1, write_json,
)
from brats2020.metrics import REGIONS
from fit_core_et import RIDGE, fit_arm

SEED = 42
SAMPLE_CAP = 4096
THRESHOLDS = np.r_[np.arange(201) / 200, 1.01]
TOLERANCE = 1e-12
ET = tuple(REGIONS).index("ET")


@dataclass
class Case:
    patient_id: str
    group: str
    features: np.ndarray
    baseline: np.ndarray  # region × (predicted, target, true positive)
    add_prediction: np.ndarray
    add_tp: np.ndarray
    voxel_mm3: float


def region_masks(labels):
    return tuple(np.isin(labels, values) for values in REGIONS.values())


def build_case(patient_id, group, baseline, target, index, margin, distance, spacing):
    before = baseline.ravel()[index]
    expected = target.ravel()[index]
    add_prediction = ~np.column_stack(region_masks(before))
    add_tp = add_prediction & np.column_stack(region_masks(expected))
    counts = np.asarray([(p.sum(), t.sum(), np.count_nonzero(p & t))
                         for p, t in zip(region_masks(baseline), region_masks(target))])
    return Case(patient_id, group, np.column_stack((margin, distance)), counts,
                add_prediction, add_tp, float(np.prod(spacing)))


def load_cases(stage1, scores):
    source_path, source, manifest, patients, primary, inputs = read_stage1(stage1)
    score_path = scores / "export.json"
    score_meta = json.loads(score_path.read_text(encoding="utf-8"))
    expected = dict(schema_version=1, split="train", partial=False, epoch=100, radius_mm=RADIUS_MM,
                    case_ids=source["case_ids"], checkpoint_sha256=BASELINE_SHA, stage1_sha256=STAGE1_SHA,
                    manifest_sha256=manifest["sha256"], original_export_sha256=sha256(source_path))
    if any(score_meta[k] != v for k, v in expected.items()):
        raise ValueError("Expected the registered complete TRAIN score export")
    if sha256(scores / "preregistered.md") != score_meta["registration_sha256"]:
        raise ValueError("Score export preregistration snapshot changed")
    cases = []
    for patient_id in source["case_ids"]:
        filename = scores / "cases" / f"{patient_id}.npz"
        if sha256(filename) != score_meta["cases"][patient_id]["sha256"]:
            raise ValueError(f"Score package changed: {patient_id}")
        image, target, baseline = original_case(source_path, source, patient_id, inputs[patient_id])
        del image
        with np.load(filename, allow_pickle=False) as package:
            index, margin, distance = (package[key] for key in ("index", "margin", "distance_mm"))
        if (index.ndim != 1 or index.dtype != np.int32 or index.shape != margin.shape
                or index.shape != distance.shape or len(index) != int(primary[patient_id]["candidate_voxels"])
                or (index.size and (index[0] < 0 or index[-1] >= baseline.size or (np.diff(index) <= 0).any()))
                or np.any(baseline.ravel()[index] == 4) or not np.isfinite(margin).all()
                or not np.isfinite(distance).all() or ((distance <= 0) | (distance > RADIUS_MM)).any()):
            raise ValueError(f"Invalid candidate arrays: {patient_id}")
        case = build_case(patient_id, patients[patient_id]["et_group"], baseline, target,
                          index, margin, distance, inputs[patient_id]["spacing_xyz_mm"])
        phase1 = patients[patient_id]
        if (tuple(case.baseline[ET]) != tuple(int(phase1[k]) for k in
                ("predicted_et_voxels", "gt_et_voxels", "overlap_voxels"))
                or int(case.add_tp[:, ET].sum()) != int(primary[patient_id]["candidate_true_et"])):
            raise ValueError(f"Original ET statistics disagree with stage 1: {patient_id}")
        cases.append(case)
    return cases, score_path, score_meta


def sampling_and_fit(cases):
    rng = np.random.default_rng(SEED)
    features, truth, sample_weights = [], [], []
    for case in cases:
        count = len(case.features)
        if not count:
            continue
        selection = np.sort(rng.choice(count, SAMPLE_CAP, replace=False)) if count > SAMPLE_CAP else slice(None)
        features.append(case.features[selection])
        truth.append(case.add_tp[selection, ET])
        sample_weights.append(np.full(len(truth[-1]), 1 / len(truth[-1])))
    x = np.concatenate(features).astype(np.float64)
    y = np.concatenate(truth).astype(np.float64)
    w = np.concatenate(sample_weights) / len(features)
    if np.ptp(y) == 0:
        raise ValueError("Binary fit requires ET and non-ET candidates in fitting patients")
    means = w @ x
    constant = np.ptp(x, axis=0) == 0
    x -= means
    scales = np.sqrt(w @ (x ** 2))
    scales[constant] = 1.0
    x[:, constant] = 0
    x /= scales
    return dict(means=means.tolist(), scales=scales.tolist(), fit_samples=len(y),
                fit_sample_true_et=int(y.sum()), fit_nonempty_patients=len(features),
                arms={"B": fit_arm(x[:, :1], y, w), "C": fit_arm(x, y, w)})


def probabilities(case, fitted, arm):
    params = fitted["arms"][arm]
    size = len(params["slopes"])
    features = (case.features[:, :size] - fitted["means"][:size]) / fitted["scales"][:size]
    return expit(params["intercept"] + features @ params["slopes"])


def metrics(counts):
    predicted, target, tp = np.moveaxis(counts, -1, 0)
    empty = predicted + target == 0
    dice = np.divide(2 * tp, predicted + target, out=empty.astype(float), where=~empty)
    precision = np.divide(tp, predicted, out=empty.astype(float), where=predicted > 0)
    recall = np.divide(tp, target, out=empty.astype(float), where=target > 0)
    return dice, precision, recall


def counts_over_thresholds(case, scores, thresholds):
    order = np.argsort(scores)
    starts = np.searchsorted(scores[order], thresholds, side="left")
    counts = np.broadcast_to(case.baseline, (len(thresholds), *case.baseline.shape)).copy()
    for values, column in ((case.add_prediction, 0), (case.add_tp, 2)):
        cumulative = np.vstack((np.zeros(values.shape[1], dtype=int), values[order].cumsum(axis=0)))
        counts[:, :, column] += cumulative[-1] - cumulative[starts]
    return counts


def select_threshold(fit, fitted, arm):
    positives = sorted((c for c in fit if c.baseline[ET, 1] > 0),
                       key=lambda c: (c.baseline[ET, 1], c.patient_id))
    small = {c.patient_id for c in positives[:len(positives) // 2]}
    macro = np.zeros(len(THRESHOLDS))
    small_dice = np.zeros(len(THRESHOLDS))
    absent_fp = np.zeros(len(THRESHOLDS), dtype=int)
    for case in fit:
        counts = counts_over_thresholds(case, probabilities(case, fitted, arm), THRESHOLDS)
        dice, _, _ = metrics(counts)
        macro += dice.mean(axis=1) / len(fit)
        if case.patient_id in small:
            small_dice += dice[:, ET] / len(small)
        if case.baseline[ET, 1] == 0:
            absent_fp += counts[:, ET, 0] > 0
    # The last grid point blocks all changes, exactly reproducing A.
    feasible = (macro >= macro[-1] - TOLERANCE) & (absent_fp <= absent_fp[-1])
    best = small_dice[feasible].max()
    chosen = np.flatnonzero(feasible & (small_dice >= best - TOLERANCE))[-1]
    return dict(threshold=float(THRESHOLDS[chosen]), fit_small_n=len(small),
                fit_small_dice_pp=float(100 * small_dice[chosen]),
                fit_small_gain_pp=float(100 * (small_dice[chosen] - small_dice[-1])),
                fit_macro_dice_pp=float(100 * macro[chosen]),
                fit_macro_gain_pp=float(100 * (macro[chosen] - macro[-1])),
                fit_absent_fp_n=int(absent_fp[chosen]), feasible_thresholds=int(feasible.sum()))


def patient_row(case, fitted, fold):
    row = dict(patient_id=case.patient_id, fold=fold, et_group=case.group,
               target_et=int(case.baseline[ET, 1]), candidate_voxels=len(case.features),
               candidate_true_et=int(case.add_tp[:, ET].sum()), voxel_mm3=case.voxel_mm3)
    for arm in ("A", "B", "C"):
        counts = case.baseline.copy()
        if arm != "A":
            selected = probabilities(case, fitted, arm) >= fitted["arms"][arm]["threshold"]
            counts[:, 0] += case.add_prediction[selected].sum(axis=0)
            counts[:, 2] += case.add_tp[selected].sum(axis=0)
        dice, precision, recall = metrics(counts)
        added = int(counts[ET, 0] - case.baseline[ET, 0])
        recovered = int(counts[ET, 2] - case.baseline[ET, 2])
        row.update({f"{arm}_{k}": v for k, v in dict(
            predicted_et=int(counts[ET, 0]), tp_et=int(counts[ET, 2]), fp_et=int(counts[ET, 0] - counts[ET, 2]),
            recovered_et=recovered, added_non_et=added - recovered,
            et_dice_pp=float(100 * dice[ET]), et_precision_pp=float(100 * precision[ET]),
            et_recall_pp=float(100 * recall[ET]), macro_dice_pp=float(100 * dice.mean()),
            wt_dice_pp=float(100 * dice[0]), tc_dice_pp=float(100 * dice[1]),
        ).items()})
    for new, reference in (("C", "A"), ("C", "B"), ("B", "A")):
        for metric in ("et_dice_pp", "et_precision_pp", "et_recall_pp", "macro_dice_pp", "fp_et"):
            row[f"{new}_minus_{reference}_{metric}"] = row[f"{new}_{metric}"] - row[f"{reference}_{metric}"]
    return row


def evaluate_folds(cases):
    n = len(cases)
    fold_indices = np.array_split(np.random.default_rng(SEED).permutation(n), 5)
    out_of_fold, parameters = {}, []
    for fold, hold in enumerate(fold_indices, 1):
        held = set(hold.tolist())
        fit = [c for i, c in enumerate(cases) if i not in held]
        fitted = sampling_and_fit(fit)
        for arm in ("B", "C"):
            fitted["arms"][arm].update(select_threshold(fit, fitted, arm))
        fitted.update(fold=fold, fit_patient_ids=[c.patient_id for c in fit],
                      held_patient_ids=[cases[i].patient_id for i in sorted(held)])
        parameters.append(fitted)
        out_of_fold.update((i, patient_row(cases[i], fitted, fold)) for i in held)
        print(f"fold {fold}: {len(fit)} fit, {len(held)} held, "
              f"B={fitted['arms']['B']['threshold']}, C={fitted['arms']['C']['threshold']}", flush=True)
    if len(out_of_fold) != n:
        raise AssertionError("Each patient must appear exactly once in held-out outputs")
    return [out_of_fold[i] for i in range(n)], parameters


MEAN_METRICS = ("et_dice_pp", "et_precision_pp", "et_recall_pp", "macro_dice_pp", "wt_dice_pp", "tc_dice_pp")


def summarize(rows):
    groups = {group: [row for row in rows if row["et_group"] == group]
              for group in ("small", "large", "absent")}
    groups["all"] = rows
    metrics_by_group, comparisons = {}, {}
    for group, subset in groups.items():
        metrics_by_group[group] = by_arm = {}
        for arm in ("A", "B", "C"):
            means = {metric: float(np.mean([row[f"{arm}_{metric}"] for row in subset])) for metric in MEAN_METRICS}
            absent = [r for r in subset if not r["target_et"]]
            fp_volumes = np.asarray([r[f"{arm}_fp_et"] * r["voxel_mm3"] for r in absent])
            totals = {k: sum(row[f"{arm}_{k}"] for row in subset) for k in ("fp_et", "recovered_et", "added_non_et")}
            by_arm[arm] = dict(n=len(subset), **means, **totals,
                               absent_fp_patients=int(np.count_nonzero(fp_volumes)),
                               absent_fp_voxels=sum(row[f"{arm}_fp_et"] for row in absent),
                               absent_fp_mm3=float(fp_volumes.sum()),
                               absent_fp_median_mm3=float(np.median(fp_volumes)) if absent else None,
                               absent_fp_max_mm3=float(np.max(fp_volumes)) if absent else None)
        comparisons[group] = by_pair = {}
        for new, reference in (("C", "A"), ("C", "B"), ("B", "A")):
            deltas = {metric: float(np.mean([r[f"{new}_{metric}"] - r[f"{reference}_{metric}"] for r in subset]))
                      for metric in MEAN_METRICS}
            ranked = sorted(((r[f"{new}_minus_{reference}_et_dice_pp"], r["patient_id"]) for r in subset),
                            key=lambda pair: (-pair[0], pair[1]))
            gains = np.array([gain for gain, _ in ranked])
            positive = gains > TOLERANCE
            negative = gains < -TOLERANCE
            top3 = [{"patient_id": case_id, "gain_pp": gain} for gain, case_id in ranked[:3]]
            by_pair[f"{new}_minus_{reference}"] = dict(
                **deltas, improved=int(positive.sum()), declined=int(negative.sum()),
                tied=int((~(positive | negative)).sum()), median_et_dice_pp=float(np.median(gains)),
                mean_et_dice_excluding_top3_pp=float(gains[3:].mean()), top3_patients=top3,
                top3_share_of_positive_gain=float(np.maximum(gains[:3], 0).sum() / gains[positive].sum())
                if positive.any() else None,
                absent_fp_patient_delta=by_arm[new]["absent_fp_patients"] - by_arm[reference]["absent_fp_patients"],
                absent_fp_mm3_delta=by_arm[new]["absent_fp_mm3"] - by_arm[reference]["absent_fp_mm3"],
            )
    c_a = comparisons["small"]["C_minus_A"]["et_dice_pp"]
    c_b = comparisons["small"]["C_minus_B"]["et_dice_pp"]
    macro = comparisons["all"]["C_minus_A"]["macro_dice_pp"]
    negatives = comparisons["absent"]["C_minus_A"]["absent_fp_patient_delta"]
    gates = dict(small_c_minus_a_ge_1pp=c_a >= 1.0, small_c_minus_b_ge_half_pp=c_b >= 0.5,
                 c_macro_dice_ge_a=macro >= -TOLERANCE, c_absent_fp_patients_le_a=negatives <= 0)
    return dict(group_metrics=metrics_by_group, comparisons=comparisons, gates=gates,
                recommend_development_validation=all(gates.values()))


def run(args):
    started = time.perf_counter()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    cases, source_path, source = load_cases(args.stage1, args.scores)
    rows, folds = evaluate_folds(cases)
    result = summarize(rows)
    result.update(n_patients=len(cases), split="train", seed=SEED, sample_cap=SAMPLE_CAP,
                  ridge=RIDGE, radius_mm=RADIUS_MM, stage1_sha256=STAGE1_SHA,
                  registration_sha256=source["registration_sha256"], checkpoint_sha256=BASELINE_SHA,
                  manifest_sha256=source["manifest_sha256"], scores_export=str(source_path.resolve()),
                  scores_export_sha256=sha256(source_path), script_sha256=sha256(__file__),
                  python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                  elapsed_seconds=time.perf_counter() - started)
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output_dir.parent, prefix=".et-separability-") as temp:
        report = Path(temp) / "report"
        report.mkdir()
        write_csv(report / "per_patient.csv", rows)
        write_json(report / "folds.json", folds)
        write_json(report / "summary.json", result)
        report.rename(args.output_dir)
    print(f"Saved {args.output_dir} | gates={result['gates']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage1", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    with threadpool_limits(limits=1, user_api="blas"):
        run(parser.parse_args())
