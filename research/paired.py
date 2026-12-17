"""Review paired Dice and HD95 changes without applying experiment-specific gates."""

import argparse
import csv
from pathlib import Path

import numpy as np


REGIONS = ("WT", "TC", "ET")
METRICS = ("dice", "hd95_mm")


def _values(row, arm):
    """Frozen B tables store Dice in percent and distances in millimetres."""
    scores = np.array([[float(row[f"{arm}_{region}_{metric}"]) for metric in METRICS]
                       for region in REGIONS])
    if (not np.isfinite(scores).all() or (scores < 0).any() or (scores[:, 0] > 100).any()):
        raise ValueError(f"Invalid scores for {row['case']} / {arm}")
    macro = [float(row[f"{arm}_macro_{m}"]) for m in METRICS]
    if not np.allclose(scores.mean(axis=0), macro, atol=1e-7, rtol=0):
        raise ValueError(f"Inconsistent macro scores for {row['case']} / {arm}")
    return scores


def read_pairs(path, arms=None):
    """Return patient IDs, regional differences and ET counts in matching row order."""
    cases, differences, volumes = [], [], []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if not rows.fieldnames or len(set(rows.fieldnames)) != len(rows.fieldnames):
            raise ValueError("Expected a nonempty CSV with unique column names")
        for row in rows:
            if None in row or None in row.values():
                raise ValueError(f"Incomplete or extra fields on line {rows.line_num}")
            if arms:
                ref, alt = arms
                case = row["case"]
                target = int(row[f"{ref}_target"])
                if ref == alt or target != int(row[f"{alt}_target"]):
                    raise ValueError(f"Expected distinct arms with matching ET targets for {case}")
                differences.append(_values(row, alt) - _values(row, ref))
                volumes.append((target, int(row[f"{ref}_ET_voxels"]), int(row[f"{alt}_ET_voxels"])))
            else:
                # Standard compare output already contains candidate minus reference.
                case = row["patient_id"]
                differences.append([[float(row[f"{r.lower()}_{suffix}"])
                                     for suffix in ("dice_delta_pp", "hd95_delta_mm")]
                                    for r in REGIONS])
                volumes.append((int(row["et_target_voxels"]), int(row["baseline_et_voxels"]),
                                int(row["candidate_et_voxels"])))
            cases.append(case.strip())
    if not cases or not all(cases) or len(set(cases)) != len(cases):
        raise ValueError("Expected one row per distinct, nonempty patient ID")
    delta = np.array(differences)
    counts = np.array(volumes)
    if not np.isfinite(delta).all() or (abs(delta[:, :, 0]) > 100).any() or (counts < 0).any():
        raise ValueError("Invalid paired scores or ET counts")
    return cases, delta, counts


def describe(cases, values, higher_is_better):
    """Keep all patients in the mean. Exclusions below are sensitivity checks only."""
    change = values if higher_is_better else -values
    result = dict(mean=values.mean(), median=np.median(values), better=int((change > 0).sum()),
                  tied=int((change == 0).sum()), worse=int((change < 0).sum()))
    if len(cases) > 1:
        i = int(np.argmax(abs(values - result["mean"])))
        result.update(influential_case=cases[i], without_case=np.delete(values, i).mean())
    return result


def describe_scores(cases, scores):
    return {name: describe(cases, scores[:, i], name == "dice")
            for i, name in enumerate(METRICS)}


def review(path, arms=None):
    cases, delta, counts = read_pairs(path, arms)
    macro = delta.mean(axis=1)
    regions = dict(zip(REGIONS, delta.transpose(1, 0, 2)))
    metrics = {region: describe_scores(cases, scores)
               for region, scores in {"Macro": macro, **regions}.items()}
    target, ref, alt = counts.T
    common = (counts > 0).all(axis=1)
    common_cases = [case for case, keep in zip(cases, common) if keep]
    return {
        "patients": len(cases), "metrics": metrics,
        "et_common_n": len(common_cases),
        "et_common_metrics": describe_scores(common_cases, regions["ET"][common]) if common_cases else {},
        "dice_drop_over_1pp": int((macro[:, 0] < -1).sum()),
        "et_positive": int((target > 0).sum()),
        "et_misses": [int(((target > 0) & (v == 0)).sum()) for v in (ref, alt)],
        "et_false_positives": [int(((target == 0) & (v > 0)).sum()) for v in (ref, alt)],
        "et_empty_to_nonempty": [c for c, a, b in zip(cases, ref, alt) if a == 0 and b > 0],
        "et_nonempty_to_empty": [c for c, a, b in zip(cases, ref, alt) if a > 0 and b == 0],
    }


def print_review(report):
    print(f"Candidate minus reference | n={report['patients']} | Dice (pp), HD95 (mm)")
    print("Region   Metric       Mean     Median    Better/Tied/Worse   Most influential omission -> mean")
    rows = dict(report["metrics"])
    if report["et_common_n"]:
        rows["ET*"] = report["et_common_metrics"]
    for region, scores in rows.items():
        for metric, s in scores.items():
            counts = f"{s['better']}/{s['tied']}/{s['worse']}"
            sensitivity = (f"{s['influential_case']} -> {s['without_case']:+.3f}"
                           if "influential_case" in s else "n/a")
            print(f"{region:<8} {metric:<9} {s['mean']:+8.3f} {s['median']:+10.3f}    "
                  f"{counts:<19} {sensitivity}")
    print(f"ET* target and both predictions nonempty: {report['et_common_n']}/{report['patients']}")
    print(f"Macro Dice loss >1 pp: {report['dice_drop_over_1pp']}/{report['patients']}")
    positive = report["et_positive"]
    print(f"ET [reference, candidate] | empty predictions among {positive} positives: {report['et_misses']} | "
          f"false positives among {report['patients'] - positive} negatives: {report['et_false_positives']}")
    for field in ("et_empty_to_nonempty", "et_nonempty_to_empty"):
        print(f"{field}: {', '.join(report[field]) or 'none'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Standard paired_patients.csv or B paired table")
    parser.add_argument("--arms", nargs=2, metavar=("REFERENCE", "CANDIDATE"),
                        help="Column prefixes for a B table with Dice in percent")
    args = parser.parse_args()
    try:
        print_review(review(args.csv, args.arms))
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
