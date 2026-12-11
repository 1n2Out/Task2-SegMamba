import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


SCRIPT = (Path(__file__).resolve().parents[1] / "科研文档/archive/B第一阶段/brats2020"
          / "2026-12-10-BraTS2020小ET区域证据复核/region_audit.py")
spec = importlib.util.spec_from_file_location("et_region_audit", SCRIPT)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_region_features_are_independent_of_truth_and_cover_tc_exterior():
    original = np.zeros((12, 12, 12), dtype=np.uint8)
    original[4, 4, 4] = 1
    alternative, truth = original.copy(), original.copy()
    alternative[4, 4, 4:6] = 4
    truth[4, 4, 5] = truth[9, 9, 9] = 4
    t1 = np.random.default_rng(7).uniform(1, 3, size=original.shape)
    t1ce = t1.copy()
    t1ce[4, 4, 4:6] += 1
    margin = np.full(original.shape, -0.2)
    features, outcomes, coverage, missed = audit.extract_regions(
        "case", original, alternative, truth, margin, t1, t1ce, (1, 1, 1),
    )
    other_features, _, _, _ = audit.extract_regions(
        "case", original, alternative, original, margin, t1, t1ce, (1, 1, 1),
    )
    assert features == other_features
    assert features[0]["outside_tc_voxels"] == 1
    assert features[0]["paired_contrast"] > 0
    assert features[0]["ring_available"] == 1
    assert outcomes == [{"region_id": "case:1", "tp_voxels": 1, "fp_voxels": 1, "tp_outside_tc_voxels": 1}]
    assert coverage["both_missed_voxels"] == coverage["both_missed_regions"] == 1
    assert (missed[0]["x_start"], missed[0]["y_start"], missed[0]["z_start"]) == (9, 9, 9)


def test_budget_preserves_ties_and_allows_zero_false_positives():
    scores = np.array([0.8, 0.7, 0.7, 0.6])
    fp = np.array([0, 2, 3, 1])
    assert audit.budget_threshold(scores, fp, 0) == 0.8
    assert audit.budget_threshold(scores, fp, 4) == 0.8
    assert audit.budget_threshold(scores, fp, 5) == 0.7
    assert audit.budget_threshold(scores, fp, 6) == 0.6
    assert audit.budget_threshold(scores, np.ones(4), 0) is None


def cohort():
    features, outcomes, coverage = [], [], []
    for index in range(55):
        patient = f"case-{index:02}"
        positive = index < 50
        for proposal, true in enumerate([True, False] if positive else [False]):
            region_id = f"{patient}:{proposal}"
            features.append({
                "patient_id": patient, "region_id": region_id, "voxels": 500,
                "mean_margin": -0.2, "log_volume": 6, "paired_contrast": 2 if true else -2,
                "positive_contrast_fraction": int(true), "extent": 1, "ring_available": 1,
            })
            outcomes.append({
                "region_id": region_id, "tp_voxels": 500 * true, "fp_voxels": 500 * (not true),
                "tp_outside_tc_voxels": 0,
            })
        coverage.append({
            "patient_id": patient, "true_et_voxels": 1000 * positive, "baseline_et_voxels": 500 * positive,
            "baseline_missed_voxels": 500 * positive, "proposal_tp_voxels": 500 * positive,
            "proposal_fp_voxels": 500, "proposal_tp_outside_tc_voxels": 0,
            "et_group": "small" if index < 25 else ("large" if positive else "absent"),
        })
    return features, outcomes, coverage


@pytest.mark.parametrize("informative", [True, False])
def test_frozen_comparison_from_complete_export(tmp_path, informative):
    features, outcomes, coverage = cohort()
    if not informative:
        for row in features:
            row["paired_contrast"] = row["positive_contrast_fraction"] = 0
    patients = {row["patient_id"]: row for row in coverage}
    discovery, held_out = audit.split_patients(patients)
    assert len(discovery) == 28 and len(held_out) == 27
    assert not set(discovery) & set(held_out)
    audit.write_table(tmp_path / "review_regions.csv", features)
    audit.write_table(tmp_path / "region_outcomes.csv", outcomes)
    audit.write_table(tmp_path / "coverage.csv", coverage)
    audit.write_summary(tmp_path / "export.json", {"split": "val", "smoke": False, "patients": list(patients)})
    audit.write_summary(tmp_path / "partition.json", {"seed": 42, "discovery": discovery, "held_out": held_out})
    output = tmp_path / "result"
    audit.analyze(tmp_path, output)
    result = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert result["passed"] is informative
    assert result["totals"]["evidence"]["fp_voxels"] == result["totals"]["control"]["fp_voxels"] == 0
    assert result["mean_recovery_gain_pp"] == (100 if informative else 0)
    assert result["small_et_recovery_gain_pp"] == result["mean_recovery_gain_pp"]
    assert len(audit.read_table(output / "held_out_patients.csv")) == 27
