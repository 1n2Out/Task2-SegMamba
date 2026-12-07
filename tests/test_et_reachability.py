"""Independent geometry/oracle checks, requiring no CUDA or private datasets."""
import json
from types import SimpleNamespace
import sys

import numpy as np
import pytest

import audit_et_reachability as audit


def test_diagonal_lesions_are_connected_and_errors_partition():
    truth = np.zeros((9, 9, 9), dtype=np.uint8)
    pred = truth.copy()
    for point in ((1, 1, 1), (2, 2, 2), (3, 3, 3), (8, 8, 8)):
        truth[point] = 4
    pred[1, 1, 1] = pred[0, 8, 0] = 4
    pred[2, 2, 2], pred[3, 3, 3] = 1, 2
    p, rows, curve = audit.analyze_case("case", pred, truth, (1, 1, 1))
    assert p["hit_gap_fn_voxels"] == 2
    assert p["missed_lesion_fn_voxels"] == 1
    assert p["core_fn_voxels"] == 1
    assert p["outside_core_fn_voxels"] == 2
    assert sum(r["fn_voxels"] for r in rows) == 3
    by_radius = {r["radius_mm"]: r for r in curve}
    assert by_radius[1]["candidate_true_et"] == 0
    assert by_radius[2]["candidate_hit_gap_et"] == 1
    assert by_radius[2]["oracle_hit_gap_gain_pp"] == pytest.approx(100 * (4 / 7 - 2 / 6))
    assert by_radius[5]["candidate_outside_core_hit_gap_et"] == 1


def test_physical_distance_includes_exact_radius_and_excludes_diagonal():
    truth = np.zeros((4, 4, 4), dtype=np.uint8)
    pred = truth.copy()
    pred[1, 1, 1] = truth[1, 1, 1] = 4
    truth[2, 1, 1] = truth[1, 2, 1] = truth[2, 2, 1] = 4
    _, _, rows = audit.analyze_case("case", pred, truth, (2, 1, 3))
    assert [r["candidate_true_et"] for r in rows] == [1, 2, 3]


@pytest.mark.parametrize("has_truth", [False, True])
def test_empty_predictions_have_no_reachable_voxels(has_truth):
    truth = np.zeros((3, 3, 3), dtype=np.uint8)
    pred = truth.copy()
    if has_truth:
        truth[0, 0, 0] = 4
    p, rows, opportunities = audit.analyze_case("empty", pred, truth, (1, 1, 1))
    assert p["baseline_et_dice"] == (0 if has_truth else 1)
    assert p["positive_empty_prediction"] == int(has_truth)
    assert all(r["candidate_voxels"] == 0 and r["oracle_all_fn_gain_pp"] == 0 for r in opportunities)
    assert sum(r["fn_voxels"] for r in rows if r["distance_band"] == "no_predicted_et") == int(has_truth)


def test_distance_and_oracle_against_brute_force_coordinates():
    rng = np.random.default_rng(42)
    for _ in range(10):
        pred = rng.choice([0, 1, 2, 4], size=(4, 5, 3)).astype(np.uint8)
        truth = rng.choice([0, 1, 2, 4], size=pred.shape).astype(np.uint8)
        spacing = np.array([1., 2., 3.])
        _, _, rows = audit.analyze_case("random", pred, truth, spacing)
        positive_coordinates = np.argwhere(pred == 4)
        for row in rows:
            candidates = np.zeros(pred.shape, dtype=bool)
            for point in np.ndindex(pred.shape):
                if pred[point] != 4 and len(positive_coordinates):
                    distances = np.sqrt((((positive_coordinates - point) * spacing) ** 2).sum(axis=1))
                    candidates[point] = min(distances) <= row["radius_mm"]
            corrected = pred.copy()
            corrected[candidates & (truth == 4)] = 4
            def direct_dice(mask):
                return 2 * np.count_nonzero((mask == 4) & (truth == 4)) / ((mask == 4).sum() + (truth == 4).sum())
            assert row["candidate_voxels"] == candidates.sum()
            assert row["oracle_all_fn_gain_pp"] == pytest.approx(100 * (direct_dice(corrected) - direct_dice(pred)))


def test_summary_patient_equal_weight_and_smoke_has_no_decision():
    patients, attributions, opportunities = [], [], []
    for i, size in enumerate((0, 1, 2, 3, 4)):
        truth = np.zeros((8, 2, 2), dtype=np.uint8)
        pred = truth.copy()
        truth[:size, 0, 0] = 4
        if size:
            pred[0, 0, 0] = 4
        p, a, o = audit.analyze_case(str(i), pred, truth, (1, 1, 1))
        patients.append(p)
        attributions.extend(a)
        opportunities.extend(o)
    summary, cells = audit.summarize(patients, attributions, opportunities, True)
    assert summary["groups"] == dict(small=2, large=2, absent=1)
    primary = next(r for r in summary["opportunity_curve"] if r["et_group"] == "small" and r["radius_mm"] == 2)
    assert primary["mean_oracle_hit_gap_gain_pp"] == pytest.approx(100 * (0 + (1 - 2 / 3)) / 2)
    assert sum(r["patient_mean_recall_loss_pp"] for r in cells if r["et_group"] == "small") == 25
    assert summary["proceed_to_separability_diagnostic"] is None
    with pytest.raises(ValueError, match="totals"):
        audit.summarize(patients, attributions, opportunities, False)


@pytest.mark.parametrize("spacing", [(0, 1, 1), (1, float("nan"), 1), (1, 1)])
def test_invalid_spacing_rejected(spacing):
    mask = np.zeros((2, 2, 2), dtype=np.uint8)
    with pytest.raises(ValueError):
        audit.analyze_case("case", mask, mask, spacing)


def test_source_validation_and_smoke_io(tmp_path, monkeypatch):
    ids = [f"case{i:03}" for i in range(259)]
    manifest = dict(sha256=audit.MANIFEST_SHA, splits=dict(train=ids), cases={ids[0]: {}})
    source = dict(schema_version=1, split="train", case_ids=ids[:1], epoch=100,
                  checkpoint_sha256=audit.BASELINE_SHA, manifest_sha256=audit.MANIFEST_SHA,
                  partial=True, manifest_path="unused", cache_dir="unused", data_root="unused")
    audit.validate_source(source, manifest, True)
    for changed in (dict(split="val"), dict(partial=False), dict(checkpoint_sha256="wrong")):
        with pytest.raises(ValueError):
            audit.validate_source(dict(source, **changed), manifest, True)
    with pytest.raises(ValueError):
        audit.validate_source(source, manifest, False)
    target = np.zeros((3, 4, 5), dtype=np.uint8)  # ZXY cached order
    target[1, 1, 1] = target[1, 2, 1] = 4
    pred = np.zeros_like(target)
    pred[1, 1, 1] = 4
    core = np.flatnonzero(pred == 4).astype(np.int32)
    export = tmp_path / "export"
    (export / "cases").mkdir(parents=True)
    (export / "export.json").write_text(json.dumps(source))
    np.savez(export / "cases" / (ids[0] + ".npz"), baseline=pred, core_index=core,
             y=(target.ravel()[core] == 4).astype(np.uint8))
    # This is an I/O substitute, not a claim to have validated the server cache.
    monkeypatch.setitem(sys.modules, "brats2020.data", SimpleNamespace(
        load_manifest=lambda path: manifest,
        check_cache=lambda *args: dict(spacing_xyz_mm=(2, 1, 3)),
        open_case=lambda *args: (None, target)))
    args = SimpleNamespace(train_export=export, output_dir=tmp_path / "out", smoke=True)
    audit.run(args)
    result = json.loads((args.output_dir / "summary.json").read_text())
    assert result["n_patients"] == 1 and result["opportunity_gates"] is None
    assert len(result["input_files"][0]["export_sha256"]) == 64
    assert sorted(p.name for p in args.output_dir.iterdir()) == [
        "attribution.csv", "attribution_summary.csv", "opportunities.csv", "patients.csv", "summary.json"]
    with pytest.raises(FileExistsError):
        audit.run(args)
