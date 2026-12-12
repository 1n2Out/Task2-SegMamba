import csv
import json
import sys
from types import ModuleType

import nibabel as nib
import numpy as np
import pytest

import audit_brats_tc as audit


def test_connected_misses_and_oracle_keep_et_fixed():
    truth = np.zeros((7, 5, 5), dtype=np.uint8)
    truth[1:4, 2, 2] = [1, 4, 1]
    truth[1, 2, 3] = 2
    prediction = np.zeros_like(truth)
    prediction[1:4, 2, 2] = [1, 2, 0]
    prediction[0, 0, 0] = 4

    row, components = audit.audit_case("case", truth, prediction, (2.0, 1.0, 1.0))
    whole, inside, outside = components
    assert row["tc_fp_voxels"] == 1
    assert row["tc_fn_voxels"] == whole["inside_wt_voxels"] + whole["outside_wt_voxels"] == 2
    assert row["all_components"] == 1
    assert whole["volume_mm3"] == 4
    assert whole["bbox_xyz"] == "2:4;2:3;2:3"
    assert whole["within_2mm_voxels"] == 1
    assert whole["max_interface_mm"] == 4
    assert inside["et_voxels"] == outside["nonenhancing_voxels"] == 1
    assert row["inside_wt_oracle_wt_dice_delta"] == 0
    assert row["outside_wt_oracle_wt_dice_delta"] > 0
    assert row["all_oracle_tc_dice_delta"] == pytest.approx(6 / 7 - 2 / 5)
    assert row["all_oracle_macro_dice_delta"] == pytest.approx(
        (row["all_oracle_tc_dice_delta"] + row["all_oracle_wt_dice_delta"]) / 3)


def test_empty_and_missing_interface_remain_in_summary():
    empty = np.zeros((3, 3, 3), dtype=np.uint8)
    truth = empty.copy()
    truth[1, 1, 1] = 4
    missed, components = audit.audit_case("missed", truth, empty, (1, 1, 1))
    blank, blank_components = audit.audit_case("blank", empty, empty, (1, 1, 1))

    assert components[0]["mean_interface_mm"] is None
    assert blank_components == []
    assert blank["tc_dice"] == 1
    groups, _ = audit.summarize([missed, blank], partial=True)
    assert set(groups) == {"all"}
    assert groups["all"]["outside_wt"]["oracle_tc_dice_delta_pp"] == 50
    assert groups["all"]["outside_wt"]["within_2mm_share"] is None


def test_cli_uses_only_validation_and_verifies_scores(tmp_path, monkeypatch):
    _, count, digest = audit.DATASETS["brats2021"]
    patients = [f"case_{index:03}" for index in range(count)]
    manifest = {"sha256": digest, "splits": {"val": patients, "test": ["test_only"]},
                "cases": {p: {"label": f"{p}_seg.nii.gz"} for p in patients}}
    for dataset in ("brats2020", "brats2021"):
        package = ModuleType(dataset)
        package.__path__ = []
        module = ModuleType(f"{dataset}.data")
        module.load_manifest = lambda _: manifest
        module.UNIT_SCALE_MM = {"mm": 1.0}
        monkeypatch.setitem(sys.modules, dataset, package)
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(sys, "path", sys.path.copy())

    manifest_path = tmp_path / "split_seed42.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    report_dir = tmp_path / "report"
    predictions = report_dir / "predictions"
    predictions.mkdir(parents=True)
    array = np.zeros((3, 3, 3), dtype=np.uint8)
    array[1, 1, 1] = 1
    image = nib.Nifti1Image(array, np.eye(4))
    image.header.set_xyzt_units("mm")
    for patient in patients:
        nib.save(image, tmp_path / manifest["cases"][patient]["label"])
        nib.save(image, predictions / f"{patient}.nii.gz")
    report = {"split": "val", "manifest_sha256": digest, "checkpoint": {"epoch": 100},
              "n_patients": count, "partial_evaluation": False, "smoke_checkpoint": False}
    (report_dir / "summary.json").write_text(json.dumps(report), encoding="utf-8")
    source_csv = report_dir / "per_patient.csv"

    def record_scores(tc):
        with source_csv.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["patient_id", "WT_dice", "TC_dice", "ET_dice"])
            writer.writerows((p, 1, tc, 1) for p in patients)

    record_scores(1)
    args = ["--data-root", str(tmp_path), "--baseline-report", str(report_dir), "--output-dir"]
    full = tmp_path / "full"
    audit.main([*args, str(full)])
    result = json.loads((full / "summary.json").read_text(encoding="utf-8"))
    assert result["groups"]["all"]["patients"] == 187
    assert result["groups"]["low_tc"]["patients"] == 37
    assert result["groups"]["remaining"]["patients"] == 150
    assert result["groups"]["excluding_top3_error"]["patients"] == 184
    with (full / "components.csv").open(encoding="utf-8", newline="") as stream:
        assert list(csv.DictReader(stream)) == []

    record_scores(0.9)
    failed = tmp_path / "failed"
    with pytest.raises(ValueError, match="historical score"):
        audit.main([*args, str(failed), "--limit", "1"])
    assert not failed.exists()

    record_scores(1)
    image.header.set_xyzt_units("micron")
    nib.save(image, predictions / f"{patients[0]}.nii.gz")
    with pytest.raises(ValueError, match="Incompatible NIfTI"):
        audit.main([*args, str(failed), "--limit", "1"])
