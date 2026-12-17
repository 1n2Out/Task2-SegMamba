"""Regression tests for patient-level review. No weights, GPU or patient images."""
import csv
import json
from pathlib import Path

import pytest

from research.paired import REGIONS, review


PILOT = (Path(__file__).resolve().parents[1] / "科研文档/experiments/B/brats2020"
         / "2026-12-16-BraTS2020跨窗共享冻结验证")


@pytest.mark.parametrize("prefix,arms", [("", "ED"), ("local-", "L"), ("sequence-", "IPNT")])
def test_frozen_results(prefix, arms):
    expected = json.loads((PILOT / f"{prefix}summary.json").read_text())["all"]["pairs"]
    for arm in arms:
        result = review(PILOT / f"{prefix}paired.csv", ("G", arm))
        assert result["patients"] == 16
        assert result["dice_drop_over_1pp"] == len(expected[arm]["drops"])
        for region, metrics in result["metrics"].items():
            name = "macro" if region == "Macro" else region
            for metric, stats in metrics.items():
                assert stats["mean"] == pytest.approx(expected[arm][f"{name}_{metric}"]["delta"])
                assert stats["better"] + stats["tied"] + stats["worse"] == 16


def test_hd95_direction_and_influence():
    report = review(PILOT / "sequence-paired.csv", ("G", "N"))
    hd = report["metrics"]["Macro"]["hd95_mm"]
    assert (hd["better"], hd["tied"], hd["worse"]) == (5, 2, 9)
    assert hd["median"] == pytest.approx(0.0652337)
    assert hd["without_case"] == pytest.approx(0.46762366)
    assert report["et_empty_to_nonempty"] == [hd["influential_case"]]
    assert report["et_misses"] == [1, 0]


def test_et_common_excludes_negatives_and_empty_predictions():
    report = review(PILOT / "sequence-paired.csv", ("G", "N"))
    assert report["et_common_n"] == 10
    et = report["et_common_metrics"]
    assert et["dice"]["mean"] == pytest.approx(0.51138934)
    assert et["hd95_mm"]["mean"] == pytest.approx(0.25728151)
    assert et["hd95_mm"]["better"] == 1


def write_table(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def test_compare_cli(tmp_path, capsys):
    from evaluate_brats2020 import main

    for name, et in (("reference", 1), ("candidate", 0)):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "summary.json").write_text(json.dumps(dict(
            split="val", manifest_sha256="fixture", protocol={}, partial_evaluation=True, n_patients=1)))
        row = dict(patient_id="p", ET_target_voxels=1, ET_prediction_voxels=et)
        for region in REGIONS:
            row[region + "_dice"] = et
            row[region + "_hd95_mm"] = 373.13 * (1 - et)
        write_table(directory / "per_patient.csv", [row])
    out = tmp_path / "paired"
    main(["compare", "--baseline", str(tmp_path / "reference"), "--candidate",
          str(tmp_path / "candidate"), "--output-dir", str(out), "--review"])
    assert "et_nonempty_to_empty: p" in capsys.readouterr().out
    result = review(out / "paired_patients.csv")
    assert result["et_common_n"] == 0
    assert not result["et_common_metrics"]
    assert result["metrics"]["Macro"]["dice"]["mean"] == -100
    assert "without_case" not in result["metrics"]["ET"]["dice"]


@pytest.fixture
def pilot_row():
    with (PILOT / "sequence-paired.csv").open() as f:
        return next(csv.DictReader(f))


def test_reject_duplicate_patient(tmp_path, pilot_row):
    path = tmp_path / "bad.csv"
    write_table(path, [pilot_row, pilot_row])
    with pytest.raises(ValueError, match="distinct"):
        review(path, ("G", "N"))


@pytest.mark.parametrize("field,bad", [("N_target", -1), ("N_WT_dice", "nan"),
                                        ("N_ET_hd95_mm", -1), ("N_macro_dice", 0)])
def test_reject_invalid_inputs(tmp_path, pilot_row, field, bad):
    path = tmp_path / "bad.csv"
    write_table(path, [{**pilot_row, field: bad}])
    with pytest.raises(ValueError):
        review(path, ("G", "N"))
