"""Regression checks for the three frozen BraTS2020 calibration entry points."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("fcntl")
if not (Path(__file__).resolve().parents[2] / "common/brats2020").is_dir():
    pytest.skip("Requires the shared BraTS2020 server package", allow_module_level=True)

from evaluate_core_et import corrected_mask, summarize_flips
from export_core_et import core_features
import fit_core_et as fit


def test_coordinates_et_tie_and_raw_mapping():
    logits = torch.zeros(1, 4, 2, 2, 2)
    logits[0, 1, 0, 1, 0] = logits[0, 3, 0, 1, 0] = 2
    logits[0, 3, 1, 1, 0] = 3
    logits[0, 2, 0, 0, 1] = 5
    image = torch.arange(32).reshape(1, 4, 2, 2, 2).float()
    case = core_features(logits, image)
    np.testing.assert_array_equal(case["core_index"], [2, 6])
    np.testing.assert_array_equal(case["m"], [0, 3])
    np.testing.assert_array_equal(case["x"], [10, 14])
    assert case["baseline"].ravel()[1] == 2
    before = case["baseline"].ravel()[case["core_index"]]
    fitted = dict(means=[0, 0], scales=[1, 1], arms={"C": dict(intercept=0., slopes=[1., 0.])})
    replay = fit.predict_core_labels("C", fitted, case["m"], case["x"], before)
    np.testing.assert_array_equal(corrected_mask(case["baseline"], case["core_index"], replay), case["baseline"])
    assert summarize_flips(before, np.array([4, 1]), np.array([True, False])) == {
        "1_to_4_corrected_et": 1, "1_to_4_introduced_et_error": 0,
        "4_to_1_corrected_et": 1, "4_to_1_introduced_et_error": 0}


def test_patient_weighting_constant_feature_and_mode(tmp_path, monkeypatch):
    ids = ["one", "two"]
    manifest = dict(sha256="manifest", splits={"train": ids + ["three"]})
    monkeypatch.setattr(fit, "load_manifest", lambda path: manifest)
    export = dict(schema_version=1, split="train", case_ids=ids, partial=True, epoch=100,
                  manifest_sha256="manifest", checkpoint_sha256=fit.BASELINE_SHA, manifest_path="mock")
    (tmp_path / "export.json").write_text(json.dumps(export))
    (tmp_path / "cases").mkdir()
    for case, margin in zip(ids, ([-1, 1], [2, 2, 2, 2])):
        m = np.asarray(margin, np.float32)
        np.savez(tmp_path / "cases" / (case + ".npz"), m=m, x=np.ones(len(m), np.float32),
                 baseline=np.where(m > 0, 4, 1).astype(np.uint8), core_index=np.arange(len(m), dtype=np.int32),
                 y=np.array([0, 1] * (len(m) // 2), np.uint8))
    with pytest.raises(ValueError, match="cohort"):
        fit.fit(tmp_path, tmp_path / "wrong.json", False)
    path = tmp_path / "smoke.json"
    fit.fit(tmp_path, path, True)
    model = fit.load_fitted(path)
    np.testing.assert_allclose(model["means"], [1, 1])
    assert model["scales"][1] == 1
    assert model["arms"]["C"]["slopes"][1] == pytest.approx(0)
    with pytest.raises(FileExistsError):
        fit.fit(tmp_path, path, True)
