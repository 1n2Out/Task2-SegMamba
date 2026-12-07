"""Fit patient-balanced score-only and T1ce calibrators on frozen training predictions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import scipy
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

from evaluate_brats2020 import sha256
from brats2020.data import load_manifest, write_json

BASELINE_SHA = "c169a9a70ec315ef1ad2528b53e9da6422b0e46f4409f9d44766c61ec83d047d"
SEED = 42
CAP = 32768
RIDGE = 1e-4


def fit_arm(features, y, weights):
    def objective(theta):
        bias, slope = theta[0], theta[1:]
        logits = features @ slope + bias
        residual = weights * (expit(logits) - y)
        loss = weights @ np.logaddexp(0., (1. - 2. * y) * logits) + RIDGE * (slope @ slope) / 2
        grad = np.r_[residual.sum(), features.T @ residual + RIDGE * slope]
        return loss, grad

    result = minimize(objective, np.zeros(features.shape[1] + 1), method="L-BFGS-B",
                      jac=True, options={"gtol": 1e-8, "ftol": 1e-12, "maxiter": 300})
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f"Calibrator fit failed: {result.message}")
    return {"intercept": float(result.x[0]), "slopes": result.x[1:].tolist(),
            "iterations": int(result.nit), "objective": float(result.fun)}


def load_fitted(path):
    fitted = json.loads(Path(path).read_text(encoding="utf-8"))
    if fitted["schema_version"] != 1 or fitted["checkpoint_sha256"] != BASELINE_SHA:
        raise ValueError("Unsupported calibrator or parent checkpoint")
    for key in ("means", "scales"):
        values = np.asarray(fitted[key], dtype=float)
        if values.shape != (2,) or not np.isfinite(values).all() or (key == "scales" and min(values) <= 0):
            raise ValueError(f"Invalid fitted {key}")
    for arm, dim in (("B", 1), ("C", 2)):
        params = fitted["arms"][arm]
        if len(params["slopes"]) != dim or not np.isfinite([params["intercept"], *params["slopes"]]).all():
            raise ValueError(f"Invalid coefficients for {arm}")
    return fitted


def predict_core_labels(arm, fitted, m, x, baseline):
    params = fitted["arms"][arm]
    score = np.full(m.shape, params["intercept"], dtype=np.float64)
    for i, weight in enumerate(params["slopes"]):
        feature = (m, x)[i].astype(np.float64)
        score += weight * ((feature - fitted["means"][i]) / fitted["scales"][i])
    if not np.isfinite(score).all():
        raise ValueError("Nonfinite calibration score")
    return np.where(score > 0, 4, np.where(score < 0, 1, baseline)).astype(np.uint8)


def fit(train_export, output, smoke):
    if output.exists():
        raise FileExistsError(output)
    source = train_export / "export.json"
    export = json.loads(source.read_text(encoding="utf-8"))
    manifest = load_manifest(export["manifest_path"])
    ids = export["case_ids"]
    train = manifest["splits"]["train"]
    if (export["schema_version"] != 1 or export["split"] != "train" or not ids or ids != train[:len(ids)]
            or export["partial"] is not smoke or (len(ids) < len(train)) != smoke
            or export["checkpoint_sha256"] != BASELINE_SHA or export["epoch"] != 100
            or export["manifest_sha256"] != manifest["sha256"]):
        raise ValueError("Expected the matching smoke/formal training cohort and baseline")
    rng = np.random.default_rng(SEED)
    features, labels, sample_weights, samples = [], [], [], {}
    for case in ids:
        with np.load(train_export / "cases" / (case + ".npz"), allow_pickle=False) as package:
            core, m, x, y = (package[key] for key in ("core_index", "m", "x", "y"))
            baseline = package["baseline"]
            if (core.dtype != np.int32 or not np.array_equal(core, np.flatnonzero(np.isin(baseline, (1, 4))))
                    or any(v.shape != core.shape for v in (m, x, y)) or not np.isin(y, (0, 1)).all()
                    or not np.isfinite(m).all() or not np.isfinite(x).all()
                    or not np.array_equal(baseline.ravel()[core] == 4, m > 0)):
                raise ValueError(f"Invalid core export for {case}")
            choose = np.sort(rng.choice(len(core), CAP, replace=False)) if len(core) > CAP else np.arange(len(core))
            n = len(choose)
            samples[case] = {"core_voxels": len(core), "sampled": n,
                             "indices_sha256": hashlib.sha256(core[choose].astype("<i4").tobytes()).hexdigest()}
            if n:
                features.append(np.column_stack((m[choose], x[choose])))
                labels.append(y[choose])
                sample_weights.append(np.full(n, 1 / n))
    if not labels:
        raise ValueError("No predicted training core voxels")
    z = np.concatenate(features).astype(np.float64)
    y = np.concatenate(labels).astype(np.float64)
    weights = np.concatenate(sample_weights) / len(labels)
    if np.min(y) == np.max(y):
        raise ValueError("Binary fit requires both ET and non-ET targets")
    means = weights @ z
    z -= means
    scales = np.sqrt(weights @ (z ** 2))
    constant = np.ptp(z, axis=0) == 0
    scales[constant] = 1.
    z[:, constant] = 0.
    z /= scales
    fitted = dict(schema_version=1, smoke=smoke, train_case_ids=ids, manifest_sha256=manifest["sha256"],
                  checkpoint_sha256=BASELINE_SHA, export_sha256=sha256(source), samples=samples, seed=SEED,
                  sample_cap=CAP, ridge=RIDGE, means=means.tolist(), scales=scales.tolist(), threshold=0.5,
                  numpy=np.__version__, scipy=scipy.__version__, features=["m", "x"],
                  arms={"B": fit_arm(z[:, :1], y, weights), "C": fit_arm(z, y, weights)})
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as stage:
        path = Path(stage) / "model.json"
        write_json(path, fitted)
        os.link(path, output)
    print(f"Fitted B/C on {len(labels)} nonempty cores, {len(y)} voxels | smoke={smoke} | {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-export", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="Fit a partial train export for pipeline checks")
    args = parser.parse_args()
    with threadpool_limits(limits=4, user_api="blas"):
        fit(args.train_export, args.output, args.smoke)
