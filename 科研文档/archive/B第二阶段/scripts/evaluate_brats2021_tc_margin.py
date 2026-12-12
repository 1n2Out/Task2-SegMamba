"""Calibrate a frozen TC score threshold on discovery cases and assess it once on holdout."""

import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import random
from statistics import mean
import subprocess
import sys

import numpy as np

from audit_brats_tc import dice, fingerprint, load_masks, read_baseline


SCRIPTS = Path(__file__).resolve().parent
PROJECT = SCRIPTS.parents[3]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT.parent / "common"))
from brats2020.compare import paired_interval
from brats2020.data import UNIT_SCALE_MM, check_cache, save_prediction, write_json
from brats2020.metrics import binary_metrics, evaluate_regions, REGIONS
from brats2021.data import DEFAULT_DATA_ROOT, FIXED_SPLIT_SHA256, load_manifest


ANALYSIS = PROJECT / "results/brats2021/analysis"
BASELINE = ANALYSIS / "2026-12-08-boundary-pilot/segmamba-baseline-val"
CHECKPOINT = PROJECT / "results/brats2021/segmamba-baseline/best.pth"
CHECKPOINT_SHA256 = "56c3866c00d97f768d815fabbb9c87e82c5ab6088545dde0790ee865910a3882"
SEED = 42
THRESHOLDS = (0.0, -0.025, -0.05, -0.1, -0.2, -0.4, -0.8, -1.6, -3.2, -6.4, -12.8)
MIN_MACRO_GAIN_PP = 0.50


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def design(args, patients, report, scores):
    low = sorted(patients, key=lambda case: (float(scores[case]["TC_dice"]), case))[:37]
    groups = [sorted(low), sorted(set(patients) - set(low))]
    rng = random.Random(SEED)
    discovery, holdout = [], []
    for group in groups:
        rng.shuffle(group)
        cut = (len(group) + 1) // 2
        discovery.extend(group[:cut])
        holdout.extend(group[cut:])
    weight = fingerprint(args.checkpoint)
    if weight["sha256"] != CHECKPOINT_SHA256 or weight["sha256"] != report["checkpoint"]["sha256"]:
        raise ValueError("Checkpoint differs from frozen BraTS2021 baseline")
    return {
        "dataset": "brats2021", "split": "val", "manifest": fingerprint(args.manifest),
        "manifest_split_sha256": FIXED_SPLIT_SHA256, "checkpoint": {**weight, "epoch": 100},
        "source": {name: fingerprint(args.baseline_report / name) for name in ("summary.json", "per_patient.csv")},
        "code": [fingerprint(path) for path in (
            Path(__file__), PROJECT / "train_brats2020.py", SCRIPTS / "audit_brats_tc.py")],
        "historical_inference": report["efficiency"]["protocol"], "seed": SEED, "low_tc": low,
        "discovery": sorted(discovery), "holdout": sorted(holdout), "smoke_patient": min(discovery),
        "rule": "On original label 2, assign label 1 if FP32 merged logit[1] - logit[2] > threshold.",
        "thresholds": list(THRESHOLDS),
        "selection": "Maximize discovery patient-mean TC Dice, ties prefer the threshold closest to zero.",
        "minimum_holdout_macro_dice_delta_pp": MIN_MACRO_GAIN_PP,
        "bootstrap_draws": 10000, "bootstrap_seed": SEED,
    }


def edema_margins(logits, original):
    if logits.shape[0:2] != (1, 4):
        raise ValueError("Expected one merged four-class logit volume")
    margin_zxy = (logits[0, 1].float() - logits[0, 2].float()).numpy()
    margin = np.moveaxis(margin_zxy, 0, -1)[original == 2]
    if np.any(margin > 0):
        raise ValueError("Positive core-minus-edema margin on an argmax edema voxel")
    return margin


def promotions(margin, true_tc_on_edema, thresholds):
    # Sort once and use right insertion so equality never promotes a voxel.
    order = np.argsort(margin)
    sorted_margin = margin[order]
    positives = np.r_[0, np.cumsum(true_tc_on_edema[order], dtype=np.int64)]
    positions = np.searchsorted(sorted_margin, thresholds, side="right")
    added_tp = positives[-1] - positives[positions]
    return added_tp, len(margin) - positions - added_tp


def apply_threshold(original, margin, threshold):
    edema = original == 2
    if int(edema.sum()) != len(margin):
        raise ValueError("Margin and original edema mask differ in size")
    candidate = original.copy()
    changed = margin > threshold
    candidate[edema] = np.where(changed, 1, 2)
    if not (np.array_equal(original != 0, candidate != 0)
            and np.array_equal(original == 4, candidate == 4)):
        raise ValueError("Candidate changes original WT or ET")
    return candidate


@contextmanager
def frozen_engine(args, manifest, expected):
    import torch

    from model_segmamba.experiment import load_evaluation_model, resolve_evaluation_config
    from train_brats2020 import (
        checkpoint_cache_dir, configure_cpu_threads, make_inferer, logits_to_prediction, predict_logits,
    )

    protocol = expected["historical_inference"]
    if not torch.cuda.is_available():
        raise RuntimeError("BraTS2021 frozen inference requires CUDA")
    device = torch.device("cuda:0")
    gpu = torch.cuda.get_device_properties(device)
    if (gpu.name, torch.__version__, torch.version.cuda) != (protocol["gpu"], protocol["torch"], protocol["cuda"]):
        raise ValueError("GPU model, PyTorch or CUDA differs from the historical validation export")

    with (args.checkpoint.parent / ".lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        with configure_cpu_threads(protocol["cpu_threads"]), torch.inference_mode():
            checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
            config = resolve_evaluation_config(checkpoint["config"])
            if (checkpoint["epoch"] != expected["checkpoint"]["epoch"]
                    or config["manifest_sha256"] != manifest["sha256"] or config["smoke"]
                    or any(config["modules"].values()) or config.get("loss") or config.get("model_name")):
                raise ValueError("Expected the original formal checkpoint")
            model, surgery = load_evaluation_model(checkpoint["model"], checkpoint["config"], config)
            if surgery is not None:
                raise ValueError("Frozen calibration requires the original architecture")
            del checkpoint
            torch.cuda.set_per_process_memory_fraction(min(1., config["allocator_gib"] * 2**30 / gpu.total_memory), device)
            model = model.requires_grad_(False).eval().to(device)
            inferer = make_inferer(config, device)
            actual = (list(inferer.roi_size), inferer.overlap, inferer.sw_batch_size, inferer.mode.value,
                      str(inferer.device))
            if actual != (protocol["roi_size"], protocol["overlap"], protocol["window_batch_size"],
                          protocol["blend_mode"], protocol["output_device"]):
                raise ValueError("Historical sliding-window protocol differs")
            cache = checkpoint_cache_dir(config["cache_dir"])
            data_root = Path(config["data_root"])
            environment = {"host": os.uname().nodename, "python": sys.version, "gpu": gpu.name,
                           "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                           "torch": torch.__version__, "cuda": torch.version.cuda, "cache": str(cache),
                           "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT,
                                                               text=True).strip()}

            def infer(patient):
                from train_brats2020 import CachedVolumes

                record = manifest["cases"][patient]
                metadata = check_cache(cache, record, data_root)
                volumes = CachedVolumes(cache, [patient], {patient: metadata})
                image, target = volumes.read_volume(patient)
                tensor = torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32))[None]
                old_path = args.baseline_report / "predictions" / f"{patient}.nii.gz"
                truth_path = data_root / record["label"]
                truth, old, spacing = load_masks(truth_path, old_path, UNIT_SCALE_MM)
                if not np.array_equal(truth, np.moveaxis(target, 0, -1)):
                    raise ValueError(f"{patient}: cached truth differs from original-space label")
                logits = predict_logits(model, tensor, inferer)
                original = logits_to_prediction(logits)
                if not np.array_equal(original, old):
                    raise ValueError(f"{patient}: historical mask replay differs at {np.count_nonzero(original != old)} voxels")
                return original, edema_margins(logits, original), truth, spacing, metadata, truth_path

            yield infer, environment


def run_patient(args, patient, infer, history, phase, threshold):
    original, margin, truth, spacing, metadata, truth_path = infer(patient)
    baseline = evaluate_regions(original, truth, spacing)
    for region, scores in baseline.items():
        for field in ("dice", "hd95_mm"):
            if scores[field] != float(history[f"{region}_{field}"]):
                raise ValueError(f"{patient}: historical {region} {field} differs from replay")
    true_tc = np.isin(truth, REGIONS["TC"])
    pred_tc = np.isin(original, REGIONS["TC"])
    tp, pred, target = (np.count_nonzero(mask) for mask in (pred_tc & true_tc, pred_tc, true_tc))
    on_edema = true_tc[original == 2]
    if phase == "discovery":
        added_tp, added_fp = promotions(margin, on_edema, THRESHOLDS)
        return {"patient_id": patient, "baseline_tc_dice": baseline["TC"]["dice"],
                "tc_dice": [dice(tp + int(t), pred + int(t + f), target) for t, f in zip(added_tp, added_fp)],
                "added_tp": added_tp.tolist(), "added_fp": added_fp.tolist()}

    candidate = apply_threshold(original, margin, threshold)
    if threshold == 0 and not np.array_equal(candidate, original):
        raise ValueError("The zero threshold must reproduce baseline")
    changed = candidate != original
    if np.any((original[changed] != 2) | (candidate[changed] != 1)):
        raise ValueError("Unexpected candidate label transition")
    added_tp, added_fp = (int(np.count_nonzero(mask)) for mask in (changed & true_tc, changed & ~true_tc))
    new_tc = binary_metrics(np.isin(candidate, REGIONS["TC"]), true_tc, spacing)
    if new_tc["dice"] != dice(tp + added_tp, pred + added_tp + added_fp, target):
        raise ValueError(f"{patient}: candidate TC count reconciliation failed")
    prediction = args.output_dir / phase / "predictions" / f"{patient}.nii.gz"
    temp = prediction.with_name(f".{patient}.tmp.nii.gz")
    save_prediction(candidate, metadata, temp)
    _, readback, _ = load_masks(truth_path, temp, UNIT_SCALE_MM)
    if not np.array_equal(candidate, readback):
        raise ValueError(f"{patient}: NIfTI candidate failed round trip")
    temp.replace(prediction)
    return {
        "patient_id": patient, "threshold": threshold, "candidate": fingerprint(prediction),
        "changed_voxels": added_tp + added_fp, "added_tc_tp": added_tp, "added_tc_fp": added_fp,
        "baseline_tc_fp": pred - tp, "baseline_inside_wt_tc_fn": int(on_edema.sum()),
        "wt_et_equal": True, "baseline_tc_dice": baseline["TC"]["dice"], "candidate_tc_dice": new_tc["dice"],
        "baseline_tc_hd95_mm": baseline["TC"]["hd95_mm"], "candidate_tc_hd95_mm": new_tc["hd95_mm"],
        "baseline_macro_dice": mean(scores["dice"] for scores in baseline.values()),
        "candidate_macro_dice": mean([baseline["WT"]["dice"], new_tc["dice"], baseline["ET"]["dice"]]),
    }


def summarize_held_out(rows, protocol):
    groups = {"all": rows, "historical_low_tc": [r for r in rows if r["patient_id"] in protocol["low_tc"]],
              "remaining": [r for r in rows if r["patient_id"] not in protocol["low_tc"]]}
    output = {}
    for name, group in groups.items():
        metrics = {}
        for field, scale in (("tc_dice", 100), ("tc_hd95_mm", 1), ("macro_dice", 100)):
            reference = [scale * row[f"baseline_{field}"] for row in group]
            candidate = [scale * row[f"candidate_{field}"] for row in group]
            delta = paired_interval([b - a for a, b in zip(reference, candidate)],
                                    protocol["bootstrap_draws"], protocol["bootstrap_seed"])
            metrics[field] = {"baseline": mean(reference), "candidate": mean(candidate), **delta}
        counts = (row["candidate_tc_dice"] - row["baseline_tc_dice"] for row in group)
        deltas = list(counts)
        output[name] = {
            "patients": len(group), **metrics,
            "tc_dice_patients_improved": sum(d > 0 for d in deltas),
            "tc_dice_patients_declined": sum(d < 0 for d in deltas),
            "tc_dice_patients_unchanged": sum(d == 0 for d in deltas),
            "patients_with_new_tc_fp": sum(row["added_tc_fp"] > 0 for row in group),
            **{field: sum(row[field] for row in group)
               for field in ("added_tc_tp", "added_tc_fp", "baseline_tc_fp", "baseline_inside_wt_tc_fn")},
        }
    return output


def run_phase(args, manifest, protocol, scores):
    out = args.output_dir
    phase = args.phase
    phase_dir = out / phase
    phase_dir.mkdir(exist_ok=True)
    case_dir = phase_dir / "cases"
    case_dir.mkdir(exist_ok=True)
    result = phase_dir / "summary.json"
    if result.exists():
        raise FileExistsError(f"Phase already finished: {result}")
    if phase != "smoke" and not (out / "smoke/summary.json").is_file():
        raise ValueError("A completed discovery-side smoke check is required")
    if phase == "holdout":
        selection_path = out / "discovery/summary.json"
        selection = read_json(selection_path)
        if (selection["protocol"] != fingerprint(out / "protocol.json") or selection["phase"] != "discovery"
                or selection["patients"] != len(protocol["discovery"])):
            raise ValueError("Discovery result does not match the frozen protocol")
        threshold = selection["threshold"]
    else:
        threshold = None if phase == "discovery" else -0.1
    patients = [protocol["smoke_patient"]] if phase == "smoke" else protocol[phase]
    with frozen_engine(args, manifest, protocol) as (infer, environment):
        write_json(phase_dir / "environment.json", environment)
        rows = []
        for index, patient in enumerate(patients, 1):
            path = case_dir / f"{patient}.json"
            if path.is_file():
                row = read_json(path)
                if row["patient_id"] != patient or (phase != "discovery" and
                        (row["threshold"] != threshold or row["candidate"] != fingerprint(Path(row["candidate"]["path"])))):
                    raise ValueError(f"Stored case does not match this run: {patient}")
            else:
                row = run_patient(args, patient, infer, scores[patient], phase, threshold)
                write_json(path, row)
            rows.append(row)
            print(f"{phase} {index}/{len(patients)} {patient}", flush=True)
    summary = {"phase": phase, "patients": len(rows), "protocol": fingerprint(out / "protocol.json")}
    if phase == "discovery":
        grid = [{"threshold": value, "mean_tc_dice": mean(r["tc_dice"][i] for r in rows),
                 "added_tc_tp": sum(r["added_tp"][i] for r in rows), "added_tc_fp": sum(r["added_fp"][i] for r in rows)}
                for i, value in enumerate(THRESHOLDS)]
        best = max(grid, key=lambda entry: (entry["mean_tc_dice"], entry["threshold"]))
        summary.update(grid=grid, threshold=best["threshold"], baseline_tc_dice=mean(r["baseline_tc_dice"] for r in rows))
    elif phase == "holdout":
        groups = summarize_held_out(rows, protocol)
        summary.update(threshold=threshold, selection=fingerprint(selection_path), groups=groups,
                       passes_macro_reference=groups["all"]["macro_dice"]["mean_delta"] >= MIN_MACRO_GAIN_PP,
                       wt_et_equal=all(row["wt_et_equal"] for row in rows))
    else:
        summary.update(threshold=threshold, result=rows[0])
    write_json(result, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("register", "smoke", "discovery", "holdout"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_DATA_ROOT / "split_seed42.json")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--baseline-report", type=Path, default=BASELINE)
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    patients = manifest["splits"]["val"]
    if len(patients) != 187 or len(set(patients)) != 187:
        raise ValueError("Expected the full BraTS2021 validation cohort")
    report, scores = read_baseline(args.baseline_report, patients, FIXED_SPLIT_SHA256)
    protocol = design(args, patients, report, scores)
    path = args.output_dir / "protocol.json"
    if args.phase == "register":
        args.output_dir.mkdir(parents=True, exist_ok=False)
        write_json(path, protocol)
        return
    if read_json(path) != protocol:
        raise ValueError("Current inputs or source code differ from registered protocol")
    with (args.output_dir / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_phase(args, manifest, protocol, scores)


if __name__ == "__main__":
    main()
