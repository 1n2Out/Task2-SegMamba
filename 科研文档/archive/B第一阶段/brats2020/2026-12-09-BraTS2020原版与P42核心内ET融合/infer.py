"""Run historical BraTS2020 inference and export training-side ET margins."""

import argparse
import fcntl
import json
import os
import time
from contextlib import ExitStack
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from attribute import (
    BASELINE_REPORT, BASELINE_RUN, OUTPUT, P42_REPORT, P42_RUN, P42_SHA256,
    check_geometry, fingerprint, labels, provenance, spacing, write_csv,
)
from brats2020.compare import read_report
from brats2020.data import (
    DEFAULT_DATA_ROOT, PREPROCESS_VERSION, check_cache, load_manifest, prepare_case, save_prediction, write_json,
)
from brats2020.metrics import REGIONS, evaluate_regions
from evaluate_brats2020 import training_efficiency
from model_segmamba.experiment import load_evaluation_model, resolve_evaluation_config
from train_brats2020 import CachedVolumes, checkpoint_cache_dir, configure_cpu_threads, make_inferer

NAMES = ("baseline", "p42")
RULES = {
    "precision": "FP16 AMP", "margin_precision": "FP32", "roi_size": [128, 128, 128],
    "overlap": 0.5, "mode": "gaussian", "window_batch_size": 1, "logits_device": "cpu",
    "tta": False, "raw_label_by_channel": [0, 1, 2, 4], "preprocess_version": PREPROCESS_VERSION,
    "calibrated": "threshold on original ET minus non-enhancing core score within original TC",
    "ordinary": "argmax of mean full-volume four-channel logits",
    "candidate": "sign of mean ET minus non-enhancing core score within original TC",
    "tie": "retain original label for restricted rules",
}


class Inference:
    def __init__(self, args, names, stack, manifest, historical):
        self.device = torch.device("cuda:0")
        if not torch.cuda.is_available():
            raise RuntimeError("SegMamba CUDA is unavailable in this process")
        gpu = torch.cuda.get_device_properties(self.device)
        self.environment = {
            **provenance(), "torch": torch.__version__, "cuda": torch.version.cuda,
            "gpu": gpu.name, "gpu_total_bytes": gpu.total_memory, "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "cpu_threads": args.cpu_threads, "inference": RULES,
        }
        stack.enter_context(configure_cpu_threads(args.cpu_threads))
        stack.enter_context(torch.inference_mode())
        self.models, self.parents = {}, {}
        cache_paths, data_paths, limits = set(), set(), []
        for name in names:
            run = getattr(args, f"{name}_run").resolve(strict=True)
            lock = stack.enter_context((run / ".lock").open("rb"))
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            checkpoint_path = run / "best.pth"
            identity = fingerprint(checkpoint_path)
            if identity["sha256"] != historical[name]["checkpoint"]["sha256"] or (
                    name == "p42" and identity["sha256"] != P42_SHA256):
                raise ValueError(f"Unexpected frozen weights: {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            source = checkpoint["config"]
            run_path = run / "run.json"
            snapshot = json.loads(run_path.read_text(encoding="utf-8"))["config"]
            stable_paths = {"cache_dir"}
            if ({key: value for key, value in source.items() if key not in stable_paths}
                    != {key: value for key, value in snapshot.items() if key not in stable_paths}):
                raise ValueError(f"Checkpoint config differs from run snapshot: {run}")
            cache = checkpoint_cache_dir(source["cache_dir"]).resolve()
            if cache != checkpoint_cache_dir(snapshot["cache_dir"]).resolve():
                raise ValueError(f"Run snapshot and checkpoint resolve to different caches: {run}")
            data_root = Path(source["data_root"]).resolve()
            if (source["manifest_sha256"] != manifest["sha256"] or source["smoke"]
                    or list(source["patch_size"]) != RULES["roi_size"] or source.get("model_name") is not None):
                raise ValueError(f"Unexpected checkpoint protocol: {run}")
            training = training_efficiency(run, source["epochs"])
            if (not training["finished"] or checkpoint["epoch"] != training["best_validation_epoch"]
                    or checkpoint["best_dice"] != training["best_validation_mean_dice"]):
                raise ValueError(f"Checkpoint is not the best completed formal run: {run}")
            config = resolve_evaluation_config(source)
            model, surgery = load_evaluation_model(checkpoint["model"], source, config)
            if surgery is not None:
                raise ValueError("Frozen original/P42 evaluation requires historical unmodified architectures")
            self.models[name] = model.requires_grad_(False)
            self.parents[name] = {
                "checkpoint": {**identity, "epoch": checkpoint["epoch"]}, "run": fingerprint(run_path),
                "checkpoint_config": source, "run_config": snapshot, "effective_config": config,
                "training": training, "resolved_cache": str(cache),
            }
            cache_paths.add(cache)
            data_paths.add(data_root)
            limits.append(config["allocator_gib"])
            del checkpoint
        if len(cache_paths) != 1 or len(data_paths) != 1:
            raise ValueError("Both models must use the same volume cache and NIfTI root")
        self.cache_dir = cache_paths.pop()
        self.data_root = data_paths.pop()
        self.inferer = make_inferer(config, self.device)
        torch.cuda.set_per_process_memory_fraction(min(1.0, min(limits) * 2**30 / gpu.total_memory), self.device)
        for model in self.models.values():
            model.to(self.device)

    def read(self, manifest, patient, *, allow_prepare=False):
        record = manifest["cases"][patient]
        loader = prepare_case if allow_prepare else check_cache
        metadata = loader(self.cache_dir, record, self.data_root)
        volumes = CachedVolumes(self.cache_dir, [patient], {patient: metadata})
        image, truth = volumes.read_volume(patient)
        image = torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32))[None]
        return image, np.moveaxis(truth, 0, -1), metadata

    def run(self, name, image):
        torch.cuda.synchronize(self.device)
        torch.cuda.reset_peak_memory_stats(self.device)
        started = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.float16):
            logits = self.inferer(image, self.models[name])
        if not torch.isfinite(logits).all().item():
            raise RuntimeError(f"Nonfinite merged logits: {name}")
        logits = logits[0].float()
        raw = argmax_xyz(logits)
        torch.cuda.synchronize(self.device)
        cost = {
            "seconds": time.perf_counter() - started,
            "peak_allocated_gib": torch.cuda.max_memory_allocated(self.device) / 2**30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved(self.device) / 2**30,
            "resident_bytes_before_windows": sum(p.numel() * p.element_size() for p in self.models[name].parameters()),
        }
        return logits, raw, cost


def argmax_xyz(logits):
    raw = logits.argmax(dim=0).to(torch.uint8).numpy()
    raw[raw == 3] = 4
    return np.moveaxis(raw, 0, -1)


def core_mask(raw):
    return (raw == 1) | (raw == 4)


def core_margin(logits, core):
    # Index after moving to XYZ, matching the boolean selection order used by NumPy.
    return np.moveaxis((logits[3] - logits[1]).numpy(), 0, -1)[core]


def relabel(original, core, margin, threshold):
    result = original.copy()
    inside = result[core]
    inside[margin > threshold] = 4
    inside[margin < threshold] = 1
    result[core] = inside
    return result


def assert_preserved(original, result):
    wt = np.array_equal(original != 0, result != 0)
    tc = np.array_equal(core_mask(original), core_mask(result))
    if not wt or not tc:
        raise ValueError("Restricted rule changed WT or TC")


def historical_reports(args, manifest):
    reports, scores = {}, {}
    for name, directory in (("baseline", args.baseline_report), ("p42", args.p42_report)):
        reports[name], scores[name] = read_report(directory)
        report = reports[name]
        if (set(scores[name]) != set(manifest["splits"]["val"]) or report["split"] != "val"
                or report["manifest_sha256"] != manifest["sha256"] or report["partial_evaluation"]):
            raise ValueError(f"Historical validation report does not match the fixed split: {directory}")
    return reports, scores


def check_replay(name, patient, raw, reference, scores, historical_dir, current_scores):
    path = historical_dir / "predictions" / f"{patient}.nii.gz"
    old = nib.load(str(path))
    check_geometry(old, reference, path)
    differences = int(np.count_nonzero(raw != labels(old, path)))
    differences_metrics = {f"{region}_{metric}": current_scores[region][metric] - scores[name][patient][metric][region]
                           for region in REGIONS for metric in ("dice", "hd95_mm")}
    if differences or any(differences_metrics.values()):
        raise RuntimeError(f"Historical replay differs for {name}/{patient}: {differences} labels, {differences_metrics}")
    return fingerprint(path)


def compare_saved(path, original, reference):
    image = nib.load(str(path))
    check_geometry(image, reference, path)
    if not np.array_equal(original, labels(image, path)):
        raise ValueError(f"Saved NIfTI labels differ: {path}")


def smoke(args, manifest, reports, prior_scores, stack):
    engine = Inference(args, NAMES, stack, manifest, reports)
    patient = manifest["splits"]["val"][0]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    image, truth, metadata = engine.read(manifest, patient)
    ref_path = engine.data_root / manifest["cases"][patient]["label"]
    reference = nib.load(str(ref_path))
    if not np.array_equal(truth, labels(reference, ref_path)):
        raise ValueError(f"Cached truth differs from {ref_path}")
    # Measure one warm original-model pass before the second model is resident.
    second = engine.models["p42"].cpu()
    engine.run("baseline", image)
    torch.cuda.empty_cache()
    _, _, single = engine.run("baseline", image)
    second.to(engine.device)
    engine.run("p42", image)
    a, original, cost_a = engine.run("baseline", image)
    b, p42, cost_b = engine.run("p42", image)
    start = time.perf_counter()
    core = core_mask(original)
    candidate = relabel(original, core, (core_margin(a, core) + core_margin(b, core)) * 0.5, 0.0)
    ordinary = argmax_xyz((a + b) * 0.5)
    elapsed = time.perf_counter() - start
    assert_preserved(original, candidate)
    history_dirs = {"baseline": args.baseline_report, "p42": args.p42_report}
    scores, sources, artifacts = {}, {}, {}
    for name, raw in (("baseline", original), ("p42", p42), ("candidate", candidate), ("ordinary", ordinary)):
        path = args.output_dir / f"{name}.nii.gz"
        save_prediction(raw, metadata, path)
        compare_saved(path, raw, reference)
        artifacts[name] = fingerprint(path)
        scores[name] = evaluate_regions(raw, truth, spacing(reference))
        if name in history_dirs:
            sources[name] = check_replay(name, patient, raw, reference, prior_scores, history_dirs[name], scores[name])
    if any(scores["baseline"][region] != scores["candidate"][region] for region in ("WT", "TC")):
        raise ValueError("Restricted candidate changed original WT/TC scores")
    write_json(args.output_dir / "summary.json", {
        **engine.environment, "patient_id": patient, "manifest": fingerprint(args.manifest),
        "parents": engine.parents, "truth": fingerprint(ref_path), "historical_predictions": sources,
        "scores": scores, "outputs": artifacts, "wt_tc_identical": True, "nifti_roundtrip": True,
        "source_code": fingerprint(Path(__file__)), "scoring_code": fingerprint(Path(__file__).with_name("attribute.py")),
        "timing": {"baseline_only": single, "dual_baseline": cost_a, "dual_p42": cost_b, "fusion_seconds": elapsed,
                   "scope": "warm whole-volume merged logits and argmax, with model weights already resident"},
    })
    print(f"Smoke passed for {patient} on {engine.environment['gpu']}: {args.output_dir}", flush=True)


def export_train(args, manifest, reports, stack):
    engine = Inference(args, ("baseline",), stack, manifest, reports)
    patients = manifest["splits"]["train"]
    if len(patients) != 259 or len(set(patients)) != 259:
        raise ValueError("Expected the full 259-patient training split")
    if not 0 <= args.shard < args.shards <= len(patients):
        raise ValueError("Invalid training shard")
    patients = patients[args.shard::args.shards]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    for index, patient in enumerate(patients, 1):
        image, truth, metadata = engine.read(manifest, patient)
        if index == 1:
            engine.run("baseline", image)
        logits, original, timing = engine.run("baseline", image)
        core = core_mask(original)
        path = args.output_dir / f"{patient}.npz"
        np.savez_compressed(path, shape=truth.shape, spacing_mm=metadata["spacing_xyz_mm"],
                            indices=np.flatnonzero(core).astype(np.uint32),
                            et=original[core] == 4, margin=core_margin(logits, core))
        rows.append({"patient_id": patient, **timing, "margin_sha256": fingerprint(path)["sha256"]})
        print(f"train {index}/{len(patients)} | {patient} | {timing['seconds']:.3f}s", flush=True)
    write_csv(args.output_dir / "per_patient.csv", rows)
    write_json(args.output_dir / "summary.json", {
        **engine.environment, "manifest": fingerprint(args.manifest), "parents": engine.parents,
        "shard": args.shard, "shards": args.shards, "patients": patients,
        "source_code": fingerprint(Path(__file__)),
        "patient_table": fingerprint(args.output_dir / "per_patient.csv"),
    })


def add_input_arguments(parser):
    parser.add_argument("--manifest", type=Path, default=DEFAULT_DATA_ROOT / "split_seed42.json")
    parser.add_argument("--baseline-run", type=Path, default=BASELINE_RUN)
    parser.add_argument("--p42-run", type=Path, default=P42_RUN)
    parser.add_argument("--baseline-report", type=Path, default=BASELINE_REPORT)
    parser.add_argument("--p42-report", type=Path, default=P42_REPORT)
    parser.add_argument("--cpu-threads", type=int, default=4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "train-margins"))
    add_input_arguments(parser)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = OUTPUT / ("smoke" if args.phase == "smoke" else f"calibration/shard-{args.shard}")
    manifest = load_manifest(args.manifest)
    reports, scores = historical_reports(args, manifest)
    with ExitStack() as stack:
        if args.phase == "smoke":
            smoke(args, manifest, reports, scores, stack)
        else:
            export_train(args, manifest, reports, stack)


if __name__ == "__main__":
    main()
