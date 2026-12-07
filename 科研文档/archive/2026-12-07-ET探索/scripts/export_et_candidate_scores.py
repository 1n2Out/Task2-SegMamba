"""Recover fused logits on the registered 2 mm TRAIN candidates of the frozen baseline."""
import argparse
import csv
import fcntl
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
from scipy.ndimage import distance_transform_edt

from audit_et_reachability import BASELINE_SHA, PROJECT, sha256, validate_source

sys.path.insert(0, str(PROJECT.parent / "common"))
from brats2020.data import check_cache, load_manifest, open_case, write_json

STAGE1_SHA = "6e31ae8d501a05dea09fe3c5628f1c51088e99ca1f414326b7f64abfbb0ef664"
REGISTRATION_FILES = {
    "patients.csv": "37bca036cf4b8b09efe3d48029dcab9ec7ecf7ba2a67fb8be328cecae19d5a6a",
    "opportunities.csv": "0559295bacd695fa2418c225cb5b3506d5bb8f4f001f420b3910ed82b661b8da",
    "attribution.csv": "87405de83ce53228ea7dbd48b5ed5f9a55acc730159077441258342f950c12a2",
    "attribution_summary.csv": "f155d3a9389adb32913406a02c8762b522dbfc3ba7cb0c9ce1c8a56817dc9439",
    "summary.json": STAGE1_SHA,
}
RADIUS_MM = 2.0


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def read_stage1(directory):
    for name, fingerprint in REGISTRATION_FILES.items():
        if sha256(directory / name) != fingerprint:
            raise ValueError(f"Stage 1 artifact differs from preregistration: {name}")
    stage1 = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    source_path = Path(stage1["source_export"])
    if sha256(source_path) != stage1["source_export_sha256"]:
        raise ValueError("Stage 1 baseline export metadata changed")
    source = json.loads(source_path.read_text(encoding="utf-8"))
    manifest = load_manifest(source["manifest_path"])
    validate_source(source, manifest, False)
    ids = source["case_ids"]
    patients = {row["patient_id"]: row for row in read_rows(directory / "patients.csv")}
    primary = {row["patient_id"]: row for row in read_rows(directory / "opportunities.csv")
               if row["radius_mm"] == "2"}
    inputs = {row["patient_id"]: row for row in stage1["input_files"]}
    if any(list(rows) != ids for rows in (patients, primary, inputs)):
        raise ValueError("Stage 1 patients, candidates, and inputs must match the ordered train cohort")
    return source_path, source, manifest, patients, primary, inputs


def original_case(source_path, source, case, provenance):
    package = source_path.parent / "cases" / f"{case}.npz"
    if sha256(package) != provenance["export_sha256"]:
        raise ValueError(f"Original prediction changed: {case}")
    image, target = open_case(source["cache_dir"], case)
    with np.load(package, allow_pickle=False) as stream:
        baseline = stream["baseline"]
        if (baseline.dtype != np.uint8 or baseline.shape != target.shape
                or not np.array_equal(stream["y"], target.ravel()[stream["core_index"]] == 4)):
            raise ValueError(f"Original prediction or truth is misaligned: {case}")
    return image, target, baseline


def candidate_indices(baseline, spacing_xyz):
    """Return sorted C-order indices into a ZXY volume and center distances in mm."""
    spacing = np.asarray(spacing_xyz, dtype=float)[[2, 0, 1]]
    predicted_et = baseline == 4
    coordinates = np.nonzero(predicted_et)
    if not coordinates[0].size:
        return np.empty(0, np.int32), np.empty(0, np.float64)
    padding = np.ceil(RADIUS_MM / spacing).astype(int)
    starts = tuple(max(0, int(axis.min()) - pad) for axis, pad in zip(coordinates, padding))
    ends = tuple(min(n, int(axis.max()) + pad + 1)
                 for axis, pad, n in zip(coordinates, padding, baseline.shape))
    roi = tuple(slice(start, end) for start, end in zip(starts, ends))
    outside_et = ~predicted_et[roi]
    distance = distance_transform_edt(outside_et, sampling=spacing)
    nearby = np.nonzero(outside_et & (distance <= RADIUS_MM))
    full_coordinates = tuple(axis + start for axis, start in zip(nearby, starts))
    index = np.ravel_multi_index(full_coordinates, baseline.shape).astype(np.int32)
    return index, distance[nearby]


def fused_scores(model, inferer, raw, baseline, index):
    import torch
    from export_core_et import image_tensor

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        logits = inferer(image_tensor(raw), model)
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite fused logits")
    labels = logits.argmax(dim=1)[0].to(torch.uint8).numpy()
    labels[labels == 3] = 4
    candidates = logits[0].numpy().reshape(4, -1)[:, index].astype(np.float32)
    margin = candidates[3] - candidates[:3].max(axis=0)
    return margin, int(np.count_nonzero(labels != baseline)), int(np.count_nonzero(margin > 0))


def export(args):
    import torch
    from export_core_et import load_frozen_baseline
    from train_brats2020 import checkpoint_cache_dir, make_inferer

    started = time.perf_counter()
    device = torch.device("cuda:0")
    source_path, source, manifest, _, primary, inputs = read_stage1(args.stage1)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    export_path = output / "export.json"
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if export_path.exists():
            raise FileExistsError(export_path)
        metadata = dict(
            schema_version=1, split="train", case_ids=source["case_ids"], epoch=100, radius_mm=RADIUS_MM,
            checkpoint_sha256=BASELINE_SHA, manifest_sha256=manifest["sha256"],
            stage1_sha256=STAGE1_SHA, original_export_sha256=sha256(source_path),
            registration_sha256=sha256(args.registration), export_script_sha256=sha256(__file__),
            gpu=torch.cuda.get_device_name(device), torch=str(torch.__version__), host=platform.node(),
        )
        snapshot = output / "preregistered.md"
        progress = output / "in_progress.json"
        if progress.exists():
            if json.loads(progress.read_text(encoding="utf-8")) != metadata:
                raise ValueError("Existing partial score export uses different provenance")
            if sha256(snapshot) != metadata["registration_sha256"]:
                raise ValueError("Existing preregistration snapshot differs")
        else:
            if (output / "cases").exists():
                raise ValueError("Found score packages without run provenance")
            snapshot.write_bytes(args.registration.read_bytes())
            write_json(progress, metadata)
        cases_dir = output / "cases"
        cases_dir.mkdir(exist_ok=True)
        model, config = load_frozen_baseline(args.run_dir, device)
        if (config["manifest_sha256"] != source["manifest_sha256"]
                or Path(config["data_root"]).resolve() != Path(source["data_root"]).resolve()
                or checkpoint_cache_dir(config["cache_dir"]).resolve() != Path(source["cache_dir"]).resolve()
                or tuple(config["patch_size"]) != (128, 128, 128)):
            raise ValueError("Frozen inference configuration differs from stage 1")
        inferer = make_inferer(config, device)
        output_cases = {}
        for i, case in enumerate(source["case_ids"], 1):
            package = cases_dir / f"{case}.npz"
            if not package.exists():
                cache = check_cache(source["cache_dir"], manifest["cases"][case], source["data_root"])
                if cache["spacing_xyz_mm"] != inputs[case]["spacing_xyz_mm"]:
                    raise ValueError(f"Cached geometry changed: {case}")
                image, target, baseline = original_case(source_path, source, case, inputs[case])
                index, distance = candidate_indices(baseline, cache["spacing_xyz_mm"])
                expected = primary[case]
                if (len(index) != int(expected["candidate_voxels"])
                        or np.count_nonzero(target.ravel()[index] == 4) != int(expected["candidate_true_et"])):
                    raise ValueError(f"2 mm candidates differ from stage 1: {case}")
                margin, disagreements, positive_margin = fused_scores(model, inferer, image, baseline, index)
                temporary = cases_dir / f".{case}.tmp.npz"
                np.savez_compressed(temporary, index=index, margin=margin, distance_mm=distance,
                                    argmax_disagreements=disagreements, positive_margins=positive_margin)
                temporary.replace(package)
                print(f"train {i}/259 {case} | {len(index)} candidates | {disagreements} argmax differences",
                      flush=True)
            with np.load(package, allow_pickle=False) as stream:
                output_cases[case] = dict(sha256=sha256(package),
                                          argmax_disagreements=int(stream["argmax_disagreements"]),
                                          positive_margins=int(stream["positive_margins"]))
        metadata.update(partial=False, cases=output_cases, elapsed_seconds=time.perf_counter() - started)
        write_json(export_path, metadata)
    print(f"Saved {export_path}", flush=True)


if __name__ == "__main__":
    from export_core_et import BASELINE_DIR
    from train_brats2020 import configure_cpu_threads

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage1", type=Path, required=True)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, default=BASELINE_DIR)
    parser.add_argument("--output-dir", type=Path, required=True)
    with configure_cpu_threads(4):
        export(parser.parse_args())
