"""Measure candidate coverage of baseline ET errors on the fixed development splits."""
import argparse
import csv
import fcntl
import tempfile
from pathlib import Path

import numpy as np
import torch

from evaluate_brats2020 import sha256
from model_segmamba.et_refinement import candidate_inputs, candidate_mask, DEFAULT_MARGIN, DEFAULT_RADIUS
from train_brats2020 import (CachedVolumes, build_segmamba_model, check_cache, checkpoint_cache_dir,
                             configure_cpu_threads, load_manifest, make_inferer, write_json)


def setting(value):
    try:
        radius, margin = value.split(",")
        radius, margin = int(radius), float(margin)
        if radius < 0 or not 0 <= margin <= 1:
            raise ValueError
    except ValueError:
        raise argparse.ArgumentTypeError("Expected radius,margin with radius >= 0 and 0 <= margin <= 1")
    return radius, margin


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def ratios(row):
    for name, numerator, denominator in (
        ("candidate_fraction", "candidate_voxels", "volume_voxels"),
        ("window_candidate_fraction", "window_candidate_voxels", "window_voxels"),
        ("fn_coverage", "candidate_fn", "et_fn"),
        ("correct_non_et_fraction_inside_candidates", "candidate_correct_non_et", "candidate_voxels"),
    ):
        row[name] = row[numerator] / row[denominator] if row[denominator] else None


@torch.inference_mode()
def audit(args):
    if args.output_dir.exists():
        raise FileExistsError(f"Output already exists: {args.output_dir}")
    weight = args.run_dir / "best.pth"
    # Hash the same training snapshot that was loaded, even if a run later resumes.
    with (args.run_dir / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        checkpoint = torch.load(weight, map_location="cpu", weights_only=True)
        checkpoint_sha256 = sha256(weight)
    config = checkpoint["config"]
    if config.get("model_name") or any(config.get("modules", {}).values()) or config.get("loss") or config["smoke"]:
        raise ValueError("Expected a formal baseline SegMamba checkpoint")
    data_root = Path(config["data_root"])
    manifest = load_manifest(data_root / "split_seed42.json")
    if manifest["sha256"] != config["manifest_sha256"]:
        raise ValueError("Checkpoint/manifest mismatch")
    ids = manifest["splits"][args.split]
    if args.limit is not None:
        if not 1 <= args.limit <= len(ids):
            raise ValueError("--limit outside split size")
        indices = np.random.default_rng(42).choice(len(ids), args.limit, replace=False)
        ids = [ids[i] for i in sorted(indices)]
    cache = checkpoint_cache_dir(config["cache_dir"])
    meta = {k: check_cache(cache, manifest["cases"][k], data_root) for k in ids}
    volumes = CachedVolumes(cache, ids, meta)
    device = torch.device("cuda:0")
    gpu = torch.cuda.get_device_properties(device)
    torch.cuda.set_per_process_memory_fraction(min(1.0, config["allocator_gib"] * 2**30 / gpu.total_memory), device)
    model = build_segmamba_model(config)
    model.load_state_dict(checkpoint["model"], strict=True)
    epoch = checkpoint["epoch"]
    del checkpoint
    model.to(device).eval()
    inferer = make_inferer(config, device)
    settings = args.setting or [(1, 0.05), (DEFAULT_RADIUS, DEFAULT_MARGIN), (3, 0.30)]
    if len(set(settings)) != len(settings):
        raise ValueError("Duplicate candidate settings")

    rows = []
    for index, case in enumerate(ids, 1):
        image, label = volumes.read_volume(case)
        image = torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32))[None]
        # The deployed gate runs on each window. A voxel can be changed if any
        # overlapping window selects it. Positive Gaussian weights preserve this union.
        window_selected = torch.zeros(len(settings), device=device, dtype=torch.int64)
        window_voxels = 0

        def predict(window):
            nonlocal window_voxels
            logits = model(window)
            pred, gap = candidate_inputs(logits)
            masks = [candidate_mask(pred, gap, radius, margin) for radius, margin in settings]
            window_selected.add_(torch.stack([mask.sum() for mask in masks]))
            window_voxels += pred.numel()
            return torch.cat([logits, *(mask.to(logits.dtype) for mask in masks)], dim=1)

        with torch.autocast("cuda", dtype=torch.float16):
            output = inferer(image, predict)[0]
        if not torch.isfinite(output).all():
            raise ValueError(f"Nonfinite sliding-window result for {case}")
        pred_et = output[:4].argmax(0).numpy() == 3
        gt = label == 4
        false_negative = gt & ~pred_et
        true_negative = ~gt & ~pred_et
        for j, (radius, margin) in enumerate(settings):
            selected = output[4 + j].numpy() > 0
            row = dict(patient_id=case, radius=radius, margin=margin, volume_voxels=gt.size,
                       gt_et=int(gt.sum()), predicted_et=int(pred_et.sum()), et_fn=int(false_negative.sum()),
                       candidate_voxels=int(selected.sum()), candidate_fn=int((selected & false_negative).sum()),
                       candidate_correct_non_et=int((selected & true_negative).sum()),
                       window_candidate_voxels=int(window_selected[j]), window_voxels=window_voxels)
            ratios(row)
            rows.append(row)
        print(f"{args.split} {index}/{len(ids)} {case}", flush=True)
    curve = []
    for radius, margin in settings:
        subset = [r for r in rows if (r["radius"], r["margin"]) == (radius, margin)]
        totals = {k: sum(r[k] for r in subset) for k in (
            "volume_voxels", "gt_et", "predicted_et", "et_fn", "candidate_voxels", "candidate_fn",
            "candidate_correct_non_et", "window_candidate_voxels", "window_voxels")}
        ratios(totals)
        coverages = [r["fn_coverage"] for r in subset if r["fn_coverage"] is not None]
        curve.append(dict(radius=radius, margin=margin, patients=len(subset), patients_with_fn=len(coverages),
                          patient_mean_fn_coverage=float(np.mean(coverages)) if coverages else None, **totals))
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output_dir.parent) as temp:
        staged = Path(temp) / "audit"
        staged.mkdir()
        write_csv(staged / "per_patient.csv", rows)
        write_csv(staged / "curve.csv", curve)
        write_json(staged / "summary.json", dict(split=args.split, patient_ids=ids, subset_seed=42, epoch=epoch,
                   checkpoint=str(weight.resolve()), sha256=checkpoint_sha256, manifest_sha256=manifest["sha256"],
                   candidate_geometry="per-window Chebyshev radius in voxels; union on native volume",
                   curve=curve))
        staged.rename(args.output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("results/brats2020/segmamba-baseline"))
    parser.add_argument("--split", choices=("train", "val"), default="train")
    parser.add_argument("--limit", type=int, help="Fixed seed-42 sample without replacement; default all cases")
    parser.add_argument("--setting", action="append", type=setting, metavar="RADIUS,MARGIN")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    with configure_cpu_threads(4):
        audit(args)
