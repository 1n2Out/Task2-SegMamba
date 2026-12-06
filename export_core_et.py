"""Export frozen BraTS2020 baseline predictions and ET features after sliding-window fusion."""
import argparse
import tempfile
from pathlib import Path

import numpy as np
import torch

from evaluate_brats2020 import PROJECT, sha256
from fit_core_et import BASELINE_SHA
from brats2020.data import check_cache, load_manifest, open_case, write_json
from model_segmamba.experiment import build_segmamba_model
from train_brats2020 import checkpoint_cache_dir, configure_cpu_threads, make_inferer

BASELINE_DIR = PROJECT / "results/brats2020/segmamba-baseline"


def load_frozen_baseline(run_dir, device):
    path = run_dir / "best.pth"
    if sha256(path) != BASELINE_SHA:
        raise ValueError("Expected the registered epoch-100 original BraTS2020 baseline checkpoint")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if checkpoint["epoch"] != 100 or config["smoke"]:
        raise ValueError("Invalid baseline metadata")
    gpu = torch.cuda.get_device_properties(device)
    torch.cuda.set_per_process_memory_fraction(min(1., config["allocator_gib"] * 2**30 / gpu.total_memory), device)
    model = build_segmamba_model(config)
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.requires_grad_(False).eval().to(device), config


def core_features(logits, image):
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite fused logits")
    baseline = logits.argmax(dim=1)[0].to(torch.uint8).numpy()
    baseline[baseline == 3] = 4
    core = np.flatnonzero((baseline == 1) | (baseline == 4)).astype(np.int32)
    coordinates = np.unravel_index(core, baseline.shape)
    scores = logits[0].numpy()
    m = scores[(3,) + coordinates].astype(np.float32) - scores[(1,) + coordinates].astype(np.float32)
    x = image[0, 1].numpy()[coordinates].astype(np.float32)
    return dict(baseline=baseline, core_index=core, m=m, x=x)


@torch.inference_mode()
def predict_core_case(model, image, inferer):
    with torch.autocast("cuda", dtype=torch.float16):
        logits = inferer(image, model)
    return core_features(logits, image)


def image_tensor(cached):
    return torch.from_numpy(np.ascontiguousarray(np.moveaxis(cached, 1, 0), dtype=np.float32))[None]


def export(args):
    device = torch.device(args.device)
    if device.type != "cuda" or args.cpu_threads < 1:
        raise ValueError("The frozen Mamba pipeline requires CUDA and positive CPU thread count")
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(output)
    model, config = load_frozen_baseline(args.run_dir, device)
    root = Path(config["data_root"])
    manifest_path = root / "split_seed42.json"
    manifest = load_manifest(manifest_path)
    if manifest["sha256"] != config["manifest_sha256"]:
        raise ValueError("Checkpoint/manifest mismatch")
    cache = checkpoint_cache_dir(config["cache_dir"])
    ids = manifest["splits"][args.split]
    if args.limit is not None and not 1 <= args.limit <= len(ids):
        raise ValueError("Limit outside selected cohort")
    selected = ids[:args.limit]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".core-et-") as stage:
        staging = Path(stage) / "export"
        (staging / "cases").mkdir(parents=True)
        inferer = make_inferer(config, device)
        for i, case in enumerate(selected, 1):
            check_cache(cache, manifest["cases"][case], root)
            raw, truth = open_case(cache, case)
            features = predict_core_case(model, image_tensor(raw), inferer)
            features["y"] = (truth.ravel()[features["core_index"]] == 4).astype(np.uint8)
            np.savez_compressed(staging / "cases" / (case + ".npz"), **features)
            print(f"{args.split} {i}/{len(selected)} {case}", flush=True)
        write_json(staging / "export.json", dict(schema_version=1, split=args.split, case_ids=selected,
                   partial=len(selected) != len(ids), manifest_sha256=manifest["sha256"],
                   manifest_path=str(manifest_path), checkpoint_sha256=BASELINE_SHA, epoch=100,
                   cache_dir=str(cache), data_root=str(root), torch=str(torch.__version__),
                   gpu=torch.cuda.get_device_name(device)))
        staging.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=BASELINE_DIR)
    parser.add_argument("--split", choices=("train", "val"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    with configure_cpu_threads(args.cpu_threads):
        export(args)
