"""Train SegMamba on the workspace's fixed BraTS 2020 split."""

import argparse
import csv
import fcntl
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader, Dataset

from light_training.augment.train_augment import get_train_transforms
from light_training.dataloading.base_data_loader import DataLoaderMultiProcess
from light_training.early_stopping import EarlyStopping
from light_training.loss.absent_region import absent_region_loss
from light_training.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor
from light_training.utils.lr_scheduler import PolyLRScheduler
from monai.inferers import SlidingWindowInferer
from model_segmamba.et_refinement import DEFAULT_MARGIN, DEFAULT_RADIUS


PROJECT = Path(__file__).resolve().parent
LEGACY_CACHE_DIR = PROJECT.parent / "Seg/VM-UNet-main/data/brats2020/cache"
EARLY_STOPPING_DEFAULTS = {"enabled": True, "patience": 5, "min_delta": 1e-4}
DEFAULT_CPU_THREADS = 4
MODULE_DEFAULTS = {
    "shallow_modality_fusion": False,
    "region_dice": False,
    "et_local_refinement": False,
    "et_dense_refinement": False,
    "lightweight_decoder2": False,
}
sys.path.insert(0, str(PROJECT.parent / "common"))
from brats2020 import data as brats2020_data
from brats2020.data import DEFAULT_CACHE_DIR, DEFAULT_DATA_ROOT, check_cache, load_manifest, open_case, save_prediction, write_json
from brats2020.metrics import METRICS, REGIONS, evaluate_regions, summarize, summarize_et


def normalize_modules(modules):
    if not isinstance(modules, dict):
        raise ValueError("SegMamba modules must be a JSON object")
    for name, enabled in modules.items():
        if name not in MODULE_DEFAULTS:
            raise ValueError(f"Unknown SegMamba module: {name}")
        if not isinstance(enabled, bool):
            raise ValueError(f"SegMamba module {name} must be true or false")
    if modules.get("et_local_refinement") and modules.get("et_dense_refinement"):
        raise ValueError("Select either local refinement or its dense control")
    return {**MODULE_DEFAULTS, **modules}


def normalize_experiment(experiment):
    if not isinstance(experiment, dict) or "modules" not in experiment or experiment.keys() - {"modules", "loss", "refinement"}:
        raise ValueError("Expected modules with optional loss and refinement settings")
    settings = {"modules": normalize_modules(experiment["modules"])}
    local = settings["modules"]["et_local_refinement"]
    if "refinement" in experiment and not local:
        raise ValueError("refinement parameters require et_local_refinement")
    if local:
        params = experiment.get("refinement", {})
        if not isinstance(params, dict) or params.keys() - {"radius", "margin"}:
            raise ValueError("refinement accepts radius and margin")
        radius, margin = params.get("radius", DEFAULT_RADIUS), params.get("margin", DEFAULT_MARGIN)
        if type(radius) is not int or radius < 0:
            raise ValueError("refinement radius must be a nonnegative integer")
        if type(margin) not in (int, float) or not 0 <= margin <= 1:
            raise ValueError("refinement margin must be a probability difference in [0, 1]")
        settings["refinement"] = {"radius": radius, "margin": margin}
    if "loss" in experiment:
        loss = experiment["loss"]
        if not isinstance(loss, dict) or loss.keys() != {"absent_region"}:
            raise ValueError("The loss object must contain absent_region")
        region = loss["absent_region"]
        if not isinstance(region, dict) or region.keys() != {"labels", "channels", "weight", "topk_fraction"}:
            raise ValueError("absent_region requires labels, channels, weight and topk_fraction")
        if not region["labels"] or not region["channels"]:
            raise ValueError("absent_region labels and channels must be nonempty")
        if not math.isfinite(region["weight"]) or region["weight"] <= 0 or not 0 < region["topk_fraction"] <= 1:
            raise ValueError("absent_region requires weight > 0 and 0 < topk_fraction <= 1")
        settings["loss"] = loss
    return settings


def build_segmamba_model(config):
    from model_segmamba.segmamba import SegMamba

    modules = normalize_modules(config.get("modules", {}))
    return SegMamba(
        in_chans=4,
        out_chans=4,
        shallow_modality_fusion=modules["shallow_modality_fusion"],
        et_local_refinement=modules["et_local_refinement"],
        et_dense_refinement=modules["et_dense_refinement"],
        lightweight_decoder2=modules["lightweight_decoder2"],
        **config.get("refinement", {}),
    )


def region_dice_loss(logits, target):
    """Average soft Dice loss over present WT, TC and ET regions within each patch."""
    # TrainingBatches remaps raw ET label 4 to softmax channel 3.
    probs = logits.softmax(dim=1, dtype=torch.float32)
    core = probs[:, 1] + probs[:, 3]
    region_probs = torch.stack((core + probs[:, 2], core, probs[:, 3]), dim=1)
    region_masks = torch.stack((target != 0, (target == 1) | (target == 3), target == 3), dim=1)
    spatial_axes = tuple(range(2, region_probs.ndim))
    target_mass = region_masks.sum(dim=spatial_axes, dtype=torch.float32)
    intersection = (region_probs * region_masks).sum(dim=spatial_axes)
    total_mass = region_probs.sum(dim=spatial_axes) + target_mass
    dice = (2 * intersection + 1e-5) / (total_mass + 1e-5)
    present = target_mass > 0
    patch_loss = ((1 - dice) * present).sum(dim=1) / present.sum(dim=1).clamp_min(1)
    return patch_loss.mean()


class CachedVolumes:
    def __init__(self, cache_dir, case_ids, metadata):
        self.cache_dir = cache_dir
        self.case_ids = case_ids
        self.metadata = metadata
        self.foreground_locations = {}

    def __len__(self):
        return len(self.case_ids)

    def read_volume(self, case_id):
        image, label = open_case(self.cache_dir, case_id)
        return np.moveaxis(image, 1, 0), label  # C,Z,X,Y and Z,X,Y

    def __getitem__(self, index):
        case_id = self.case_ids[index]
        image, label = self.read_volume(case_id)
        label = label[None]
        if case_id not in self.foreground_locations:
            self.foreground_locations[case_id] = DefaultPreprocessor._sample_foreground_locations(label, [1, 2, 4])
        return {
            "data": image,
            "seg": label,
            "properties": {"class_locations": self.foreground_locations[case_id]},
        }


class TrainingBatches(Dataset):
    def __init__(self, volumes, config):
        self.seed = config["seed"]
        self.total_steps = config["epochs"] * config["steps_per_epoch"]
        self.et_absent = None
        case_probabilities = None
        probability = config.get("et_absent_probability")
        if probability is not None:
            self.et_absent = np.array([
                volumes.metadata[case_id]["label_voxel_counts"].get("4", 0) == 0
                for case_id in volumes.case_ids
            ])
            case_probabilities = np.zeros(len(volumes), dtype=float)
            for group, mass in ((self.et_absent, probability), (~self.et_absent, 1 - probability)):
                count = np.count_nonzero(group)
                if count:
                    case_probabilities[group] = mass / count
                elif mass:
                    raise ValueError("Cannot assign sampling probability to an empty ET case group")
        self.region_absent = None
        absent_region = config.get("loss", {}).get("absent_region")
        if absent_region is not None:
            self.region_absent = np.array([
                all(volumes.metadata[case_id]["label_voxel_counts"].get(str(label), 0) == 0
                    for label in absent_region["labels"])
                for case_id in volumes.case_ids
            ])
        self.sampler = DataLoaderMultiProcess(
            volumes,
            patch_size=config["patch_size"],
            batch_size=config["batch_size"],
            oversample_foreground_percent=config["foreground_probability"],
            probabilistic_oversampling=True,
            case_probabilities=case_probabilities,
        )
        self.augment = get_train_transforms(config["patch_size"], mirror_axes=(0, 1, 2))

    def __len__(self):
        return self.total_steps

    def __getitem__(self, step):
        # Derive the crop and augmentation seed from the absolute optimizer step.
        # Prefetched batches can then be regenerated after an epoch-level resume.
        seed = (self.seed + step) % (2 ** 32)
        random.seed(seed)
        np.random.seed(seed)
        sampled = next(self.sampler)
        batch = self.augment(**sampled)
        target = batch["seg"][:, 0].to(torch.uint8)
        target[target == 4] = 3
        result = (batch["data"], target)
        if self.et_absent is not None:
            result += (int(self.et_absent[sampled["keys"]].sum()),)
        if self.region_absent is not None:
            result += (self.region_absent[sampled["keys"]],)
        return result


def make_inferer(config, device):
    return SlidingWindowInferer(
        roi_size=config["patch_size"], sw_batch_size=1, overlap=0.5, mode="gaussian",
        sw_device=device, device="cpu", cache_roi_weight_map=True,
    )


def configure_cpu_threads(threads):
    # Spawned data workers do case-level work in parallel, each with a single math thread.
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[variable] = "1"
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    return threadpool_limits(limits=threads, user_api="blas")


def predict_volume(model, image, inferer):
    with torch.autocast("cuda", dtype=torch.float16):
        logits = inferer(image, model)
    if not torch.isfinite(logits).all().item():
        raise RuntimeError("Nonfinite sliding-window logits")
    prediction = logits.argmax(dim=1)[0].to(torch.uint8).numpy()
    prediction[prediction == 3] = 4
    return np.moveaxis(prediction, 0, -1)


@torch.inference_mode()
def validate(model, volumes, inferer, config, epoch_dir, report_metadata=None):
    model.eval()
    rows, timings = [], []
    benchmark = report_metadata is not None
    for index, case_id in enumerate(volumes.case_ids, 1):
        data, label = volumes.read_volume(case_id)
        image = torch.from_numpy(np.ascontiguousarray(data, dtype=np.float32))[None]
        if benchmark and index == 1:
            predict_volume(model, image, inferer)
            torch.cuda.synchronize(inferer.sw_device)
            torch.cuda.reset_peak_memory_stats(inferer.sw_device)
        if benchmark:
            torch.cuda.synchronize(inferer.sw_device)
            started = time.perf_counter()
        prediction_xyz = predict_volume(model, image, inferer)
        if benchmark:
            torch.cuda.synchronize(inferer.sw_device)
            timings.append(time.perf_counter() - started)
        metadata = volumes.metadata[case_id]
        label_xyz = np.moveaxis(label, 0, -1)
        scores = evaluate_regions(prediction_xyz, label_xyz, metadata["spacing_xyz_mm"])
        scores["ET"]["target_voxels"] = int(np.count_nonzero(label_xyz == 4))
        scores["ET"]["prediction_voxels"] = int(np.count_nonzero(prediction_xyz == 4))
        rows.append(scores)

        if benchmark:
            print(f"{report_metadata['split']} {index}/{len(volumes)} | {case_id} | {timings[-1]:.3f} s", flush=True)

        if config["save_val_predictions"]:
            folder = epoch_dir / "predictions"
            temporary = folder / f".{case_id}.nii.gz"
            save_prediction(prediction_xyz, metadata, temporary)
            temporary.replace(folder / f"{case_id}.nii.gz")

    summary = summarize(rows)
    for metric, key in (("dice", "mean_dice"), ("hd95_mm", "mean_hd95_mm")):
        summary[key + "_std_patients"] = float(np.std([np.mean([row[r][metric] for r in REGIONS]) for row in rows]))
    summary["et_subgroups"] = summarize_et([row["ET"] for row in rows])
    if benchmark:
        q25, q75 = np.percentile(timings, [25, 75])
        gpu = torch.cuda.get_device_properties(inferer.sw_device)
        summary.update(report_metadata)
        summary["efficiency"] = {
            "parameters": sum(p.numel() for p in model.parameters()),
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "state_dict_bytes": sum(t.numel() * t.element_size() for t in model.state_dict().values()),
            "peak_inference_allocated_gib": torch.cuda.max_memory_allocated(inferer.sw_device) / 2**30,
            "peak_inference_reserved_gib": torch.cuda.max_memory_reserved(inferer.sw_device) / 2**30,
            "seconds_per_patient": {"median": float(np.median(timings)), "mean": float(np.mean(timings)),
                                    "q25": float(q25), "q75": float(q75)},
            "protocol": {"gpu": gpu.name, "gpu_total_bytes": gpu.total_memory,
                         "torch": torch.__version__, "cuda": torch.version.cuda, "precision": "FP16 AMP",
                         "cpu_threads": torch.get_num_threads(),
                         "roi_size": list(inferer.roi_size), "window_batch_size": inferer.sw_batch_size,
                         "overlap": inferer.overlap, "blend_mode": inferer.mode.value,
                         "output_device": "cpu", "warmup_volumes": 1, "tta": False,
                         "timing_scope": "in-memory volume to label map; includes transfers, sliding and argmax; excludes disk I/O and scoring"},
        }

    columns = [(region, metric) for metric in METRICS for region in REGIONS]
    columns += [("ET", name) for name in ("target_voxels", "prediction_voxels")]
    epoch_dir.mkdir(parents=True, exist_ok=True)
    with (epoch_dir / "per_patient.csv.tmp").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["patient_id"] + [f"{region}_{metric}" for region, metric in columns]
                        + (["inference_seconds"] if benchmark else []))
        for index, (case_id, row) in enumerate(zip(volumes.case_ids, rows)):
            writer.writerow([case_id] + [row[region][metric] for region, metric in columns]
                            + ([timings[index]] if benchmark else []))
    (epoch_dir / "per_patient.csv.tmp").replace(epoch_dir / "per_patient.csv")
    write_json(epoch_dir / "summary.json", summary)
    return summary


def save_checkpoint(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def checkpoint_cache_dir(path):
    path = Path(path)
    return DEFAULT_CACHE_DIR if path == LEGACY_CACHE_DIR else path


def check_resume_config(recorded, config):
    # A run created before early stopping keeps the original fixed-epoch policy.
    recorded = {"early_stopping": {**EARLY_STOPPING_DEFAULTS, "enabled": False}, **recorded}
    recorded["cache_dir"] = str(checkpoint_cache_dir(recorded["cache_dir"]))
    if "modules" in config:
        recorded["modules"] = normalize_modules(recorded.get("modules", {}))
    if recorded != config:
        raise ValueError("The recorded configuration differs from this run")


def train(args, config, train_volumes, val_volumes, run_dir, model_factory=build_segmamba_model):
    early_stopping = EarlyStopping(**config["early_stopping"])
    first_epoch, best_dice = 1, float("-inf")
    latest = run_dir / "latest.pth"
    run_metadata = run_dir / "run.json"
    checkpoint = None
    if args.resume and latest.exists():
        checkpoint = torch.load(latest, map_location="cpu")
        check_resume_config(checkpoint["config"], config)
        first_epoch, best_dice = checkpoint["epoch"] + 1, checkpoint["best_dice"]
        if "early_stopping" in checkpoint:
            early_stopping.load_state_dict(checkpoint["early_stopping"])
        if early_stopping.stopped:
            print(f"Checkpoint already early-stopped at epoch {checkpoint['epoch']}", flush=True)
            return
    elif args.resume:
        check_resume_config(json.loads(run_metadata.read_text(encoding="utf-8"))["config"], config)
        print("No epoch checkpoint found; restarting this run from epoch 1", flush=True)

    last_epoch = args.stop_after_epoch or config["epochs"]
    if first_epoch > last_epoch:
        print(f"Checkpoint already completed epoch {first_epoch - 1}", flush=True)
        return

    device = torch.device("cuda:0")
    if not torch.cuda.is_available():
        raise RuntimeError("SegMamba CUDA is unavailable in this process")
    gpu = torch.cuda.get_device_properties(device)
    torch.cuda.set_per_process_memory_fraction(min(1.0, config["allocator_gib"] * 1024 ** 3 / gpu.total_memory), device)
    torch.manual_seed(config["seed"])

    model = model_factory(config).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"],
                                momentum=0.99, nesterov=True)
    steps_per_epoch = config["steps_per_epoch"]
    scheduler = PolyLRScheduler(optimizer, config["learning_rate"], config["epochs"] * steps_per_epoch)
    scaler = torch.cuda.amp.GradScaler()
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        torch.set_rng_state(checkpoint["torch_rng"])
        torch.cuda.set_rng_state(checkpoint["cuda_rng"], device)
        del checkpoint
    if not args.resume:
        write_json(run_metadata, {"config": config, "gpu": gpu.name, "torch": torch.__version__, "cuda": torch.version.cuda})

    batches = TrainingBatches(train_volumes, config)
    loader = DataLoader(
        batches,
        batch_size=None,
        sampler=range((first_epoch - 1) * steps_per_epoch, last_epoch * steps_per_epoch),
        num_workers=args.workers,
        pin_memory=True,
        generator=torch.Generator().manual_seed(config["seed"]),
        **({"multiprocessing_context": "spawn", "prefetch_factor": 1} if args.workers else {}),
    )
    inferer = make_inferer(config, device)
    print(f"{gpu.name} | train={len(train_volumes)} val={len(val_volumes)} | epochs {first_epoch}–{last_epoch}/{config['epochs']}", flush=True)
    batch_iterator = iter(loader)
    use_region_dice = config.get("modules", {}).get("region_dice", False)
    absent_config = config.get("loss", {}).get("absent_region")
    for epoch in range(first_epoch, last_epoch + 1):
        model.train()
        started = time.perf_counter()
        loss_sum, updates = 0.0, 0
        et_absent_draws = 0
        for step in range(1, steps_per_epoch + 1):
            batch = next(batch_iterator)
            image, target = batch[:2]
            if batches.et_absent is not None:
                et_absent_draws += batch[2]
            image = image.to(device, non_blocking=True)
            target = target.to(device, dtype=torch.long, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(image)
                loss = F.cross_entropy(logits, target)
                if use_region_dice:
                    loss = loss + region_dice_loss(logits, target)
                if absent_config is not None:
                    loss = loss + absent_config["weight"] * absent_region_loss(
                        logits, batch[-1], absent_config["channels"], absent_config["topk_fraction"])
            value = float(loss.detach())
            if not np.isfinite(value):
                raise RuntimeError(f"Nonfinite loss at epoch {epoch}, step {step}")
            scale = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 12)
            scaler.step(optimizer)
            scaler.update()
            updates += scaler.get_scale() >= scale
            scheduler.step()
            loss_sum += value
            if step == 1 or step % 25 == 0:
                print(f"epoch {epoch}/{config['epochs']} step {step}/{steps_per_epoch} loss={value:.5f}", flush=True)
        if not updates:
            raise RuntimeError(f"All optimizer steps were skipped in epoch {epoch}")

        epoch_data = {"epoch": epoch, "train_loss": loss_sum / steps_per_epoch, "optimizer_updates": updates,
                      "seconds": time.perf_counter() - started, "lr": optimizer.param_groups[0]["lr"],
                      "validation_seconds": 0.0}
        if batches.et_absent is not None:
            epoch_data["case_draws"] = {"et_absent": et_absent_draws,
                                        "et_present": steps_per_epoch * config["batch_size"] - et_absent_draws}
        improved = False
        if epoch == 1 or epoch % config["val_interval"] == 0:
            epoch_dir = run_dir / "validation" / f"epoch_{epoch:03d}"
            validation_started = time.perf_counter()
            mean_dice = validate(model, val_volumes, inferer, config, epoch_dir)["mean_dice"]
            epoch_data["validation_seconds"] = time.perf_counter() - validation_started
            epoch_data["val_mean_dice"] = mean_dice
            early_stopping.update(mean_dice)
            if mean_dice > best_dice:
                improved = True
                best_dice = mean_dice

        epoch_data["early_stopping"] = early_stopping.state_dict()
        state = {"config": config, "epoch": epoch, "best_dice": best_dice, "model": model.state_dict(),
                 "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                 "early_stopping": epoch_data["early_stopping"],
                 "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(device)}
        if improved:
            save_checkpoint(run_dir / "best.pth", state)
        save_checkpoint(latest, state)
        epoch_data["epoch_wall_seconds"] = time.perf_counter() - started
        write_json(run_dir / "history" / f"epoch_{epoch:03d}.json", epoch_data)
        print(json.dumps(epoch_data), flush=True)
        if early_stopping.stopped:
            print(f"Early stopping at epoch {epoch}: {early_stopping.bad_validations} validation checks "
                  f"without a sufficient Mean Dice improvement. Best Mean Dice: {best_dice:.6f}", flush=True)
            break

    print(f"Peak PyTorch reserved memory: {torch.cuda.max_memory_reserved(device) / 1024 ** 3:.2f} GiB", flush=True)


def early_stopping_settings(args, recorded):
    settings = EARLY_STOPPING_DEFAULTS.copy()
    if recorded is not None:
        settings.update(recorded.get("early_stopping", {"enabled": False}))
    for name, value in (("enabled", args.early_stopping), ("patience", args.patience), ("min_delta", args.min_delta)):
        if value is not None:
            settings[name] = value
    EarlyStopping(**settings)  # Fail before launching a worker on invalid settings.
    return settings


def start_background(run_dir, lock, experiment):
    log_path = run_dir / "train.log"
    fd = lock.fileno()
    command = [sys.executable, "-u", str(Path(sys.argv[0]).resolve())]
    command.extend(arg for arg in sys.argv[1:] if arg != "--background")
    command.extend(("--background-lock-fd", str(fd)))
    if experiment is not None:
        command.extend(("--background-config", json.dumps(experiment)))
    # The child inherits the same flock, preventing concurrent starts before it initializes.
    with log_path.open("ab") as stream:
        process = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
            start_new_session=True, pass_fds=(fd,),
        )
    print(f"Started background training PID {process.pid}\nLog: {log_path}\nPID file: {run_dir / 'train.pid'}", flush=True)


def run_training(args, config, data_root, cache_dir, manifest, run_dir, model_factory=build_segmamba_model,
                 *, dataset_name=brats2020_data.DATASET_NAME):
    print(f"{dataset_name} cache: {cache_dir}", flush=True)
    train_ids = manifest["splits"]["train"]
    val_ids = manifest["splits"]["val"][:1] if args.smoke else manifest["splits"]["val"]
    metadata = {case_id: check_cache(cache_dir, manifest["cases"][case_id], data_root) for case_id in train_ids + val_ids}
    train_volumes = CachedVolumes(cache_dir, train_ids, metadata)
    val_volumes = CachedVolumes(cache_dir, val_ids, metadata)
    train(args, config, train_volumes, val_volumes, run_dir, model_factory)


def main(
    argv=None, *, model_factory=build_segmamba_model, model_name=None, results_dir=PROJECT / "results/brats2020",
    max_cpu_threads=None, max_workers=None, data=brats2020_data,
):
    description = f"Train {model_name or 'SegMamba'} on the fixed {data.DATASET_NAME} split."
    parser = argparse.ArgumentParser(description=description, allow_abbrev=False)
    parser.add_argument("--data-root", type=Path, default=data.DEFAULT_DATA_ROOT)
    parser.add_argument("--manifest", type=Path, help="Defaults to split_seed42.json under the data root")
    parser.add_argument("--cache-dir", type=Path, default=data.DEFAULT_CACHE_DIR)
    parser.add_argument("--run-dir", type=Path)
    if model_name is None:
        parser.add_argument("--config", type=Path, help="JSON file with SegMamba experiment settings")
        parser.add_argument("--background-config", help=argparse.SUPPRESS)
    parser.add_argument("--et-absent-probability", type=float, metavar="P",
                        help="Probability of drawing a training patient with no annotated ET (default: uniform patients)")
    parser.add_argument("--workers", type=int, default=4 if max_workers is None else max_workers,
                        choices=None if max_workers is None else range(max_workers + 1))
    parser.add_argument("--cpu-threads", type=int,
                        default=DEFAULT_CPU_THREADS if max_cpu_threads is None else max_cpu_threads,
                        choices=None if max_cpu_threads is None else range(1, max_cpu_threads + 1),
                        help="CPU math threads in the training and validation process (default: %(default)s)")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after-epoch", type=int, help="Pause at an epoch boundary without changing the LR schedule")
    parser.add_argument("--smoke", action="store_true", help="Use two short epochs and one entire validation patient")
    parser.add_argument("--save-val-predictions", action="store_true")
    parser.add_argument("--background", action="store_true", help="Detach and append output to train.log in the run directory")
    parser.add_argument("--background-lock-fd", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--no-early-stopping", dest="early_stopping", action="store_false", default=None,
                        help="Run the full epoch budget for a new run")
    parser.add_argument("--patience", type=int, help="Validation checks without sufficient improvement, default 5")
    parser.add_argument("--min-delta", type=float, help="Minimum meaningful Mean Dice increase, default 0.0001")
    args = parser.parse_args(argv)
    if args.et_absent_probability is not None and not 0 <= args.et_absent_probability <= 1:
        parser.error("--et-absent-probability must be between 0 and 1")

    requested_experiment = None
    if model_name is None:
        try:
            if args.background_config is not None:
                if args.background_lock_fd is None:
                    parser.error("Only a background worker can use --background-config")
                requested_experiment = normalize_experiment(json.loads(args.background_config))
            elif args.config is not None:
                requested_experiment = normalize_experiment(json.loads(args.config.read_text(encoding="utf-8")))
        except (OSError, TypeError, ValueError) as error:
            parser.error(str(error))

    data_root, cache_dir = args.data_root.resolve(), args.cache_dir.resolve()
    manifest_path = (args.manifest or data_root / "split_seed42.json").resolve()
    try:
        manifest = data.load_manifest(manifest_path)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    config = {
        "data_root": str(data_root), "cache_dir": str(cache_dir), "manifest_sha256": manifest["sha256"],
        "epochs": 2 if args.smoke else 100, "steps_per_epoch": 3 if args.smoke else 250,
        "val_interval": 1 if args.smoke else 10, "patch_size": [128, 128, 128], "batch_size": 1,
        "allocator_gib": 18, "learning_rate": 0.01, "weight_decay": 3e-5, "foreground_probability": 0.33,
        "seed": 42, "smoke": args.smoke, "save_val_predictions": args.save_val_predictions,
    }
    if model_name is not None:
        config["model_name"] = model_name
    if args.workers < 0:
        parser.error("--workers must be nonnegative")
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    if args.stop_after_epoch is not None and not 1 <= args.stop_after_epoch <= config["epochs"]:
        parser.error(f"--stop-after-epoch must be between 1 and {config['epochs']}")

    run_name = "smoke" if args.smoke else (model_name or "segmamba-baseline")
    requested_modules = (requested_experiment or {}).get("modules", {})
    enabled_modules = [name.replace("_", "-") for name, enabled in requested_modules.items() if enabled]
    if requested_experiment and "loss" in requested_experiment:
        enabled_modules.append("absent-region")
    if enabled_modules:
        prefix = "smoke" if args.smoke else "segmamba"
        run_name = "-".join([prefix, *enabled_modules])
    if args.et_absent_probability is not None:
        run_name += f"-et-absent-{args.et_absent_probability}"
    run_dir = (args.run_dir or results_dir / run_name).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    lock_path = run_dir / ".lock"
    fd = args.background_lock_fd
    with (lock_path.open("a") if fd is None else os.fdopen(fd, "a")) as lock:
        if fd is not None and (args.background or not os.path.samestat(os.fstat(fd), lock_path.stat())):
            parser.error("Invalid background worker lock")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, f"Training is already running in {run_dir}\n")
        if fd is not None:
            os.set_inheritable(fd, False)
        has_run = (run_dir / "run.json").exists() or (run_dir / "latest.pth").exists()
        if args.resume and not has_run:
            parser.error(f"No run to resume at {run_dir}")
        if not args.resume and has_run:
            parser.error(f"Run already exists at {run_dir}; use --resume or a new --run-dir")
        try:
            run_metadata = run_dir / "run.json"
            recorded = (json.loads(run_metadata.read_text(encoding="utf-8"))["config"]
                        if args.resume and run_metadata.exists() else None)
            experiment = None
            if model_name is None:
                if args.resume and recorded is None:
                    recorded = torch.load(run_dir / "latest.pth", map_location="cpu", weights_only=True)["config"]
                if recorded is None:
                    experiment = requested_experiment or {"modules": MODULE_DEFAULTS.copy()}
                else:
                    experiment = {"modules": normalize_modules(recorded.get("modules", {}))}
                    if "refinement" in recorded:
                        experiment["refinement"] = recorded["refinement"]
                    if "loss" in recorded:
                        experiment["loss"] = recorded["loss"]
                    if requested_experiment is not None and requested_experiment != experiment:
                        parser.error("SegMamba experiment settings differ from the recorded run")
                config.update(experiment)
            probability = args.et_absent_probability
            if recorded is not None:
                if probability is not None and probability != recorded.get("et_absent_probability"):
                    parser.error("ET case sampling probability differs from the recorded run")
                probability = recorded.get("et_absent_probability")
            if probability is not None:
                config["et_absent_probability"] = probability
            config["early_stopping"] = early_stopping_settings(args, recorded)
        except ValueError as error:
            parser.error(str(error))
        if args.background:
            start_background(run_dir, lock, experiment)
            return

        pid_path = run_dir / "train.pid"
        if fd is not None:
            pid_path.write_text(f"{os.getpid()}\n", encoding="utf-8")
            print(f"Background training PID {os.getpid()} in {run_dir}", flush=True)
        try:
            with configure_cpu_threads(args.cpu_threads):
                print(f"CPU math threads: {args.cpu_threads} | data workers: {args.workers}", flush=True)
                run_training(args, config, data_root, cache_dir, manifest, run_dir, model_factory,
                             dataset_name=data.DATASET_NAME)
        finally:
            if fd is not None:
                pid_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
