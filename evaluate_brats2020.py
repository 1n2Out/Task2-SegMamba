"""Evaluate a BraTS 2020 best checkpoint or compare two patient-level reports."""

import argparse
import fcntl
import hashlib
import json
import sys
from functools import partial
from pathlib import Path


PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT.parent / "common"))
from brats2020 import data as brats2020_data
from brats2020.compare import add_arguments, compare
from brats2020.data import check_cache


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def training_efficiency(run_dir, planned_epochs):
    histories = [json.loads(path.read_text(encoding="utf-8"))
                 for path in sorted((run_dir / "history").glob("epoch_*.json"))]
    last = histories[-1] if histories else {}
    epochs = last.get("epoch", 0)
    contiguous = [row["epoch"] for row in histories] == list(range(1, epochs + 1))
    best = max((row for row in histories if "val_mean_dice" in row), key=lambda row: row["val_mean_dice"], default={})

    def measured_sum(field):
        if not histories or not contiguous or any(field not in row for row in histories):
            return None
        return sum(row[field] for row in histories)

    wall = measured_sum("epoch_wall_seconds")
    return {
        "epochs_completed": epochs,
        "epochs_planned": planned_epochs,
        "finished": contiguous and (epochs == planned_epochs or last.get("early_stopping", {}).get("stopped", False)),
        "optimizer_updates": measured_sum("optimizer_updates"),
        "best_validation_epoch": best.get("epoch"),
        "best_validation_mean_dice": best.get("val_mean_dice"),
        "train_phase_seconds": measured_sum("seconds"),
        "validation_seconds": measured_sum("validation_seconds"),
        "epoch_wall_seconds": wall,
        "training_gpu_hours": wall / 3600 if wall is not None else None,
        "timing_scope": "sum over completed epochs on one GPU, includes validation and checkpoint writes; excludes process startup, downtime and discarded partial epochs",
    }


def evaluate(args, *, model_factory=None, model_name=None, data=brats2020_data):
    if args.split == "test" and (not args.confirm_test or args.limit is not None):
        raise ValueError("Final test evaluation requires --confirm-test and the full test split (omit --limit)")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    if args.cpu_threads < 1:
        raise ValueError("--cpu-threads must be positive")
    variant_path = getattr(args, "config", None)
    if variant_path is not None and (model_name is not None or model_factory is not None):
        raise ValueError("--config is supported only by the SegMamba evaluation entry point")

    import torch

    from train_brats2020 import (
        CachedVolumes, build_segmamba_model, checkpoint_cache_dir, configure_cpu_threads,
        make_inferer, validate,
    )
    from model_segmamba.experiment import load_evaluation_model, resolve_evaluation_config

    run_dir = args.run_dir.resolve(strict=True)
    checkpoint_path = run_dir / "best.pth"
    with (run_dir / ".lock").open("a") as lock, configure_cpu_threads(args.cpu_threads):
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Training or another writer is active in {run_dir}") from None
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        source_config = checkpoint["config"].copy()
        config = source_config.copy()
        if config.get("model_name") != model_name:
            raise ValueError(f"Expected a checkpoint for {model_name or 'SegMamba'}")
        requested = None
        if variant_path is not None:
            requested = json.loads(variant_path.read_text(encoding="utf-8-sig"))
        if model_name is None and model_factory is None:
            config = resolve_evaluation_config(source_config, requested)
        output_root = run_dir / "evaluation"
        if config.get("modules", {}).get("encoder5_projection_bypass"):
            output_root = output_root / "encoder5-projection-bypass"
        output = (args.output_dir or output_root / args.split).resolve()
        if output.exists():
            raise FileExistsError(f"Evaluation output already exists: {output}")
        training = training_efficiency(run_dir, config["epochs"])
        if args.split == "test":
            if config["smoke"] or not training["finished"]:
                raise ValueError("Final testing requires a completed formal run, including a run that ended by early stopping")
            if (checkpoint["epoch"] != training["best_validation_epoch"]
                    or checkpoint.get("best_dice") != training["best_validation_mean_dice"]):
                raise ValueError("best.pth does not match the highest validation Mean Dice in the training history")

        data_root = Path(config["data_root"])
        cache_dir = checkpoint_cache_dir(config["cache_dir"])
        manifest = data.load_manifest(args.manifest or data_root / "split_seed42.json")
        if config["manifest_sha256"] != manifest["sha256"]:
            raise ValueError(f"Checkpoint and dataset must both use the fixed {data.DATASET_NAME} split")
        split_ids = manifest["splits"][args.split]
        if args.limit is not None and args.limit > len(split_ids):
            raise ValueError(f"--limit must be between 1 and {len(split_ids)}")
        case_ids = split_ids[:args.limit]
        get_metadata = data.prepare_case if args.split == "test" else check_cache
        metadata = {case: get_metadata(cache_dir, manifest["cases"][case], data_root) for case in case_ids}
        volumes = CachedVolumes(cache_dir, case_ids, metadata)

        device = torch.device("cuda:0")
        if not torch.cuda.is_available():
            raise RuntimeError("SegMamba CUDA is unavailable in this process")
        gpu = torch.cuda.get_device_properties(device)
        torch.cuda.set_per_process_memory_fraction(min(1.0, config["allocator_gib"] * 2**30 / gpu.total_memory), device)
        surgery = None
        if model_name is None and model_factory is None:
            model, surgery = load_evaluation_model(checkpoint["model"], source_config, config)
        else:
            model = (model_factory or build_segmamba_model)(config)
            model.load_state_dict(checkpoint["model"], strict=True)
        config["save_val_predictions"] = args.save_predictions
        report = {
            "split": args.split, "partial_evaluation": len(case_ids) < len(split_ids),
            "manifest_sha256": manifest["sha256"], "smoke_checkpoint": config["smoke"],
            "checkpoint": {"path": str(checkpoint_path), "epoch": checkpoint["epoch"], "sha256": sha256(checkpoint_path)},
            "training": training,
            "variant_config": str(variant_path.resolve()) if variant_path is not None else None,
            "source_config": source_config,
            "source_modules": source_config.get("modules", {}),
            "effective_modules": config.get("modules", {}),
            "effective_config": config.copy(),
            "checkpoint_load": "strict_parent",
            "surgery": surgery,
            "evaluation_optimizer_updates": 0,
        }
        del checkpoint
        inferer = make_inferer(config, device)
        output.mkdir(parents=True, exist_ok=False)
        summary = validate(model.to(device), volumes, inferer, config, output, report_metadata=report,
                           surface_dice=getattr(args, "surface_dice", False))
    print(f"{args.split} | {summary['n_patients']} patients | Mean Dice {summary['mean_dice']:.4f} | "
          f"Mean HD95 {summary['mean_hd95_mm']:.2f} mm | {output / 'summary.json'}")


def compare_reports(args):
    """Keep the shared comparison files intact and optionally show patient effects."""
    compare(args)
    if args.review:
        from research.paired import print_review, review
        print_review(review(args.output_dir / "paired_patients.csv"))


def main(argv=None, *, model_factory=None, model_name=None, max_cpu_threads=None, data=brats2020_data):
    parser = argparse.ArgumentParser(
        description=f"Evaluate a {data.DATASET_NAME} best checkpoint or compare two patient-level reports.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    evaluation = commands.add_parser("evaluate", help="Score and benchmark best.pth on the fixed cohort")
    evaluation.add_argument("--run-dir", required=True, type=Path)
    evaluation.add_argument("--manifest", type=Path, help="Defaults to split_seed42.json under the training data root")
    evaluation.add_argument("--split", choices=("val", "test"), default="val")
    evaluation.add_argument("--confirm-test", action="store_true")
    evaluation.add_argument("--limit", type=int, help="Evaluate only the first N validation patients for checks")
    evaluation.add_argument("--cpu-threads", type=int, default=4 if max_cpu_threads is None else max_cpu_threads,
                            choices=None if max_cpu_threads is None else range(1, max_cpu_threads + 1),
                            help="CPU math threads (default: %(default)s)")
    evaluation.add_argument("--save-predictions", action="store_true")
    evaluation.add_argument("--surface-dice", action="store_true",
                            help="Include 2 mm Surface Dice for WT and TC")
    evaluation.add_argument("--output-dir", type=Path)
    evaluation.add_argument("--config", type=Path,
                            help="Optional variant config; only encoder5_projection_bypass may differ from the checkpoint")
    evaluation.set_defaults(action=partial(evaluate, model_factory=model_factory, model_name=model_name, data=data))

    comparison = commands.add_parser("compare", help="Compare two standalone evaluation directories by patient ID")
    add_arguments(comparison)
    comparison.add_argument("--review", action="store_true",
                            help="Show regional Dice and HD95 changes, patient influence and ET events")
    comparison.set_defaults(action=compare_reports)

    args = parser.parse_args(argv)
    try:
        args.action(args)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
