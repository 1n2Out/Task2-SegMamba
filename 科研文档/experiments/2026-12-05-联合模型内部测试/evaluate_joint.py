"""Evaluate the exact joint model previously scored on validation, on the full internal test split."""
import argparse
import fcntl
import importlib.util
import json
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from evaluate_brats2020 import sha256, training_efficiency
from train_brats2020 import CachedVolumes, build_segmamba_model, checkpoint_cache_dir, configure_cpu_threads, make_inferer, validate
from brats2020 import data as data2020
from brats2021 import data as data2021

BYPASS_SOURCE = ROOT / "results/brats2020/analysis/2026-12-04-encoder5-projection-bypass/run.py"
spec = importlib.util.spec_from_file_location("frozen_bypass", BYPASS_SOURCE)
bypass = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bypass)

@torch.inference_mode()
def evaluate(year):
    data = data2020 if year == 2020 else data2021
    root = ROOT / "results" / f"brats{year}"
    reference_name = "2026-12-04-encoder5-projection-bypass" if year == 2020 else "2026-12-05-lightweight-decoder2"
    reference = root / "analysis" / reference_name / "accuracy/validation/summary.json"
    prior = json.loads(reference.read_text())
    output = root / "analysis/2026-12-05-combined-test/test"
    run = root / "segmamba-lightweight-decoder2"
    device = torch.device("cuda:0")
    assert torch.cuda.device_count() == 1 and "RTX 6000 Ada" in torch.cuda.get_device_name(device)
    with (run/".lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        checkpoint = run / "best.pth"
        assert sha256(checkpoint) == prior["checkpoint"]["sha256"]
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        cfg = state["config"].copy()
        train = training_efficiency(run, cfg["epochs"])
        assert train["finished"] and train["best_validation_epoch"] == state["epoch"] == prior["checkpoint"]["epoch"]
        assert train["best_validation_mean_dice"] == state["best_dice"] and not cfg["smoke"]
        assert {k for k,v in cfg["modules"].items() if v} == {"lightweight_decoder2"}
        parent = build_segmamba_model(cfg).eval()
        parent.load_state_dict(state["model"], strict=True)
        del state
        joint, surgery = bypass.make_candidate(parent)
        for key in ("removed_state_keys", "retained_state_keys_exact", "sizes", "optimizer_updates"):
            assert surgery[key] == prior["surgery"][key]
        assert surgery["sizes"]["bypass"]["parameters"] == 43327300
        del parent
        manifest = data.load_manifest(Path(cfg["data_root"]) / "split_seed42.json")
        assert manifest["sha256"] == cfg["manifest_sha256"] == prior["manifest_sha256"]
        cases = manifest["splits"]["test"]
        assert len(set(cases)) == len(cases) == (55 if year == 2020 else 187)
        assert set(cases).isdisjoint(manifest["splits"]["train"] + manifest["splits"]["val"])
        cache = checkpoint_cache_dir(cfg["cache_dir"])
        metadata = {c: data.prepare_case(cache,manifest["cases"][c],Path(cfg["data_root"])) for c in cases}
        volumes = CachedVolumes(cache,cases,metadata)
        torch.cuda.set_per_process_memory_fraction(cfg["allocator_gib"] * 2**30 / torch.cuda.get_device_properties(device).total_memory)
        cfg["save_val_predictions"] = False
        output.mkdir(exist_ok=False)
        report = {"checkpoint":prior["checkpoint"],"model_variant":"lightweight_decoder2_with_frozen_encoder5_projection",
                  "surgery":surgery,"validated_variant_report":str(reference),"validated_variant_report_sha256":sha256(reference),
                  "evaluator_sha256":sha256(Path(__file__)),"surgery_source_sha256":sha256(BYPASS_SOURCE),
                  "training":train,"split":"test","partial_evaluation":False,"smoke_checkpoint":False,
                  "manifest_sha256":manifest["sha256"],"gpu_uuid":os.environ["CUDA_VISIBLE_DEVICES"]}
        validate(joint.to(device),volumes,make_inferer(cfg,device),cfg,output,report_metadata=report)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("year",type=int,choices=(2020,2021))
    with configure_cpu_threads(4):
        evaluate(parser.parse_args().year)
