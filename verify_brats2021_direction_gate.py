"""Check B2 at g=0 on the first fixed validation volume. Never train or save weights."""

import json
from pathlib import Path

import numpy as np
import torch

from model_segmamba.experiment import build_segmamba_model, normalize_experiment


ROOT = Path(__file__).resolve().parent
BASELINE_SHA256 = "56c3866c00d97f768d815fabbb9c87e82c5ab6088545dde0790ee865910a3882"


def candidate_config():
    raw = json.loads((ROOT / "configs/segmamba.json").read_text(encoding="utf-8-sig"))
    config = normalize_experiment(raw)
    config["modules"]["direction_gate"] = True
    if config != normalize_experiment({"modules": {"direction_gate": True}}):
        raise ValueError("B2 preflight requires all other modules and auxiliary losses off")
    return config


def zero_gate_copy(baseline, config):
    """Preflight only. Ordinary evaluation must load every learned gate from its checkpoint."""
    model = build_segmamba_model(config)
    gates = {k: p for k, p in model.named_parameters() if ".mamba.direction_gate." in k}
    if len(gates) != 16 or sum(t.numel() for t in gates.values()) != 1448:
        raise RuntimeError("Expected one scalar gate head in each of eight Mamba layers")
    if any(t.count_nonzero() for t in gates.values()):
        raise RuntimeError("Expected zero-initialized gates")
    state = baseline.state_dict()
    if state.keys() & gates.keys():
        raise ValueError("Expected an ungated baseline")
    model.load_state_dict({**state, **gates}, strict=True)
    return model


@torch.inference_mode()
def main():
    from evaluate_brats2020 import check_cache, sha256
    from train_brats2020 import CachedVolumes, checkpoint_cache_dir, make_inferer, predict_logits
    from brats2021 import data

    if not torch.cuda.is_available():
        raise RuntimeError("Real v3 verification requires CUDA")
    results = ROOT / "results/brats2021"
    path = results / "segmamba-baseline/best.pth"
    if sha256(path) != BASELINE_SHA256:
        raise ValueError("Unexpected BraTS2021 baseline checkpoint")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    data_root = Path(config["data_root"])
    cache = checkpoint_cache_dir(config["cache_dir"])
    manifest = data.load_manifest(data_root / "split_seed42.json")
    if manifest["sha256"] != config["manifest_sha256"] or len(manifest["splits"]["val"]) != 187:
        raise ValueError("Unexpected validation split")
    case = manifest["splits"]["val"][0]
    metadata = check_cache(cache, manifest["cases"][case], data_root)
    volume, _ = CachedVolumes(cache, [case], {case: metadata}).read_volume(case)
    image = torch.from_numpy(np.ascontiguousarray(volume, dtype=np.float32))[None]
    device = torch.device("cuda:0")
    inferer = make_inferer(config, device)
    baseline = build_segmamba_model(config)
    baseline.load_state_dict(checkpoint["model"], strict=True)
    settings = candidate_config()
    gated = zero_gate_copy(baseline, settings)
    reference = predict_logits(baseline.eval().to(device), image, inferer)
    del baseline
    candidate = predict_logits(gated.eval().to(device), image, inferer)
    torch.testing.assert_close(candidate, reference, rtol=0, atol=0)
    print(f"{case}: identical whole-volume logits, {sum(p.numel() for p in gated.parameters())} parameters")

    # Write only a reproducible experiment snapshot. The training run starts from scratch.
    output = results / "direction-gate.json"
    if output.exists():
        if json.loads(output.read_text(encoding="utf-8")) != settings:
            raise FileExistsError(f"Different configuration already exists at {output}")
    else:
        with output.open("x", encoding="utf-8") as stream:
            json.dump(settings, stream, indent=2)
    print(f"B2 config: {output}")


if __name__ == "__main__":
    main()
