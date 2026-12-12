"""Freeze the TC probe design and extract patient features from the BraTS2021 baseline."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random

import numpy as np
from scipy.ndimage import uniform_filter

from audit_brats_tc import fingerprint
from evaluate_brats2021_tc_margin import ANALYSIS, BASELINE, CHECKPOINT, CHECKPOINT_SHA256, read_json
from brats2020.data import check_cache, write_json
from brats2021.data import DEFAULT_CACHE_DIR, DEFAULT_DATA_ROOT, load_manifest

OUT = ANALYSIS / "2026-12-11-tc-reference-probe"
HISTORICAL = ANALYSIS / "2026-12-11-tc-wt-margin/protocol.json"
MANIFEST = DEFAULT_DATA_ROOT / "split_seed42.json"


def draw(cases, count, seed):
    return sorted(random.Random(seed).sample(sorted(cases), count))


def design():
    history = read_json(HISTORICAL)
    fixed = load_manifest(MANIFEST)
    assert fingerprint(CHECKPOINT)["sha256"] == CHECKPOINT_SHA256
    assert fingerprint(MANIFEST)["sha256"] == history["manifest"]["sha256"]
    assert set(history["discovery"] + history["holdout"]) == set(fixed["splits"]["val"])
    protocol = {
        "train": draw(fixed["splits"]["train"], 48, 20261211),
        "calibrate": draw(history["discovery"], 24, 20261212),
        "holdout": sorted(history["holdout"]), "historical_low": sorted(history["low_tc"]),
        "checkpoint": history["checkpoint"], "historical_protocol": fingerprint(HISTORICAL),
        "manifest": fingerprint(MANIFEST), "extractor": fingerprint(Path(__file__)),
        "candidate": "Original predicted edema only. Missing either reliable reference: all arms keep original mask.",
        "reference": "At least 32 original argmax voxels for each of classes 1 and 2 with winning logit minus max other logits >=2. For each modality use the median 5x5x5 local mean among reliable voxels.",
        "features": ["score = merged class1 minus class2 logit", "score plus 4 local means (5x5x5 voxels, raw input nonzero z normalization)", "preceding 5 plus 4 signed absolute-distance advantages: abs(x-edema_ref) minus abs(x-core_ref)"],
        "fit": "Three StandardScaler + L2 logistic models, C=1, lbfgs, max_iter=1000. Fit population is original edema where truth is 1 or 2; up to 1000 uniformly sampled voxels per class per patient; all available classes combined have weight summing to 1000 per patient. All arms use same rows.",
        "thresholds": [0.25,0.30,0.35,0.40,0.45,0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90,0.95,0.975,0.99,1.0],
        "threshold_selection": "Strict >. Each arm chooses calibration patient-mean whole-volume TC Dice; ties select largest threshold. 1.0 is the baseline fallback.",
        "matched_metric": "Within each patient, split original edema by floor(score / 0.1); pair truth 1 and 2 within each bin, sampling without replacement up to 32 pairs per bin, same pairs across arms, deterministic by patient. Score = positive outranks negative, ties 0.5. Average pairs within patient, then patients equally. Missing references abstain on this diagnostic.",
        "report": "Three comparisons of held-out discrimination, paired patient bootstrap 10000 seed42. Primary reference-vs-local paired concordance difference. Reference improvement supported if lower 95% limit >0. Whole-volume mean macro Dice increase must reach +0.50pp; report TC HD95 and TP/FP. Check WT and ET preserved.",
        "prior_use": "48 fit patients were in baseline training. 24 calibration/93 evaluation are disjoint from fit and from each other, part of previously audited fixed val. Historical threshold was already applied to the same 93. No internal test cases.",
    }
    ids = list(protocol["train"] + protocol["calibrate"] + protocol["holdout"])
    assert len(set(ids)) == len(ids) == 165 and not set(ids).intersection(fixed["splits"]["test"])
    OUT.mkdir(parents=True, exist_ok=True)
    frozen = OUT / "protocol.json"
    if frozen.exists():
        if read_json(frozen) != protocol:
            raise RuntimeError("Existing frozen protocol differs")
    else:
        write_json(frozen, protocol)


def bounds(mask, padding):
    axes = np.where(mask)
    return tuple(slice(max(0, int(axis.min())-padding), min(n, int(axis.max())+padding+1))
                 for axis, n in zip(axes, mask.shape))


def features(image, logits, prediction):
    edema = prediction == 2
    if not np.any(edema):
        return np.empty((0, 9), np.float32), [0, 0]
    roi = bounds((prediction == 1) | edema, 2)
    pred = prediction[roi]
    local_edema = pred == 2
    scores = np.stack([np.moveaxis(channel, 0, -1)[roi] for channel in logits])
    reliable = []
    for label in (1, 2):
        runner = np.max(scores[[i for i in range(4) if i != label]], axis=0)
        reliable.append((pred == label) & (scores[label] - runner >= 2.0))
    counts = [int(mask.sum()) for mask in reliable]
    refs_ok = min(counts) >= 32
    x = np.zeros((int(local_edema.sum()), 9), dtype=np.float32)
    x[:, 0] = (scores[1] - scores[2])[local_edema]
    for i, modality in enumerate(image):
        volume = np.asarray(np.moveaxis(modality, 0, -1)[roi], dtype=np.float32)
        mean = uniform_filter(volume, size=5, mode="nearest")
        values = mean[local_edema]
        x[:, 1+i] = values
        if refs_ok:
            core, water = [np.median(mean[mask]) for mask in reliable]
            x[:, 5+i] = np.abs(values-water) - np.abs(values-core)
    return x, counts


def extract(protocol, parts):
    import nibabel as nib
    import torch
    from train_brats2020 import CachedVolumes, configure_cpu_threads, make_inferer, logits_to_prediction, predict_logits
    from model_segmamba.experiment import load_evaluation_model, resolve_evaluation_config
    history = read_json(HISTORICAL)["historical_inference"]
    device = torch.device("cuda:0")
    gpu = torch.cuda.get_device_properties(device)
    if (gpu.name, torch.__version__, torch.version.cuda) != (history["gpu"], history["torch"], history["cuda"]):
        raise RuntimeError("Historical GPU / CUDA / torch must match")
    manifest = load_manifest(MANIFEST)
    with configure_cpu_threads(4), torch.inference_mode():
        checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
        config = resolve_evaluation_config(checkpoint["config"])
        assert checkpoint["epoch"] == 100 and config["manifest_sha256"] == manifest["sha256"]
        torch.cuda.set_per_process_memory_fraction(min(1,config["allocator_gib"]*2**30/gpu.total_memory),device)
        model, surgery = load_evaluation_model(checkpoint["model"], checkpoint["config"], config)
        assert surgery is None and not any(config["modules"].values())
        model = model.requires_grad_(False).eval().to(device)
        del checkpoint
        inferer = make_inferer(config, device)
        for part in parts:
            folder = OUT / "features" / part
            folder.mkdir(parents=True, exist_ok=True)
            for i, patient in enumerate(protocol[part], 1):
                dest = folder / (patient + ".npz")
                if dest.exists():
                    continue
                record = manifest["cases"][patient]
                meta = check_cache(DEFAULT_CACHE_DIR, record, DEFAULT_DATA_ROOT)
                image, label = CachedVolumes(DEFAULT_CACHE_DIR, [patient], {patient:meta}).read_volume(patient)
                tensor = torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32))[None]
                logits = predict_logits(model, tensor, inferer)
                pred = logits_to_prediction(logits)
                truth = np.moveaxis(label, 0, -1)
                if part != "train":
                    ref_nii = nib.load(str(BASELINE / "predictions" / (patient + ".nii.gz")))
                    truth_nii = nib.load(str(DEFAULT_DATA_ROOT / record["label"]))
                    assert np.array_equal(ref_nii.affine, truth_nii.affine)
                    assert np.array_equal(np.asarray(ref_nii.dataobj), pred), patient
                    assert np.array_equal(np.asarray(truth_nii.dataobj), truth), patient
                x, counts = features(image, logits[0].float().numpy(), pred)
                y = np.asarray(truth[pred == 2], dtype=np.uint8)
                assert len(x) == len(y) and np.isfinite(x).all() and (x[:, 0] <= 0).all()
                tc = (truth == 1) | (truth == 4)
                ptc = (pred == 1) | (pred == 4)
                totals = [np.count_nonzero(tc & ptc), ptc.sum(), tc.sum()]
                tmp = dest.with_suffix(".tmp")
                with tmp.open("wb") as f:
                    np.savez(f, x=x, y=y, ref_counts=np.array(counts), totals=totals)
                tmp.replace(dest)
                print("{} {}/{} {}".format(part, i, len(protocol[part]), patient), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parts", nargs="*", choices=["design","train","calibrate","holdout"])
    args = parser.parse_args()
    if "design" in args.parts:
        design()
    phases = [name for name in args.parts if name != "design"]
    if phases:
        protocol = read_json(OUT / "protocol.json")
        assert fingerprint(Path(__file__)) == protocol["extractor"]
        assert fingerprint(CHECKPOINT)["sha256"] == CHECKPOINT_SHA256
        extract(protocol, phases)
