"""Replay sampled training steps and count ET component voxels after spatial augmentation."""
import argparse
import csv
import json
import os
import tempfile
from pathlib import Path

import numpy as np
from scipy.ndimage import label as label_components
from batchgenerators.transforms.spatial_transforms import SpatialTransform

from train_brats2020 import (CachedVolumes, DataLoaderMultiProcess, check_cache, checkpoint_cache_dir,
                             get_train_transforms, load_manifest)


def audit(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    config = json.loads((args.run_dir / "run.json").read_text())["config"]
    if config["batch_size"] != 1 or config.get("et_absent_probability") is not None:
        raise ValueError("Expected uniform patient sampling and batch size 1")
    root = Path(config["data_root"])
    manifest = load_manifest(root / "split_seed42.json")
    if manifest["sha256"] != config["manifest_sha256"]:
        raise ValueError("Checkpoint configuration and manifest differ")
    cases = manifest["splits"]["train"]
    cache = checkpoint_cache_dir(config["cache_dir"])
    volumes = CachedVolumes(cache, cases, {})
    sampler = DataLoaderMultiProcess(volumes, config["patch_size"], 1, config["foreground_probability"], True)
    spatial = get_train_transforms(config["patch_size"], mirror_axes=(0, 1, 2)).transforms[0]
    if not isinstance(spatial, SpatialTransform) or spatial.order_seg != 1 or spatial.do_elastic_deform:
        raise ValueError("This audit requires the current affine spatial transform with linear label resampling")
    # Only the synthetic coordinate probes use this interpolation, labels follow the production path.
    spatial.order_data = 1
    shape = tuple(config["patch_size"])
    center = np.array(shape) // 2
    axes = np.indices(shape, dtype=np.float32)
    steps = config["epochs"] * config["steps_per_epoch"]
    if not 1 <= args.steps <= steps:
        raise ValueError("Sample size must be in the training step range")
    sample = sorted(np.random.default_rng(args.sample_seed).choice(steps, args.steps, replace=False))
    results = []
    for step in sample:
        np.random.seed((config["seed"] + int(step)) % 2**32)
        idx = np.random.choice(sampler.keys, 1, replace=True)[0]
        case = cases[idx]
        check_cache(cache, manifest["cases"][case], root)
        force = sampler.get_do_oversample(0)
        item = volumes[idx]
        raw = item["seg"][0]
        lo, hi = sampler.get_bbox(raw.shape, force, item["properties"]["class_locations"])
        crop = tuple(slice(max(0, a), min(n, b)) for n, a, b in zip(raw.shape, lo, hi))
        padding = [(max(0, -a), max(0, b-n)) for n, a, b in zip(raw.shape, lo, hi)]
        seg = np.pad(raw[crop], padding)
        if not np.any(seg == 4):
            continue
        components, count = label_components(raw == 4, structure=np.ones((3, 3, 3), dtype=bool))
        sizes = np.bincount(components.ravel(), minlength=count + 1)
        patch_ids = np.pad(components[crop], padding)
        before = np.bincount(patch_ids.ravel(), minlength=count + 1)
        # A trilinear interpolation neighborhood spans at most 2x2x2 voxels.
        # All contributing ET voxels therefore share the same 26-connected ID.
        # Interpolated (ID * ET) / interpolated ET recovers that ID wherever the
        # production label interpolator retains ET, even when different lesions are nearby.
        probes = np.concatenate((patch_ids[None], (patch_ids > 0)[None], axes)).astype(np.float32)
        transformed = spatial(data=probes[None], seg=seg[None, None].astype(np.float32))
        fields = transformed["data"][0]
        retained = transformed["seg"][0, 0] == 4
        recovered = fields[0][retained] / fields[1][retained]
        assigned = np.rint(recovered).astype(int)
        if not np.allclose(recovered, assigned, atol=1e-3, rtol=0) or np.any(assigned < 1):
            raise ValueError(f"Ambiguous component assignment at training step {step}")
        after = np.bincount(assigned, minlength=count + 1)
        # The coordinate probes give the input-to-output volume conversion at the patch center.
        origin = fields[(slice(2, 5), *center)]
        jacobian = np.stack([fields[(slice(2, 5), *(center + offset))] - origin
                             for offset in np.eye(3, dtype=int)], axis=1)
        determinant = abs(float(np.linalg.det(jacobian)))
        # Distinguish components transported beyond the output field of view from
        # components lost even though all their input voxel centers remain inside.
        positions = np.array(np.nonzero(patch_ids))
        mapped = np.linalg.solve(jacobian.astype(float), positions - origin[:, None]) + center[:, None]
        inside = ((mapped >= -0.5) & (mapped < np.asarray(shape)[:, None] - 0.5)).all(axis=0)
        inside_counts = np.bincount(patch_ids[tuple(positions[:, inside])], minlength=count + 1)
        changed = not np.allclose(jacobian, np.eye(3), atol=2e-5)
        for k in np.flatnonzero(before[1:]) + 1:
            results.append(dict(step=int(step), patient=case, component=int(k), full_size=int(sizes[k]),
                                pre=int(before[k]), post=int(after[k]), spatial_change=int(changed),
                                pre_centers_inside_output=int(inside_counts[k]),
                                expected_scaled_voxels=before[k] / determinant,
                                scale_adjusted_retention=after[k] * determinant / before[k]))
    if not results:
        raise ValueError("No sampled patch contained ET")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        staged = Path(temp) / "components.csv"
        with staged.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        os.link(staged, args.output)
    print(f"{len(sample)} sampled steps, {len(results)} component exposures: {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("results/brats2020/segmamba-baseline"))
    parser.add_argument("--steps", type=int, default=96)
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    audit(parser.parse_args())
