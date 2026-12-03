"""Replay pre-augmentation crops for the completed BraTS2020 training runs."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

OUTPUT = Path(__file__).resolve().parent
ROOT = OUTPUT.parents[2]
sys.path.insert(0, str(ROOT))
from train_brats2020 import (CachedVolumes, DataLoaderMultiProcess, DEFAULT_CACHE_DIR,
                             DEFAULT_DATA_ROOT, DefaultPreprocessor, check_cache, load_manifest)


def save(name, rows):
    path = OUTPUT / name
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def component_data(seg):
    coords = np.array(np.nonzero(seg == 4))
    if not coords.shape[1]:
        return coords, np.empty(0, dtype=int), np.array([0])
    lower = coords.min(axis=1)
    crop = tuple(slice(lo, hi + 1) for lo, hi in zip(lower, coords.max(axis=1)))
    labels, _ = ndimage.label(seg[crop] == 4, structure=np.ones((3, 3, 3), dtype=bool))
    ids = labels[tuple(coords - lower[:, None])]
    return coords, ids, np.bincount(ids)


def main():
    runs = ROOT / "results/brats2020"
    configs = [json.loads((runs / name / "run.json").read_text())["config"]
               for name in ("segmamba-baseline", "segmamba-shallow-modality-fusion")]
    config = configs[0]
    for key in ("manifest_sha256", "seed", "epochs", "steps_per_epoch", "batch_size",
                "patch_size", "foreground_probability", "et_absent_probability"):
        assert config.get(key) == configs[1].get(key)
    assert config["batch_size"] == 1 and config.get("et_absent_probability") is None
    manifest = load_manifest(DEFAULT_DATA_ROOT / "split_seed42.json")
    assert config["manifest_sha256"] == manifest["sha256"]
    cases = manifest["splits"]["train"]
    assert len(set(cases)) == len(cases) == 259
    metadata = {case: check_cache(DEFAULT_CACHE_DIR, manifest["cases"][case], DEFAULT_DATA_ROOT) for case in cases}
    volumes = CachedVolumes(DEFAULT_CACHE_DIR, cases, metadata)
    sampler = DataLoaderMultiProcess(volumes, config["patch_size"], 1, config["foreground_probability"], True)
    step_count = config["epochs"] * config["steps_per_epoch"]
    by_patient = defaultdict(list)
    for step in range(step_count):
        np.random.seed(config["seed"] + step)
        index = np.random.choice(sampler.keys, 1, replace=True, p=None)[0]
        by_patient[index].append(step)
    patches, lesions = [], []
    checked_modes = set()
    for index, case in enumerate(cases):
        _, seg = volumes.read_volume(case)
        locations = DefaultPreprocessor._sample_foreground_locations(seg[None], [1, 2, 4])
        coords, ids, sizes = component_data(seg)
        assert sizes.sum() == metadata[case]["label_voxel_counts"].get("4", 0)
        steps = by_patient[index]
        exposure = np.zeros((len(steps), len(sizes)), dtype=int)
        anchors = np.zeros(len(sizes), dtype=int)
        coord_ids = {tuple(point): int(label) for point, label in zip(coords.T, ids)}
        for i, step in enumerate(steps):
            np.random.seed(config["seed"] + step)
            assert np.random.choice(sampler.keys, 1, replace=True, p=None)[0] == index
            force = sampler.get_do_oversample(0)
            target = 0
            component = 0
            if force:
                eligible = [key for key, value in locations.items() if len(value)]
                if eligible:
                    shadow = np.random.RandomState(0)
                    shadow.set_state(np.random.get_state())
                    target = eligible[shadow.choice(len(eligible))]
                    point = locations[target][shadow.choice(len(locations[target]))][1:]
                    if target == 4:
                        component = coord_ids[tuple(point)]
                        anchors[component] += 1
            lo, hi = sampler.get_bbox(seg.shape, force, locations)
            if target:
                assert np.array_equal(lo, np.maximum(0, point - np.array(config["patch_size"]) // 2))
            inside = np.ones(len(ids), dtype=bool)
            for axis in range(3):
                inside &= (coords[axis] >= lo[axis]) & (coords[axis] < hi[axis])
            exposure[i] = np.bincount(ids[inside], minlength=len(sizes))
            mode = (target, bool(len(ids)))
            if mode not in checked_modes:
                # Exercise the actual batch entry point and compare the full padded label array.
                np.random.seed(config["seed"] + step)
                batch = next(sampler)
                crop = tuple(slice(max(0, a), min(b, n)) for a, b, n in zip(lo, hi, seg.shape))
                padding = [(max(0, -a), max(0, b - n)) for a, b, n in zip(lo, hi, seg.shape)]
                expected = np.pad(seg[crop], padding)
                assert batch["keys"][0] == index and np.array_equal(expected, batch["seg"][0, 0])
                assert exposure[i].sum() == (expected == 4).sum()
                checked_modes.add(mode)
            patches.append(dict(step=step, patient=case, force_fg=int(force), anchor_label=target,
                                anchor_component=component, z0=lo[0], x0=lo[1], y0=lo[2],
                                et_voxels=int(exposure[i].sum())))
        if len(sizes) > 1:
            main_id = int(np.argmax(sizes))
            main_tree = cKDTree(coords[:, ids == main_id].T)
            assert np.allclose(metadata[case]["spacing_xyz_mm"], 1)
            for k in range(1, len(sizes)):
                seen = exposure[:, k]
                hits = int((seen > 0).sum())
                distance = 0 if k == main_id else float(main_tree.query(coords[:, ids == k].T)[0].min())
                lesions.append(dict(patient=case, component=k, voxels=sizes[k], patient_et_voxels=sizes.sum(),
                                    largest=int(k == main_id), distance_to_largest_mm=distance,
                                    patient_draws=len(steps), hits=hits, full_crops=int((seen == sizes[k]).sum()),
                                    et_anchors=anchors[k], cumulative_voxels=seen.sum(),
                                    hit_rate=hits / len(steps), coverage_when_hit=seen.sum() / (hits * sizes[k]) if hits else ''))
        if (index + 1) % 50 == 0:
            print(f"{index + 1}/{len(cases)}", flush=True)
    patches.sort(key=lambda row: row["step"])
    assert [r["step"] for r in patches] == list(range(step_count))
    assert sum(r["et_voxels"] for r in patches) == sum(r["cumulative_voxels"] for r in lesions)
    assert sum(r["anchor_label"] == 4 for r in patches) == sum(r["et_anchors"] for r in lesions)
    save("training_patches.csv", patches)
    save("training_lesion_exposure.csv", lesions)
    print(f"{len(patches)} patches, {len(lesions)} ET components, verified sampler modes {sorted(checked_modes)}")


if __name__ == "__main__":
    main()
