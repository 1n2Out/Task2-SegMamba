"""Run the development-only BraTS2020 ET region evidence audit."""

import argparse
from contextlib import ExitStack
from pathlib import Path
import sys

import numpy as np

from region_audit import SEED, analyze, extract_regions, split_patients, write_summary, write_table


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
DEFAULT_OUTPUT = REPO / "results/brats2020/analysis/2026-12-10-et-region-evidence"
FUSION = HERE.parent / "2026-12-09-BraTS2020原版与P42核心内ET融合"
DEFAULT_GROUPS = REPO / "科研文档/experiments/brats2020/2026-12-02-BraTS2020小增强区漏检诊断/patients.csv"


def collect(args):
    # Reuse the checkpoint, cache and geometry validation of the completed fusion run.
    sys.path.insert(0, str(FUSION))
    import nibabel as nib
    from attribute import P42_SHA256, check_geometry, fingerprint, labels, read_groups, spacing
    from brats2020.data import load_manifest
    from infer import Inference, historical_reports

    manifest = load_manifest(args.manifest)
    patients = manifest["splits"]["val"]
    if (len(patients) != 55 or len(set(patients)) != 55
            or manifest["sha256"] != "947f8678605903ce2abf686cf93eddfb4a4357d9c6539ddd67f983fddd5d8ca7"):
        raise ValueError("Expected the historical fixed BraTS2020 seed-42 validation manifest")
    reports, historical_scores = historical_reports(args, manifest)
    groups = read_groups(args.groups, patients)
    if reports["p42"]["checkpoint"]["sha256"] != P42_SHA256:
        raise ValueError("Historical P42 report identifies unexpected weights")
    if args.smoke_patient:
        if not args.smoke or args.smoke_patient not in patients:
            raise ValueError("--smoke-patient must identify a fixed validation patient in a smoke run")
        patients = [args.smoke_patient]
    elif args.smoke:
        patients = patients[:1]
    args.output.mkdir(parents=True, exist_ok=False)
    features, outcomes, coverage, missed, inputs = [], [], [], [], {}
    with ExitStack() as stack:
        engine = Inference(args, ("baseline",), stack, manifest, reports)
        for patient in patients:
            image, truth, metadata = engine.read(manifest, patient)
            target_path = engine.data_root / manifest["cases"][patient]["label"]
            ref = nib.load(str(target_path))
            if not np.array_equal(truth, labels(ref, target_path)):
                raise ValueError(f"Cached truth disagrees with the ground-truth NIfTI: {patient}")
            source_paths, raw_labels = {}, {}
            for name in ("baseline", "p42"):
                path = getattr(args, f"{name}_report") / "predictions" / f"{patient}.nii.gz"
                prediction = nib.load(str(path))
                check_geometry(prediction, ref, path)
                raw = labels(prediction, path)
                true_et, pred_et = truth == 4, raw == 4
                denominator = int(true_et.sum()) + int(pred_et.sum())
                dice = 2 * int(np.count_nonzero(pred_et & true_et)) / denominator if denominator else 1
                if not np.isclose(dice, historical_scores[name][patient]["dice"]["ET"], rtol=0, atol=1e-8):
                    raise ValueError(f"Saved {name} mask does not reproduce historical ET Dice: {patient}")
                raw_labels[name] = raw
                source_paths[name] = fingerprint(path)
            logits, replay, cost = engine.run("baseline", image)
            if not np.array_equal(replay, raw_labels["baseline"]):
                raise ValueError(f"Fresh baseline inference disagrees with its historical mask: {patient}")
            margin = np.moveaxis((logits[3] - logits[:3].amax(dim=0)).numpy(), 0, -1)
            t1 = np.moveaxis(image[0, 0].numpy(), 0, -1)
            t1ce = np.moveaxis(image[0, 1].numpy(), 0, -1)
            xyz_spacing = spacing(ref)
            if not np.allclose(xyz_spacing, metadata["spacing_xyz_mm"], rtol=0, atol=1e-6):
                raise ValueError(f"Cache spacing disagrees with the reference: {patient}")
            region_rows, outcome_rows, patient_row, missed_rows = extract_regions(
                patient, replay, raw_labels["p42"], truth, margin, t1, t1ce, xyz_spacing,
            )
            group = groups[patient]
            if int(group["gt_et_voxels"]) != patient_row["true_et_voxels"]:
                raise ValueError(f"Historical ET size group does not match truth: {patient}")
            patient_row["et_group"] = group["et_group"]
            features.extend(region_rows)
            outcomes.extend(outcome_rows)
            coverage.append(patient_row)
            missed.extend(missed_rows)
            inputs[patient] = {"predictions": source_paths, "truth": fingerprint(target_path), "inference": cost}
            print(f"{patient}: {len(region_rows)} proposals", flush=True)
        write_table(args.output / "review_regions.csv", features)
        write_table(args.output / "region_outcomes.csv", outcomes)
        write_table(args.output / "coverage.csv", coverage)
        write_table(args.output / "both_missed_regions.csv", missed)
        discovery, held_out = split_patients({row["patient_id"]: row for row in coverage})
        write_summary(args.output / "partition.json", {"seed": SEED, "discovery": discovery, "held_out": held_out})
        write_summary(args.output / "export.json", {
            "split": "val", "patients": patients, "smoke": args.smoke,
            "manifest": {**fingerprint(args.manifest), "split_sha256": manifest["sha256"]},
            "et_groups": fingerprint(args.groups),
            "source_patients": inputs, "environment": engine.environment, "baseline": engine.parents["baseline"],
            "p42_checkpoint_from_report": reports["p42"]["checkpoint"],
            "code": [fingerprint(HERE / "run_audit.py"), fingerprint(HERE / "region_audit.py"),
                     fingerprint(FUSION / "infer.py"), fingerprint(FUSION / "attribute.py")],
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="phase", required=True)
    export_cmd = sub.add_parser("collect", help="Export proposal features and outcomes on fixed validation")
    export_cmd.add_argument("--manifest", type=Path, default=REPO.parent / "datasets/BraTS2020/split_seed42.json")
    export_cmd.add_argument("--baseline-run", type=Path, default=REPO / "results/brats2020/segmamba-baseline")
    export_cmd.add_argument("--baseline-report", type=Path,
                            default=REPO / "results/brats2020/analysis/2026-12-02-small-et-val/baseline")
    export_cmd.add_argument("--p42-report", type=Path,
                            default=REPO / "results/brats2020/segmamba-confusion-pair-seed42/evaluation/val")
    export_cmd.add_argument("--cpu-threads", type=int, default=4)
    export_cmd.add_argument("--groups", type=Path, default=DEFAULT_GROUPS)
    export_cmd.add_argument("--smoke", action="store_true")
    export_cmd.add_argument("--smoke-patient")
    export_cmd.add_argument("--output", type=Path)
    analysis_cmd = sub.add_parser("analyze", help="Compare discovery-frozen rules on held-out patients")
    analysis_cmd.add_argument("--export", type=Path, default=DEFAULT_OUTPUT / "export")
    analysis_cmd.add_argument("--output", type=Path, default=DEFAULT_OUTPUT / "analysis")
    args = parser.parse_args()
    if args.phase == "collect":
        args.output = args.output or DEFAULT_OUTPUT / ("smoke" if args.smoke else "export")
        collect(args)
    else:
        analyze(args.export, args.output)


if __name__ == "__main__":
    main()
