"""Post hoc comparison on 16 archived validation cases, without inference."""
import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np


ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "results/brats2020/analysis/2026-12-16-sharing/sequence"
DOC = ROOT / "科研文档/experiments/B/brats2020/2026-12-16-BraTS2020跨窗共享冻结验证"
ARMS = "GINP"


def check_predictions(row):
    case = row["case"]
    cache = ROOT.parent / "datasets/cache/BraTS2020" / case
    affine = json.loads((cache / "metadata.json").read_text())["affine"]
    label = np.load(cache / "label.npy", mmap_mode="r").transpose(1, 2, 0)
    masks = {}
    keep = label != 0
    for arm in ARMS:
        nii = nib.load(RUN / arm / (case + ".nii.gz"))
        assert nii.shape == label.shape and np.allclose(nii.affine, affine)
        masks[arm] = np.asarray(nii.dataobj)
        keep |= masks[arm] != 0
    # All omitted voxels are background in every prediction and in the target.
    gt = label[keep]
    for arm, mask in masks.items():
        p = masks[arm] = mask[keep]
        assert np.isin(p, [0, 1, 2, 4]).all()
        dice = []
        for region, fn in (("WT", lambda x: x != 0), ("TC", lambda x: (x == 1) | (x == 4)),
                           ("ET", lambda x: x == 4)):
            a, b = fn(gt), fn(p)
            total = a.sum() + b.sum()
            value = 200 * (a & b).sum() / total if total else 100.
            assert abs(value - float(row[f"{arm}_{region}_dice"])) < 1e-7
            dice.append(value)
        assert abs(np.mean(dice) - float(row[arm + "_macro_dice"])) < 1e-7

    g, i, n, p = (masks[k] for k in ARMS)
    counts = {"I_changes": int((i != g).sum())}
    for k, pred in (("N", n), ("P", p)):
        changed = pred != g
        same = changed & (pred == i)
        counts[k] = dict(changed=int(changed.sum()), same_as_I=int(same.sum()),
                         corrected=int((changed & (pred == gt)).sum()),
                         damaged=int((changed & (g == gt)).sum()),
                         corrected_only_vs_I=int((changed & (pred == gt) & ~same).sum()),
                         damaged_without_I_change=int((changed & (g == gt) & (i == g)).sum()))
    counts["N_ET_also_I"] = int(((n == 4) & (i == 4)).sum())
    counts["N_ET_true_also_I"] = int(((n == 4) & (i == 4) & (gt == 4)).sum())
    return counts


def historical_support(protocol):
    """Use the saved A validation outputs, not predictions for the proposed run."""
    with (DOC.parent / "2026-12-16-BraTS2020固定八窗与补窗诊断/paired.csv").open() as stream:
        y20 = list(csv.DictReader(stream))
    assert [r["case"] for r in y20] == protocol["val"]
    path = ROOT / "results/brats2021/analysis/2026-12-05-lightweight-decoder2"
    with (path / "accuracy/validation/per_patient.csv").open() as stream:
        y21 = list(csv.DictReader(stream))
    assert len(y21) == len({r["patient_id"] for r in y21}) == 187

    def count(rows, target, pred, dice):
        pos = [r for r in rows if int(r[target]) > 0]
        neg = [r for r in rows if int(r[target]) == 0]
        return dict(positive=len(pos), negative=len(neg),
                    positive_empty=sum(int(r[pred]) == 0 for r in pos),
                    positive_nonempty_zero=sum(int(r[pred]) > 0 and float(r[dice]) == 0 for r in pos),
                    negative_false_positive=sum(int(r[pred]) > 0 for r in neg))

    result = {"2021": count(y21, "ET_target_voxels", "ET_prediction_voxels", "ET_dice")}
    for group, seen in (("2020_pilot", True), ("2020_remaining", False)):
        rows = [r for r in y20 if (r["case"] in protocol["cases"]) == seen]
        result[group] = count(rows, "G1_target", "G1_ET_voxels", "G1_ET_dice")
    return result


def main():
    assert (DOC / "sequence-paired.csv").read_bytes() == (RUN / "paired.csv").read_bytes()
    with (RUN / "paired.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    protocol = json.loads((RUN / "protocol.json").read_text())
    assert [r["case"] for r in rows] == protocol["cases"]
    assert len(set(protocol["cases"])) == 16 and set(protocol["cases"]) <= set(protocol["val"])
    by_case = {r["case"]: check_predictions(r) for r in rows}
    summary = {}
    for k in "NPI":
        delta = np.array([float(r[k + "_macro_dice"]) - float(r["G_macro_dice"]) for r in rows])
        delta_i = np.array([float(r["I_macro_dice"]) - float(r["G_macro_dice"]) for r in rows])
        stats = dict(improved=int((delta > 0).sum()), worse=int((delta < 0).sum()),
                     mean_pp=delta.mean(), median_pp=np.median(delta),
                     median_abs_pp=np.median(abs(delta)), worst_pp=delta.min())
        if k != "I":
            stats["same_sign_as_I"] = int((np.sign(delta) == np.sign(delta_i)).sum())
            stats["strictly_between_G_I"] = int(((delta * delta_i > 0) & (abs(delta) < abs(delta_i))).sum())
            shared = np.array([c[k]["same_as_I"] for c in by_case.values()])
            changed = np.array([c[k]["changed"] for c in by_case.values()])
            skip = np.array([c["I_changes"] for c in by_case.values()])
            assert (changed > 0).all() and (skip > 0).all()
            stats.update(median_fraction_also_I=np.median(shared / changed),
                         median_fraction_of_I=np.median(shared / skip),
                         fraction_also_I_range=[min(shared / changed), max(shared / changed)],
                         total_changed=int(changed.sum()), total_same=int(shared.sum()))
        summary[k] = stats
    print(json.dumps(dict(summary=summary, historical_A_ET=historical_support(protocol),
                          by_case=by_case), indent=2))


if __name__ == "__main__":
    main()
