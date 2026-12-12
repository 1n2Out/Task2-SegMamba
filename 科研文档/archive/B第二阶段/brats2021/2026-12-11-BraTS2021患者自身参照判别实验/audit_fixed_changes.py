"""Post-hoc Dice ceilings for subsets of three frozen sets of TC additions."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parent
ARMS = ("score", "local", "reference")


def read_inputs():
    report = json.loads((ROOT / "summary.json").read_text(encoding="utf-8"))
    for key, name in (("per_patient", "per_patient.csv"), ("protocol", "protocol.json")):
        raw = (ROOT / name).read_bytes()
        # A Windows checkout may have converted JSON line endings.
        hashes = {hashlib.sha256(b).hexdigest() for b in (raw, raw.replace(b"\r\n", b"\n"))}
        if report[key]["sha256"] not in hashes:
            raise ValueError(f"Unexpected input checksum for {name}")
    with (ROOT / "per_patient.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    protocol = json.loads((ROOT / "protocol.json").read_text(encoding="utf-8"))
    if len(rows) != 93 or len({r["patient_id"] for r in rows}) != 93 or (
        {r["patient_id"] for r in rows} != set(protocol["holdout"])
    ):
        raise ValueError("Unexpected development cohort")
    return rows


def audit(row):
    tp = int(row["baseline_tc_tp"])
    base = float(row["baseline_tc_dice"])
    # In this CSV, every TC case has overlap or is double empty.
    if base == 0 or (tp == 0 and (base != 1 or int(row["baseline_tc_fp"]) != 0)):
        raise ValueError("Cannot recover Dice denominator from this case")
    denominator = round(2 * tp / base)

    def dice(gain, errors):
        size = denominator + gain + errors
        return 2 * (tp + gain) / size if size else 1.0

    if abs(dice(0, 0) - base) > 1e-10:
        raise ValueError("Baseline Dice mismatch")
    result = {}
    for arm in ARMS:
        gain = int(row[arm + "_added_tp"])
        errors = int(row[arm + "_added_fp"])
        actual = dice(gain, errors)
        delta = float(row[arm + "_macro_dice"]) - float(row["baseline_macro_dice"])
        if abs(actual - float(row[arm + "_tc_dice"])) > 1e-10 or abs((actual - base) / 3 - delta) > 1e-10:
            raise ValueError(f"Unexpected Dice in {arm} for {row['patient_id']}")
        result[arm] = 100 * delta, 100 * (dice(gain, 0) - base) / 3
    return result


if __name__ == "__main__":
    patients = read_inputs()
    results = [audit(r) for r in patients]
    print("Macro Dice change (pp): observed, keep better of baseline and arm, remove all added FP")
    for arm in ARMS:
        observed, perfect = zip(*(r[arm] for r in results))
        print(arm, mean(observed), mean(max(0, x) for x in observed), mean(perfect))
    print("Choose one arm per patient, with baseline available:")
    for i in (0, 1):
        print(mean(max(0, *(r[a][i] for a in ARMS)) for r in results))
    for group in (patients, [r for r in patients if int(r["historical_low_tc"])]):
        skipped = [r for r in group if min(int(r[f"confident_{k}_voxels"]) for k in ("core", "edema")) < 32]
        print("Missing reference / total, skipped mean baseline TC Dice:",
              len(skipped), len(group), mean(float(r["baseline_tc_dice"]) for r in skipped))
