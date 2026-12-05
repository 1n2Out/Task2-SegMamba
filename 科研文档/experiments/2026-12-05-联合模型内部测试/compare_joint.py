"""Compare the frozen joint model with both archived controls, paired within year."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT.parent/"common"))
from brats2020 import data as data2020
from brats2021 import data as data2021
from brats2020.compare import compare, paired_interval

def analyze(year):
    data = data2020 if year == 2020 else data2021
    manifest = data.load_manifest(data.DEFAULT_DATA_ROOT / "split_seed42.json")
    cases = sorted(manifest["splits"]["test"])
    base = ROOT / "results" / f"brats{year}"
    work = base / "analysis/2026-12-05-combined-test"
    paths = {"original":base/"segmamba-baseline/evaluation/test",
             "light":base/"segmamba-lightweight-decoder2/evaluation/test","combined":work/"test"}
    models = {}
    all_rows = {}
    for name, path in paths.items():
        summary = json.loads((path/"summary.json").read_text())
        assert summary["split"] == "test" and not summary["partial_evaluation"] and not summary["smoke_checkpoint"]
        assert summary["manifest_sha256"] == manifest["sha256"] and summary["n_patients"] == len(cases)
        with (path/"per_patient.csv").open() as stream:
            records = list(csv.DictReader(stream))
        assert sorted(r["patient_id"] for r in records) == cases
        rows = {r["patient_id"]:r for r in records}
        all_rows[name] = rows
        models[name] = {key:summary[key] for key in ("mean_dice","mean_hd95_mm","regions","et_subgroups","checkpoint")}
    assert models["light"]["checkpoint"] == models["combined"]["checkpoint"]
    baseline = all_rows["original"]
    pos = [c for c in cases if int(baseline[c]["ET_target_voxels"]) > 0]
    neg = sorted(set(cases)-set(pos))
    small = sorted(sorted(pos,key=lambda c:(int(baseline[c]["ET_target_voxels"]),c))[:len(pos)//2])
    fields = ("ET_dice","ET_recall","ET_hd95_mm")
    deltas = {}
    for name,rows in all_rows.items():
        assert all(rows[c]["ET_target_voxels"] == baseline[c]["ET_target_voxels"] for c in cases)
        models[name].update(
            empty_positive=[c for c in pos if not int(rows[c]["ET_prediction_voxels"])],
            zero_overlap=[c for c in pos if not float(rows[c]["ET_dice"])],
            negative_voxels={c:int(rows[c]["ET_prediction_voxels"]) for c in neg},
            small_et={field:np.mean([float(rows[c][field]) for c in small]) for field in fields},
        )
    for name in ("original","light"):
        out = work/("vs_"+name)
        compare(argparse.Namespace(baseline=paths[name],candidate=paths["combined"],output_dir=out,draws=10000,seed=42))
        deltas[name] = json.loads((out/"comparison.json").read_text())["paired_deltas"]
        for field in fields:
            scale = 1 if field.endswith("_mm") else 100
            deltas[name]["small_"+field] = paired_interval(
                [scale*(float(all_rows["combined"][c][field])-float(all_rows[name][c][field])) for c in small],10000,42)
    (work/"analysis.json").write_text(json.dumps({"year":year,"n":len(cases),"small_ids":small,
        "n_positive":len(pos),"n_negative":len(neg),"models":models,"combined_minus":deltas},indent=2)+"\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("year",type=int,choices=(2020,2021))
    analyze(parser.parse_args().year)
