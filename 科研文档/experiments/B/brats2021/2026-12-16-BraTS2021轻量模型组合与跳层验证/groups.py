"""Freeze validation-only input lists from the previous development analyses."""
import csv
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path('../common').resolve()))
from brats2021 import data

HERE = Path(__file__).resolve().parent
ANALYSIS = Path('results/brats2021/analysis')
OVERLAP = HERE.parent.parent/'brats2020/2026-12-15-BraTS2020预测熵跨年复核/overlap/summary.json'
ARMS = ['O','A','AB','AI']
PAIRS = [('AB','A'),('AI','A'),('AB','AI'),('A','O'),('AB','O'),('AI','O')]


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get_groups():
    manifest = data.load_manifest(data.DEFAULT_DATA_ROOT/'split_seed42.json')
    ids = manifest['splits']['val']
    a = ANALYSIS/'2026-12-05-lightweight-decoder2/val_statistics.json'
    b = ANALYSIS/'2026-12-11-tc-wt-margin/protocol.json'
    table = ANALYSIS/'2026-12-15-window-budget/paired_patients.csv'
    with table.open() as f:
        prev = {r['patient_id']:r for r in csv.DictReader(f)}
    assert list(prev)==ids and len(ids)==187
    positive = [c for c in ids if int(prev[c]['orig_ET_target_voxels'])>0]
    small = sorted(read(a)['small_et_ids'])
    low = sorted(read(b)['low_tc'])
    assert sorted(sorted(positive,key=lambda c:int(prev[c]['orig_ET_target_voxels']))[:90])==small
    assert sorted(sorted(ids,key=lambda c:float(prev[c]['orig_TC_dice']))[:37])==low
    overlap = read(OVERLAP)
    assert manifest['sha256']==overlap['manifests']['2021']['manifest_sha256']
    shared = sorted(c for _,c in overlap['exact_cases'])
    clean = [c for c in ids if c not in shared]
    assert len(clean)==180 and len(set(shared))==7 and len(positive)==181
    return dict(manifest=manifest['sha256'],val=ids,positive=positive,small=small,low=low,
                overlap=shared,without_overlap=clean,repeated=ids[::11][:16],
                files={str(p):digest(p) for p in (a,b,table,OVERLAP,HERE/'registration.txt',Path(__file__).resolve())})


if __name__=='__main__':
    data.write_json(HERE/'groups.json',get_groups())
