"""Verify a finished TC reference probe against the frozen protocol and raw validation volumes."""
import csv
import json
import random
import sys
import hashlib
from pathlib import Path

import nibabel as nib
import numpy as np

workspace = Path(sys.argv[1]).resolve()
root = workspace / "SegMamba/results/brats2021/analysis"
out = root / "2026-12-11-tc-reference-probe"
baseline_dir = root / "2026-12-08-boundary-pilot/segmamba-baseline-val"
sys.path.insert(0, str(workspace / "common"))
from brats2020.metrics import binary_metrics
from scipy.special import expit

def load(path):
    return json.loads(path.read_text())

def patient_rows(path):
    with path.open() as stream:
        return {row['patient_id']: row for row in csv.DictReader(stream)}

raw = workspace / 'datasets/BraTS2021'
manifest = load(raw / 'split_seed42.json')
protocol = load(out / 'protocol.json')
historical = load(root / '2026-12-11-tc-wt-margin/protocol.json')
report = load(out / 'summary.json')
models = load(out / 'models.json')
for saved in [protocol['checkpoint'], protocol['manifest'], report['per_patient'], report['protocol'], report['frozen_models']]:
    digest = hashlib.sha256()
    with Path(saved['path']).open('rb') as handle:
        for block in iter(lambda: handle.read(2**20), b''):
            digest.update(block)
    assert saved['sha256'] == digest.hexdigest()
assert set(random.Random(20261211).sample(sorted(manifest['splits']['train']), 48)) == set(protocol['train'])
assert set(random.Random(20261212).sample(sorted(historical['discovery']), 24)) == set(protocol['calibrate'])
assert set(protocol['holdout']) == set(historical['holdout'])
patients = set(protocol['train'] + protocol['calibrate'] + protocol['holdout'])
assert len(patients) == 165 and not patients.intersection(manifest['splits']['test'])
old_rows = patient_rows(baseline_dir / 'per_patient.csv')
rows = patient_rows(out / 'per_patient.csv')
assert set(rows) == set(protocol['holdout']) and len(rows) == 93
arms = ('score','local','reference')
for arm in arms:
    calibration = models['calibration'][arm]
    scores = np.mean(calibration['per_calibration_patient_tc_dice'],axis=0)
    np.testing.assert_allclose(scores,calibration['mean_tc_dice'], rtol=0, atol=1e-14)
    best = max(zip(scores, protocol['thresholds']))
    assert best[1] == calibration['threshold']
# Check every change against the raw label and reproduce all patient Dice values.
# Recompute HD95 directly for the first, middle and last held-out IDs.
hd_sample = [protocol['holdout'][i] for i in [0, 46, 92]]
for patient, row in rows.items():
    base = np.asarray(nib.load(str(baseline_dir/'predictions'/(patient+'.nii.gz'))).dataobj)
    label = nib.load(str(raw/manifest['cases'][patient]['label']))
    truth = np.asarray(label.dataobj)
    tc_truth = np.isin(truth,[1,4])
    old_tc = np.isin(base,[1,4])
    edema = np.where(base == 2)
    n = len(edema[0])
    subsets = truth[edema]
    assert float(row['baseline_tc_dice']) == float(old_rows[patient]['TC_dice'])
    assert float(row['baseline_tc_hd95_mm']) == float(old_rows[patient]['TC_hd95_mm'])
    if patient in hd_sample and min(int(row['confident_core_voxels']),int(row['confident_edema_voxels']))>=32:
        with np.load(out/'features'/'holdout'/(patient+'.npz')) as case_features:
            features = case_features['x']
        bins = np.floor(features[:,0].astype(np.float64)/0.1).astype(int)
        rng = np.random.default_rng([42,int(patient.split('_')[-1]),2])
        positive, negative = [], []
        for edge in np.unique(bins[(subsets == 1) | (subsets == 2)]):
            one = np.flatnonzero((bins == edge) & (subsets == 1))
            two = np.flatnonzero((bins == edge) & (subsets == 2))
            size = min(32,len(one),len(two))
            if size:
                positive.extend(rng.choice(one,size,replace=False))
                negative.extend(rng.choice(two,size,replace=False))
        assert len(positive)==int(row['matched_pairs'])
        if positive:
            for arm in arms:
                m = models['fitted']['models'][arm]
                dims = len(m['mean'])
                def probability(indices):
                    return expit(np.sum(((features[indices,:dims]-m['mean'])/m['scale'])*m['coefficients'],axis=1)+m['intercept'])
                a,b=probability(positive),probability(negative)
                np.testing.assert_allclose(np.mean((a>b)+0.5*(a==b)),float(row[arm+'_match']),rtol=0,atol=1e-12)
    with np.load(out/'changes'/(patient+'.npz')) as archive:
        for arm in arms:
            bits = np.unpackbits(archive[arm],bitorder='big')
            assert n <= bits.size < n+8 and not bits[n:].any()
            changed = bits[:n].astype(bool)
            counts = np.bincount(subsets[changed],minlength=5)
            for value, key in [(0,'false_0'),(1,'true_1'),(2,'false_2'),(4,'true_4')]:
                assert counts[value] == int(row[arm+'_added_'+key])
            if min(int(row['confident_core_voxels']),int(row['confident_edema_voxels']))<32:
                assert not changed.any()
            new_tc = old_tc.copy()
            new_tc[edema] = changed
            n_sum = int(new_tc.sum()+tc_truth.sum())
            dice = 2*int(np.count_nonzero(new_tc & tc_truth))/n_sum if n_sum else 1.0
            np.testing.assert_allclose(dice,float(row[arm+'_tc_dice']),rtol=0,atol=1e-14)
            if patient in hd_sample:
                hd = binary_metrics(new_tc,tc_truth,label.header.get_zooms()[:3])['hd95_mm']
                np.testing.assert_allclose(hd,float(row[arm+'_tc_hd95_mm']),rtol=0,atol=1e-12)
for group, selected in [('all',list(rows.values())),('historical_low_tc',[r for r in rows.values() if int(r['historical_low_tc'])])]:
    total = report[group]
    valid = [r for r in selected if int(r['matched_pairs'])]
    paired = np.asarray([100*(float(r['reference_match'])-float(r['local_match'])) for r in valid])
    idx = np.random.default_rng(42).integers(len(paired),size=(10000,len(paired)))
    np.testing.assert_allclose(np.quantile(np.mean(paired[idx],axis=1),[0.025,0.975]),total['reference_minus_local_match_pp']['ci95'],rtol=0,atol=1e-10)
    assert len(selected)==total['patients']
    for arm in arms:
        for field in ['added_tp','added_fp','added_true_1','added_true_4','added_false_2','added_false_0']:
            assert total[arm][field]==sum(int(r[arm+'_'+field]) for r in selected)
        for field in ['tc_dice','tc_hd95_mm','macro_dice','match']:
            values=[float(r[arm+'_'+field]) for r in selected if r[arm+'_'+field]]
            np.testing.assert_allclose(total[arm][field],np.mean(values),rtol=0,atol=1e-12)
print('PASS. Reproduced split and fingerprints, three calibration thresholds, three arms of raw-label TP/FP breakdowns and TC Dice on 93 held-out patients, all and historical-low summary counts/means, and HD95 on three fixed patients per arm.',flush=True)
print('HD95 verification patients:', ', '.join(hd_sample))
