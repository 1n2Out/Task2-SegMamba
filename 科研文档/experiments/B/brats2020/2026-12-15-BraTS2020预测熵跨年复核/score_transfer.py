"""Score locked validation choices. Run after infer_transfer.py has finished."""
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import sys

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path('../common').resolve()))
from brats2020 import data, metrics

HERE = Path(__file__).resolve().parent
BASE = Path('results/brats2020/analysis/2026-12-02-small-et-val/baseline')
CUTOFF = 0.5354811841486439
KEYS = [r+'_'+m for m in ('dice','hd95_mm') for r in ('macro','WT','TC','ET')]


def read(path):
    return json.loads(path.read_text())


def table(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score_one(args):
    out, entry, ref = args
    case = entry['case']
    gt = np.load(data.DEFAULT_CACHE_DIR/case/'label.npy', mmap_mode='r').transpose(1,2,0)
    meta = read(data.DEFAULT_CACHE_DIR/case/'metadata.json')
    row = dict(entry, ET_target=int(np.count_nonzero(gt == 4)))
    assert row['ET_target'] == int(ref['ET_target_voxels'])
    for name, folder in [('orig', BASE/'predictions'), ('E2', out/'E2')]:
        obj = nib.load(folder/f'{case}.nii.gz')
        assert np.allclose(obj.affine, meta['affine']) and obj.shape == gt.shape
        label = np.asarray(obj.dataobj)
        scores = metrics.evaluate_regions(label, gt, meta['spacing_xyz_mm'])
        count = int(np.count_nonzero(label == 4))
        row[name+'_ET_voxels'] = count
        if name == 'orig':
            assert count == int(ref['ET_prediction_voxels'])
            for region in scores:
                for key, value in scores[region].items():
                    assert abs(value-float(ref[region+'_'+key])) < 1e-12, case
        else:
            assert count == int(entry['R1']) and np.count_nonzero(label) == int(entry['WT'])
        for key in ('dice','hd95_mm'):
            values = []
            for region in ('WT','TC','ET'):
                value = scores[region][key] * (100 if key=='dice' else 1)
                row[name+'_'+region+'_'+key] = value
                values.append(value)
            row[name+'_macro_'+key] = float(np.mean(values))
    row['gain_pp'] = row['orig_macro_dice'] - row['E2_macro_dice']
    row['hd_change_mm'] = row['orig_macro_hd95_mm'] - row['E2_macro_hd95_mm']
    return row


def analyze(rows, overlap):
    def col(key):
        return np.array([float(r[key]) for r in rows])
    n = len(rows)
    ids = np.array([r['case'] for r in rows])
    positive = col('ET_target') > 0
    keep = ~np.isin(ids, list(overlap))
    all_cases = np.ones(n, dtype=bool)
    d, h = col('gain_pp'), col('hd_change_mm')
    def report(take, include=all_cases):
        selected = include & take
        size = int(include.sum())
        def mixed(key):
            return np.where(take, col('orig_'+key), col('E2_'+key))
        pred, et = mixed('ET_voxels'), mixed('ET_dice')
        fp = include & ~positive & (pred>0)
        return dict(n=size, selected=int(selected.sum()), improved=int((selected & (d>0)).sum()),
                    worse=int((selected & (d<0)).sum()), hurt_gt1=int((selected & (d < -1)).sum()),
                    hit_gt1=int((selected & (d>1)).sum()), total_gt1=int((include & (d>1)).sum()),
                    gain_pp=float(d[selected].sum()/size), hd_change_mm=float(h[selected].sum()/size),
                    levels={key:float(mixed(key)[include].mean()) for key in KEYS},
                    et_negative=int((include & ~positive).sum()), et_fp_ids=ids[fp].tolist(),
                    et_fp_voxels=int(pred[fp].sum()), et_positive=int((positive & include).sum()),
                    et_blank=int((positive & include & (pred==0)).sum()),
                    et_zero_nonempty=int((positive & include & (pred>0) & (et==0)).sum()),
                    et_positive_dice=float(et[positive & include].mean()))
    def compare(sel, r1, include, prob):
        return dict(R2=report(sel, include), R1=report(r1, include),
                    R0_gain_pp=float(d[include].mean()*prob), R0_hd_change_mm=float(h[include].mean()*prob))
    result = dict(n=n, units='Dice levels %, gains pp, HD95 mm', threshold=CUTOFF,
                  overlap_ids=ids[~keep].tolist(), original=report(all_cases), E2=report(~all_cases),
                  R2_quantiles=np.percentile(col('R2'),[0,50,90,100]).tolist(),
                  grids_shared=int(col('shared').sum()))
    for mode in ('main','five'):
        sel, r1 = (col(k+'_'+mode).astype(bool) for k in ('R2','R1'))
        k = int(sel.sum())
        assert k == r1.sum()
        assert np.array_equal(sel, col('R2')>=CUTOFF if mode=='main' else col('R2_rank')<=5)
        assert np.array_equal(r1, col('R1_rank')<=k)
        r = dict(k=k, avg_windows=8+18*k/n, selected_ids=ids[sel].tolist(),
                 full=compare(sel, r1, all_cases, k/n), positive=compare(sel, r1, positive, k/n),
                 nonoverlap_fixed=compare(sel, r1, keep, k/n))
        if k:
            top = int(np.argmax(np.where(sel,d,-np.inf)))
            r['largest'] = ids[top]
            r['without_largest'] = compare(sel, r1, ids!=ids[top], k/n)
        # Supplementary matched-budget check on the remaining subjects.
        m = int((sel & keep).sum())
        ix = np.flatnonzero(keep)
        matched = np.zeros(n, dtype=bool)
        matched[ix[np.argsort(col('R1_rank')[ix])[:m]]] = True
        r['nonoverlap_matched'] = compare(sel, matched, keep, m/len(ix))
        result[mode] = r
    return result


def main(out):
    protocol, lock = read(out/'protocol.json'), read(out/'locked.json')
    assert sha(out/'selection.csv') == lock['selection_sha256']
    assert sha(HERE/'registration.txt') == protocol['registration']
    assert sha(BASE/'per_patient.csv') == protocol['baseline_csv']
    assert lock['threshold'] == protocol['threshold'] == CUTOFF
    manifest = data.load_manifest(data.DEFAULT_DATA_ROOT/'split_seed42.json')
    ids = manifest['splits']['val']
    choices = table(out/'selection.csv')
    assert len(ids) == len(set(ids)) == 55
    assert ids == protocol['cases'] == [r['case'] for r in choices]
    assert protocol['manifest'] == manifest['sha256']
    assert lock['triggered'] == sum(int(r['R2_main']) for r in choices)
    for key, sign in [('R1',1), ('R2',-1)]:
        ranked = sorted(choices, key=lambda r:(sign*float(r[key]), r['case']))
        assert all(int(r[key+'_rank']) == i for i,r in enumerate(ranked,1))
    audit = read(out/'overlap/summary.json')
    assert audit['manifests']['2020']['manifest_sha256'] == protocol['manifest']
    overlap = {c for c,_ in audit['exact_cases']}
    assert len(overlap) == 7 and overlap.issubset(ids)
    baseline = {r['patient_id']: r for r in table(BASE/'per_patient.csv')}
    assert set(baseline) == set(ids)
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(score_one, [(out, item, baseline[item['case']]) for item in choices]))
    with (out/'paired.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = analyze(rows, overlap)
    data.write_json(out/'summary.json', result)
    print('Checked all', len(rows), 'predictions against locked risks and reference metrics')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
