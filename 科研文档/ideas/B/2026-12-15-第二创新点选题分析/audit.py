"""Read-only retrospective checks on validation data. Prints aggregate JSON to stdout."""
import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[4]
REGIONS = ('WT', 'TC', 'ET')


def read(path, key='patient_id'):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    out = {row[key]: row for row in rows}
    assert len(out) == len(rows)
    return out


def checkpoint(folder):
    path = folder / 'segmamba-lightweight-decoder2/best.pth'
    data = torch.load(path, map_location='cpu', weights_only=True)['model']
    counts = {}
    for k, v in data.items():
        if k.startswith(('encoder5.layer.conv1.', 'encoder5.layer.conv2.')):
            continue
        name = '.'.join(k.split('.')[:3]) if k.startswith('vit.') else k.split('.')[0]
        counts[name] = counts.get(name, 0) + v.numel()
    total = sum(counts.values())
    assert total == 43327300
    mat = data['decoder2.upsample.weight'].movedim(1, 0).double().reshape(48, 24, 8)
    avg = mat.mean(-1, keepdim=True)
    def top4_energy(w):
        s2 = torch.linalg.svdvals(w.flatten(1)).square()
        return (s2[:4].sum() / s2.sum()).item()
    return dict(parameters=total, groups=counts,
                large_fraction=sum(counts[k] for k in ('decoder5','encoder4','vit.gscs.3')) / total,
                phase_average_fraction=(8 * avg.square().sum() / mat.square().sum()).item(),
                full_top4=top4_energy(mat), average_top4=top4_energy(avg),
                residual_top4=top4_energy(mat-avg))


def compare_masks(case, year, old_path, e2_path, ref, sparse):
    folder = ROOT.parent / 'datasets/cache' / f'BraTS{year}' / case
    affine = json.loads((folder / 'metadata.json').read_text())['affine']
    gt = np.load(folder / 'label.npy', mmap_mode='r').transpose(1, 2, 0)
    masks = []
    for path in (old_path, e2_path):
        nii = nib.load(path / f'{case}.nii.gz')
        assert nii.shape == gt.shape and np.allclose(nii.affine, affine)
        masks.append(np.asarray(nii.dataobj))
    # Exclude only voxels that are background in all three masks.
    keep = (gt != 0) | (masks[0] != 0) | (masks[1] != 0)
    y, dense, eight = [x[keep] for x in (gt, *masks)]
    changes = []
    for j, region in enumerate((lambda x:x!=0, lambda x:(x==1)|(x==4), lambda x:x==4)):
        g, d, e = map(region, (y, dense, eight))
        for pred, target in ((d,ref[j]), (e,sparse[j])):
            denom = int(g.sum()+pred.sum())
            dice = 200 * int((pred & g).sum()) / denom if denom else 100.
            assert abs(dice-target) < 1e-6, (case,j,dice,target)
        changes.append([int(((d==g)&(e!=g)).sum()), int(((e==g)&(d!=g)).sum())])
    return changes


def audit(year):
    folder = ROOT / f'results/brats{year}'
    d = folder / 'analysis'
    if year == 2020:
        a = read(d/'2026-12-04-original-encoder5-bypass/statistics/paired_patients.csv')
        b = read(d/'2026-12-15-adaptive-inference/paired.csv','case')
        o = a
        old_path = d/'2026-12-02-small-et-val/baseline/predictions'
        e2_path = d/'2026-12-15-entropy-transfer/E2'
    else:
        a = read(d/'2026-12-05-lightweight-decoder2/accuracy/validation/per_patient.csv')
        b = read(d/'2026-12-15-window-budget/paired_patients.csv')
        o = read(folder/'segmamba-baseline/validation/epoch_100/per_patient.csv')
        old_path = d/'2026-12-08-boundary-pilot/segmamba-baseline-val/predictions'
        e2_path = d/'2026-12-15-window-budget/E2'
    assert a.keys() == b.keys() == o.keys()
    cases = sorted(a)
    assert len(cases) == (55 if year==2020 else 187)
    def scores(table, prefix, scale=100):
        return np.array([[float(table[i][prefix+r+'_dice'])*scale for r in REGIONS] for i in cases])
    old = scores(o,'original_' if year==2020 else '')
    base = scores(b,'orig_',1 if year==2020 else 100)
    combined = scores(a,'both_' if year==2020 else '')
    eight = scores(b,'E2_',1 if year==2020 else 100)
    assert np.allclose(old,base,rtol=0,atol=1e-8)
    change_a, change_e = (combined-base).mean(1), (eight-base).mean(1)
    m, n = change_a < -1, change_e < -1
    out = dict(patients=len(cases), A_drop=int(m.sum()), E2_drop=int(n.sum()),
               both_drop=int((m&n).sum()), E2_gain=int((change_e>1).sum()),
               E2_delta_pp=float(change_e.mean()), A_delta_pp=float(change_a.mean()),
               E2_drop_contribution_pp=float(change_e[n].sum()/len(n)),
               remaining_contribution_pp=float(change_e[~n].sum()/len(n)),
               weights=checkpoint(folder))
    changes = np.array([compare_masks(case,year,old_path,e2_path,base[i],eight[i])
                        for i,case in enumerate(cases)])
    out['voxels_only_18_correct_then_only_8_correct'] = dict(zip(REGIONS, changes.sum(0).tolist()))
    if year == 2021:
        grids = [json.loads((e2_path.parent/f'{case}.json').read_text())['runs']['E2'] for case in cases]
        volumes = [155*(x2-x1)*(y2-y1) for x1,x2,y1,y2 in (r['box'] for r in grids)]
        out['E2_repeated_fraction'] = 1-float(np.mean(volumes))/(8*128**3)
        out['odd_xy_start_cases'] = sum(any(x%2 or y%2 for z,x,y in r['grid']) for r in grids)
    return out


if __name__ == '__main__':
    torch.set_num_threads(2)
    print(json.dumps({year: audit(year) for year in (2020,2021)}, indent=2))
