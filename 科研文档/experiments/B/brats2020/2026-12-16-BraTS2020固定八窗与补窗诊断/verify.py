"""Independent checks on per-patient results and window geometry; no CUDA required."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import nibabel as nib
import numpy as np

HERE = Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_text())


def rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check_masks(root, records, methods):
    count = 0
    for row in records:
        c = row['case']
        gt = np.load(Path('../datasets/cache/BraTS2020')/c/'label.npy',mmap_mode='r').transpose(1,2,0)
        for method in methods:
            pred = np.asarray(nib.load(root/method/(c+'.nii.gz')).dataobj)
            assert pred.shape==gt.shape==(240,240,155)
            # Confusion matrix over original class labels.
            mat = np.bincount((gt.astype('uint8')*5+pred.astype('uint8')).ravel(),
                              minlength=25).reshape(5,5)
            assert mat[3].sum()+mat[:,3].sum()==0
            assert mat[:,4].sum()==int(row[method+'_ET_voxels'])
            for name,idx in [('WT',[1,2,4]),('TC',[1,4]),('ET',[4])]:
                denom = mat[idx,:].sum()+mat[:,idx].sum()
                dice = 200*mat[np.ix_(idx,idx)].sum()/denom if denom else 100.
                assert abs(dice-float(row[method+'_'+name+'_dice']))<1e-8
            count += 1
    return count


def main(out):
    nested = out/'nested'
    prot, sub = read(out/'protocol.json'), read(nested/'protocol.json')
    f = read(out/'summary.json')
    g = read(nested/'summary.json')
    assert sub['script']==digest(HERE/'nested.py')
    for name in ['pilot.py','registration.txt']:
        assert prot['files'][name]==sub['files'][name]==digest(HERE/name)
    assert prot['manifest']==sub['manifest'] and prot['original']==sub['original']
    a,b = rows(out/'paired.csv'), rows(nested/'validation.csv')
    assert [r['case'] for r in a]==prot['val']
    assert [r['case'] for r in b]==prot['trigger']+prot['control']
    assert [c for c in prot['val'] if c not in prot['trigger']][::7]==prot['control']
    assert not set(prot['train'])&set(prot['val'])
    checked = check_masks(out,a,['G3'])+check_masks(nested,b,['first','full'])
    for k in ('G0','G1','G2','G3'):
        for m in ('dice','hd95_mm'):
            values = [[float(r[f'{k}_{reg}_{m}']) for reg in ('WT','TC','ET')] for r in a]
            assert abs(np.mean(values)-f['all55'][k]['macro_'+m])<1e-8
    for r in b:
        case = read(nested/'runs'/(r['case']+'.json'))
        assert len(set(map(tuple,case['grid'])))==18
        assert len(case['split_indices'])==2
    for c in prot['train']:
        rec = read(nested/'runs'/(c+'.json'))
        grid = np.array(rec['grid'][8:])
        mid = (grid.max(0)+grid.min(0))//2
        cross = (grid[:,1]==mid[1])&((grid[:,2]!=mid[2])|(grid[:,0]==0))
        assert rec['split_indices']==[np.flatnonzero(cross).tolist(),[0,1,2,3,4]]
        for region,z in rec['regions'].items():
            assert 0<=z['target']<=z['roi']
            for key in ('cross','depth'):
                part = z[key]
                assert 0<=part['improved']<=part['covered']<=z['roi']
                assert 0<=part['harm_improved']<=z['harm']
    assert read(nested/'runs'/(prot['trigger'][0]+'.json'))['monai_check']
    history = {r['case']:r for r in a}
    for metric in ('macro_dice','macro_hd95_mm'):
        total = sum(float(r['G2_'+metric]) for r in a)
        delta = sum(float(r['full_'+metric])-float(history[r['case']]['G2_'+metric])
                    for r in b if r['group']=='trigger')
        assert abs((total+delta)/55-g['simulation']['sim'][metric])<1e-9
    extra = out/'followup'
    if (extra/'validation.csv').exists():
        companion = read(extra/'protocol.json')
        assert companion['A']==prot['A']
        for name in ['nested.py','followup.py','followup.txt']:
            assert companion['files'][name]==digest(HERE/name)
        extra_rows = rows(extra/'validation.csv')
        assert [r['case'] for r in extra_rows]==[r['case'] for r in b]
        checked += check_masks(extra,extra_rows,['first','full'])
        checked += check_masks(extra,extra_rows[:7],['matched'])
        for r in extra_rows:
            c = r['case']
            assert np.array_equal(nib.load(out/'G3'/f'{c}.nii.gz').dataobj,
                                  nib.load(extra/'first'/f'{c}.nii.gz').dataobj)
    print('OK',checked,'predictions',len(prot['train']),'train records')


if __name__=='__main__':
    main(Path(sys.argv[1]))
