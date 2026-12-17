"""Check archived masks, repeated baselines, protocol fingerprints and paired statistics."""
from pathlib import Path
import sys
import numpy as np
import nibabel as nib
from analyze import ROOT, HERE, read, data, digest, table, paired


def main(out):
    main_meta = read(out/'protocol.json')
    ids = main_meta['cases']
    assert main_meta['val']==data.load_manifest(data.DEFAULT_DATA_ROOT/'split_seed42.json')['splits']['val']
    assert len(set(ids))==16 and set(ids)<=set(main_meta['val'])
    db = {c:{} for c in ids}
    checked = 0
    for folder,arms in [('', 'GED'),('local','GL'),('sequence','GIPNT')]:
        root = out/folder
        meta = read(root/'protocol.json')
        rep = read(root/'summary.json')
        for k in ('grid','manifest','A','cases','timed','uuid'):
            assert meta[k]==main_meta[k]
        files = {Path(key).resolve():v for key,v in meta['files'].items()}
        assert files=={Path(key).resolve():v for key,v in main_meta['files'].items()}
        for path in (HERE/'registration.txt',HERE/'run.py'):
            assert files[path]==digest(path)
        if folder:
            assert meta['source']==digest(HERE/(folder+'.py'))
            assert meta['registration']==digest(HERE/(folder+'.txt'))
            assert meta['runner']==digest(HERE/'local.py')
        assert all(digest(HERE/f if f.endswith('.py') else root/f)==val
                   for f,val in rep['sha'].items() if f not in ('score.py','metrics.py'))
        rows = table(root/'paired.csv')
        assert list(rows)==ids
        for i,c in enumerate(ids):
            r = read(root/'runs'/f'{c}.json')
            assert r['case']==c
            assert len(r['runs'])==(2 if i<8 else 1)
            if i<8:
                assert r['orders'][1]==''.join(k for k in r['orders'][0][::-1] if k in arms)
            gt = np.load(data.DEFAULT_CACHE_DIR/c/'label.npy',mmap_mode='r').transpose(1,2,0)
            for k in arms:
                p = np.asarray(nib.load(root/k/f'{c}.nii.gz').dataobj)
                if folder and k=='G':
                    assert np.array_equal(p,np.asarray(nib.load(out/'G'/f'{c}.nii.gz').dataobj))
                metrics = {f[2:]:float(v) for f,v in rows[c].items() if f.startswith(k+'_')}
                matrix = np.bincount((gt*5+p).ravel(),minlength=25).reshape(5,5)
                assert matrix[3].sum()+matrix[:,3].sum()==0
                for name,idx in [('WT',[1,2,4]),('TC',[1,4]),('ET',[4])]:
                    denom = matrix[idx,:].sum()+matrix[:,idx].sum()
                    d = 200*matrix[np.ix_(idx,idx)].sum()/denom if denom else 100
                    assert abs(d-metrics[name+'_dice'])<1e-8
                    assert metrics[name+'_hd95_mm']>=0
                assert matrix[4].sum()==metrics['target'] and matrix[:,4].sum()==metrics['ET_voxels']
                assert np.isclose(metrics['macro_dice'],np.mean([metrics[a+'_dice'] for a in ('WT','TC','ET')]))
                if k in db[c]:
                    assert db[c][k]==metrics
                db[c][k]=metrics
                checked+=1
        raw = [read(root/'runs'/f'{c}.json')['runs'] for c in ids[:8]]
        sec = {k:np.array([sum(t[k]['seconds'] for t in pair)/2 for pair in raw]) for k in arms}
        for k,s in sec.items():
            res = rep['timing'][k]
            assert np.isclose(res['total'],s.sum())
            assert np.isclose(res['paired_vs_G'],np.median(100*(sec['G']-s)/sec['G']))
            assert np.isclose(res['total_vs_G'],100*(1-s.sum()/sec['G'].sum()))
            assert np.isclose(res['p90'],np.percentile(s,90))
            for m in ('macro_dice','macro_hd95_mm'):
                assert np.isclose(rep['all']['quality'][k][m],np.mean([db[c][k][m] for c in ids]))
    old = table(ROOT/'2026-12-16-window-pilot/paired.csv')
    replay = {f:max(abs(db[c]['G'][f]-float(old[c]['G1_'+f])) for c in ids)
              for f in ('macro_dice','macro_hd95_mm','ET_voxels')}
    checks = {a+'-'+b:paired(db,ids,[a,b]) for a,b in [('L','E'),('T','P'),('T','N')]}
    sec = read(out/'sequence/summary.json')
    ratio = sec['timing']['T']['total']/sec['timing']['P']['total']
    ok = not sec['failed']['T'] and ratio<=1.05 and all(checks['T-'+k]['macro_dice']['delta']>0 for k in 'PN')
    data.write_json(out/'audit.json',dict(checked=checked,archive_max_abs=replay,comparisons=checks,time_T_over_P=ratio,
        T_eligible=ok,script=digest(Path(__file__))))
    print(checked,'masks checked',ratio,ok)


if __name__=='__main__':
    main(Path(sys.argv[1]))
