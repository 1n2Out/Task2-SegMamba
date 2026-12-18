"""Exploratory label agreement with the uncompressed parent, separate from task quality."""
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

from study import sha,rows,read
from aggregate import export,dump


def measure(folder):
    meta = read(folder/'protocol.json')
    doc = read(folder/'summary.json')
    audit = read(folder/'audit.json')
    assert audit['summary']==sha(folder/'summary.json') and doc['mode']==meta['mode']
    y,b = doc['year'],doc['budget']
    root = Path(doc['root'])
    assert audit['run']==root.name==meta['run'] and meta['split']=='val'
    assert sha(root/'protocol.json')==sha(folder/'protocol.json')
    arms = [k for k in meta['methods'] if k!='O']
    hashes = {n:h for h,n in (s.split('  ',1) for s in (folder/'outputs.sha256').read_text().splitlines())}
    changes = rows(folder/'changes.csv')
    paired = rows(folder/'paired.csv')
    ids = [s['case'] for s in changes]
    assert ids==[s['case'] for s in paired]==meta['cases'] and len(set(ids))==(55 if y==2020 else 187)

    # Recompute changed multiclass labels without using the score code or any target data.
    def pred(method,case):
        f = root/method/(case+'.nii.gz')
        assert sha(f)==hashes[str(f.relative_to(root))]
        return np.asarray(nib.load(f).dataobj)

    def delta(row,key):
        return int(row[key+'_corrected'])-int(row[key+'_damaged'])

    for row in changes:
        ref = pred('O',row['case'])
        for k in arms:
            p = pred(k,row['case'])
            assert p.shape==ref.shape
            key = k+'-O'
            diff = np.count_nonzero(p!=ref)
            assert diff==int(row[key+'_changed'])
            assert diff==sum(int(row[key+'_'+f]) for f in ('corrected','damaged','both_wrong'))
            if 'V-Auto-'+k+'_changed' in row:
                assert delta(row,'V-Auto-'+k)==delta(row,'V-Auto-O')-delta(row,key)
    observed = {k:np.array([int(s[k+'-O_changed']) for s in changes]) for k in arms}
    stats = []
    for k in arms:
        count = observed[k]
        dice = np.array([float(s[k+'_macro_dice'])-float(s['O_macro_dice']) for s in paired])
        assert abs(dice.mean()-doc['quality']['all']['pairs'][k+'-O']['macro_dice']['mean'])<1.e-10
        fields = ['corrected','damaged','both_wrong']
        totals = {f:sum(int(r[k+'-O_'+f]) for r in changes) for f in fields}
        assert count.sum()==sum(totals.values())
        change = observed['V-Auto']-count
        stats.append(dict(year=y,budget=b,mode=meta['mode'],method=k,n=len(ids),
            changed_median=float(np.median(count)),changed_p90=float(np.percentile(count,90)),
            changed_max=int(max(count)),case_max=ids[count.argmax()],changed_total=int(count.sum()),
            **totals,macro_dice_pp=dice.mean(),mean_abs_macro_dice_pp=np.abs(dice).mean(),
            auto_fewer=int(sum(change<0)),equal=int(sum(change==0)),auto_more=int(sum(change>0)),
            auto_minus_method_paired_median=float(np.median(change))))
    return stats,dict(year=y,budget=b,mode=meta['mode'],run=meta['run'],comparison_count=len(ids)*len(arms),
        checked_masks=len(ids)*len(meta['methods']),files={p:sha(folder/p) for p in
        ['summary.json','audit.json','outputs.sha256','changes.csv','paired.csv','protocol.json']})


def main(output,folders):
    data,checks = [],[]
    for folder in folders:
        group,review = measure(folder)
        data.extend(group)
        checks.append(review)
        print(review['year'],review['budget'],review['checked_masks'],flush=True)
    assert len(set((r['year'],r['budget']) for r in checks))==len(checks)
    assert len(set(r['mode'] for r in checks))==1
    export(output/'agreement.csv',data)
    dump(output/'agreement_audit.json',dict(code=sha(Path(__file__)),checked=checks,
        convention='Mutually exclusive whole-volume labels, within-run comparison to O. Post hoc, descriptive.'))


if __name__=='__main__':
    main(Path(sys.argv[1]),list(map(Path,sys.argv[2:])))
