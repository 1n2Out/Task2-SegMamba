"""Direct array equality for cross-year candidate pairs. Validation images only."""
from pathlib import Path
import csv,json
import numpy as np
import nibabel as nib

out=Path(__file__).resolve().parent
roots={y:Path('../datasets')/f'BraTS{y}' for y in [2020,2021]}
manifests={y:json.loads((root/'split_seed42.json').read_text()) for y,root in roots.items()}
rows=list(csv.DictReader((out/'exact_matches.csv').open()))
for y in roots:
    assert len(set(x[f'case{y}'] for x in rows))==len(rows)
    assert all(x[f'case{y}'] in manifests[y]['splits']['val'] for x in rows)
for x in rows:
    for m in ['t1','t1ce','t2','flair']:
        a,b=[nib.load(root/manifests[y]['cases'][x[f'case{y}']]['images'][m]) for y,root in roots.items()]
        assert np.array_equal(a.affine,b.affine)
        assert np.array_equal(np.asarray(a.dataobj),np.asarray(b.dataobj))
    print(x['case2020'],x['case2021'],'affine and all 4 channels identical')
print('Verified',len(rows),'one-to-one matches')
