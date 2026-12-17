"""Exploratory linkage to archived validation feature probes. No new model runs."""
import csv
import json
import hashlib
from pathlib import Path
import sys
import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
H = BASE/'2026-12-16-BraTS2020原版权重迁移与组合验证'
R = BASE/'2026-12-16-BraTS2020首级序列压缩与残差验证'
T = BASE.parent/'brats2021/2026-12-16-BraTS2021首级共享更新与跳层验证'
L = BASE.parent/'brats2021/2026-12-16-BraTS2021轻量模型组合与跳层验证'


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(root):
    sources = {str(p):digest(p) for p in (HERE/'supplement.txt',Path(__file__))}
    report, rows = {},[]
    def load(p):
        value = digest(p)
        if p.parent!=root:
            hashes = dict(v.split('  ',1)[::-1] for v in (p.parent/'review.sha256').read_text().splitlines())
            assert hashes[p.name]==value
        sources[str(p)]=value
        if p.suffix=='.json':
            return json.loads(p.read_text())
        with p.open() as stream:
            return list(csv.DictReader(stream))
    for name,probe,parent,folder,ref,i,p,ik,pk in [
        ('2020 O',H,'O',root,'O','I','P4','I-O','P4-O'),
        ('2020 E',H,'O',root,'E','EI','EP4','EI-E','EP4-E'),
        ('2020 A',H,'A',R,'G','I','AB','IG','AB-A'),
        ('2021 O',T,'O',T,'G','I','P4','I-G','P4-G'),
        ('2021 A',L,'A',L,'A','AI','AB','AI-A','AB-A')]:
        protocol = load(folder/'protocol.json')
        prior = load(probe/'protocol.json')
        key = 'original' if parent=='O' else 'A'
        assert protocol[key]['sha256']==prior[key]['sha256']
        assert protocol['grid']==prior['grid'] and protocol['cases']==prior['cases']
        ids = protocol['cases']
        measured = load(probe/'probe.json')['patients']
        assert measured==ids[::7 if probe==H else 12]
        features = [r for r in load(probe/'probe.csv') if r['parent']==parent]
        assert len(features)==len(measured)*18
        scores,changes = [load(folder/f) for f in ('paired.csv','changes.csv')]
        others,c2 = [load(probe/f) for f in ('paired.csv','changes.csv')] if folder==R else (scores,changes)
        for table in [scores,changes,others,c2]:
            assert [r['case'] for r in table]==ids
        def diffs(cand,table,f):
            return np.array([float(y[cand+'_'+f])-float(x[ref+'_'+f]) for x,y in zip(scores,table)])
        si = np.array([int(z[ik+'_changed']) for z in changes])
        sp = np.array([int(z[pk+'_changed']) for z in c2])
        di,dp = diffs(i,scores,'macro_dice'),diffs(p,others,'macro_dice')
        hi,hp = diffs(i,scores,'WT_hd95_mm'),diffs(p,others,'WT_hd95_mm')
        updates,volume = [],[]
        for c in measured:
            z = [r for r in features if r['case']==c]
            assert sorted(int(r['window']) for r in z)==list(range(18))
            j = ids.index(c)
            updates.append(100*float(np.median([float(r['update']) for r in z])))
            volume.append(int(si[j]))
            rows.append(dict(condition=name,case=c,update_pct=updates[-1],
                             skip_changed=si[j],p4_changed=sp[j],skip_macro_dice_pp=di[j],
                             p4_macro_dice_pp=dp[j],skip_WT_hd95_mm=hi[j],p4_WT_hd95_mm=hp[j]))
        rho = float(spearmanr(updates,volume)[0])
        omit = [float(spearmanr(np.delete(updates,j),np.delete(volume,j))[0]) for j in range(len(updates))]
        report[name] = dict(n=len(ids),subset=len(measured),update_pct=float(np.median(updates)),
                    probe_skip_changed_median=float(np.median(volume)),rho=rho,loo=[min(omit),max(omit)],
                    skip_changed_median=float(np.median(si)),p4_changed_median=float(np.median(sp)),
                    skip_drops=int(sum(di< -1)),p4_drops=int(sum(dp< -1)),
                    skip_WT_hd95=float(hi.mean()),p4_WT_hd95=float(hp.mean()))
    with (root/'dependency.csv').open('x',newline='') as stream:
        w = csv.DictWriter(stream,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with (root/'dependency.json').open('x') as stream:
        json.dump(dict(sources=sources,conditions=report),stream,indent=2,allow_nan=False)
    for k,v in report.items():
        print(k,v)


if __name__=='__main__':
    main(Path(sys.argv[1]))
