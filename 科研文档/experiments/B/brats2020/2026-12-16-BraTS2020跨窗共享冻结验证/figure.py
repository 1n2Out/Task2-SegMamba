"""Plot paired effects from archived tables. Run after copying the CSV and JSON files."""
from pathlib import Path
import csv
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
pairs = {}
stats = {}
for prefix,arms in [('', 'ED'),('local-', 'L'),('sequence-', 'IPNT')]:
    with (root/(prefix+'paired.csv')).open() as f:
        rows = list(csv.DictReader(f))
    report = json.loads((root/(prefix+'summary.json')).read_text())
    for k in arms:
        pairs[k] = np.array([float(r[k+'_macro_dice'])-float(r['G_macro_dice']) for r in rows])
        stats[k] = report['timing'][k]
        assert len(pairs[k])==16 and stats[k]['n']==8

fig,(ax,bx) = plt.subplots(1,2,figsize=(11.5,5.5),gridspec_kw={'width_ratios':[1,1.55]})
fig.subplots_adjust(left=.18,right=.97,bottom=.19,top=.81,wspace=.13)
fig.text(.025,.925,'BraTS2020   /   Frozen A   /   18 windows',weight='bold',fontsize=16,color='#152944')
fig.text(.025,.87,'Each method vs. its own GPU baseline     •     Validation only     •     Enriched sample',color='#435066')
labels=['E   Global encoder','D   Global decoder','L   Local statistics','I   Skip stage 1','P   Pair pooling','N   Norm pruning','T   Adaptive split']
y=np.array([6.4,5.4,4.4,3,2,1,0])
for a in (ax,bx):
    a.set_ylim(-.55,7.1)
    a.set_axisbelow(True)
    a.grid(axis='x',lw=.6,color='#dee4ed')
    a.spines[['top','right','left']].set_visible(False)
    a.tick_params(axis='both',length=0,pad=6)
    a.axhline(3.7,lw=.8,color='#c5d1de')
ax.set_yticks(y,labels)
bx.set_yticks([])
ax.set_xlim(0,39)
ax.set_xticks([0,10,20,30])
ax.set_xlabel('Paired median latency reduction (%)',labelpad=11)
bx.set_xlabel('Change in macro Dice (percentage points)',labelpad=11)
ax.set_title('8 timed cases',loc='left',fontsize=11,weight='bold')
bx.set_title('16 paired cases',loc='left',fontsize=11,weight='bold')
bx.axvline(0,color='#142d45',lw=1)
bx.axvline(-1,color='#b7432c',lw=1,ls='--')
for i,k in enumerate('EDLIPNT'):
    color='#166e73' if i<3 else '#335caa'
    v=stats[k]['paired_vs_G']
    ax.barh(y[i],v,color=color,height=.47)
    ax.text(v+.65,y[i],f'{v:.1f}',va='center',fontsize=9)
    x=pairs[k]
    jitter=np.linspace(-.22,.22,len(x))[np.argsort(np.argsort(x))]
    bx.scatter(x,y[i]+jitter,s=23,c=np.where(x < -1,'#c1452c',color),alpha=.73,linewidths=0)
    bx.scatter(x.mean(),y[i],s=45,c='#122134',marker='D',edgecolor='white',lw=.7,zorder=5)
fig.text(.18,.035,'Dots show patients. Red indicates a loss over 1 point. Diamonds show patient means.',fontsize=9,color='#435066')
fig.savefig(root/'effects.png',dpi=160)
