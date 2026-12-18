"""Stacked shares of actual parameter savings, one bar per frozen budget."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Patch

base = Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.right':False,
                     'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,
                     'text.color':'#19344d','axes.labelcolor':'#384e63','xtick.color':'#455f76',
                     'ytick.color':'#455f76','pdf.fonttype':42})
blocks = ['encoder5','decoder5','encoder4','decoder4']
colors = ['#154764','#14807b','#edac52','#c0d4e1']
fig, axes = plt.subplots(1,2,figsize=(12,5))
for year,ax in zip([2020,2021],axes):
    with (base/str(year)/'summary.csv').open() as f:
        rows=list(csv.DictReader(f))
    ax.set_title('BraTS'+str(year),loc='left',fontsize=13,fontweight='bold',pad=9)
    ax.set_xlim(0,100)
    ax.set_ylim(3.55,-.55)
    ax.set_yticks(range(4),[r['budget']+'%' for r in rows])
    ax.get_yticklabels()[1].set_weight('bold')
    ax.set_xticks([])
    ax.tick_params(length=0,pad=8)
    for idx,row in enumerate(rows):
        left=0.
        for j,block in enumerate(blocks):
            v=float(row[block+'_share'])
            ax.barh(idx,v,left=left,color=colors[j],height=.72)
            if v>=6.5:
                ax.text(left+v/2,idx,f'{v:.1f}',ha='center',va='center',fontsize=9.5,
                        color='white' if j<2 else '#19344d',fontweight='bold' if j==0 else 'normal')
            left+=v
        assert abs(left-100)<1e-9
fig.subplots_adjust(left=.066,right=.977,top=.70,bottom=.20,wspace=.18)
fig.text(.03,.895,'Where does V-Auto save parameters?',fontsize=18,fontweight='bold')
fig.text(.03,.828,'Each bar represents 100% of the parameters removed at the indicated network reduction target.',fontsize=11)
fig.legend([Patch(color=x) for x in colors],blocks,loc='lower center',ncol=4,frameon=False,bbox_to_anchor=(.5,.066))
fig.text(.5,.034,'Shares in percent. Segments smaller than 6.5% are shown without labels.',ha='center',fontsize=9,color='#4e667b')
fig.savefig(base/'allocation.png',dpi=150)
fig.savefig(base/'allocation.pdf',metadata={'CreationDate':None})
