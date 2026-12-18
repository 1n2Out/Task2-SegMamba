"""Energy vs rank, common y scale and physical rank per panel."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

base = Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.right':False,
                     'axes.spines.top':False,'axes.spines.left':False,'axes.edgecolor':'#becbd1',
                     'text.color':'#19344d','axes.labelcolor':'#384e63','xtick.color':'#455f76',
                     'ytick.color':'#455f76','pdf.fonttype':42})
colors = ['#007c82','#d76524']
fig,axes = plt.subplots(2,4,figsize=(13.6,6.6),sharey=True)
for j,year in enumerate([2020,2021]):
    with (base/str(year)/'spectra.csv').open() as f:
        spectra = list(csv.DictReader(f))
    with (base/str(year)/'summary.csv').open() as f:
        sums = list(csv.DictReader(f))
    for i,s in enumerate(sums):
        ax = axes[i%2,i//2]
        e = [100*float(r['energy']) for r in spectra if r['layer']==s['layer']]
        n = len(e)
        if not j:
            ax.set_xlim(0,n)
            ax.set_ylim(0,103)
            ax.set_xticks([0,n//4,n//2,3*n//4,n])
            ax.set_yticks([0,25,50,75,95])
            ax.grid(axis='y',color='#dae6eb',lw=.65)
            ax.axhline(95,ls='--',color='#95a8b8',lw=1)
            ax.tick_params(length=0,pad=5)
            ax.set_title(s['layer'].split('.')[0]+'  /  conv '+str(i%2+1),
                         loc='left',fontweight='bold',fontsize=11,pad=9)
        ax.plot(range(1,n+1),e,color=colors[j],lw=2,ls=['-','--'][j])
        r = int(s['r95'])
        ax.scatter([r],[e[r-1]],color=colors[j],s=28,marker=['o','D'][j],
                   edgecolor='white',linewidth=.6,zorder=4)
        ax.text(.95,.28-.12*j,f'{year}    r95 = {r}',transform=ax.transAxes,
                ha='right',color=colors[j],fontsize=9.5,fontweight='bold')
fig.subplots_adjust(left=.068,right=.972,top=.782,bottom=.133,wspace=.20,hspace=.4)
fig.text(.045,.916,'SegMamba   /   Layer response spectra',fontsize=19,fontweight='bold')
fig.text(.045,.863,'Within-window centering    |    8 training subjects per year    |    18 windows per subject    |    Markers show the first rank reaching 95% energy',fontsize=10)
fig.text(.014,.46,'Cumulative energy (%)',rotation=90,va='center',fontsize=11)
fig.text(.52,.038,'Retained rank (channels)',ha='center',fontsize=11)
fig.legend([Line2D([0],[0],color=c,marker=m,ls=l,lw=2) for c,m,l in zip(colors,'oD',['-','--'])],
           ['BraTS2020','BraTS2021'],loc='upper right',bbox_to_anchor=(.98,.972),ncol=2,frameon=False)
fig.savefig(base/'energy.png',dpi=160)
fig.savefig(base/'energy.pdf',metadata={'CreationDate':None})
