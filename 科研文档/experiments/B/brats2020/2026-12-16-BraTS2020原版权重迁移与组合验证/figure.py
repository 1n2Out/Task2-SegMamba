"""Render from the archived tables. Pass the output folder as an argument."""
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import NullLocator
import numpy as np


def font(size,bold=False):
    tag = 'Bold' if bold else 'Regular'
    return FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-'+tag+'.ttc',size=size)


def figure(root):
    s = json.loads((root/'summary.json').read_text())
    with (root/'changes.csv').open() as f:
        changes = list(csv.DictReader(f))
    assert len(changes)==55
    navy,green,amber = '#304f71','#00786b','#bc5026'
    ink,muted,line = '#102a43','#435e76','#dae4eb'
    plt.rcParams.update({'text.color':ink,'xtick.color':muted,'ytick.color':ink,'axes.edgecolor':line})
    fig,axs = plt.subplots(2,2,figsize=(13.2,8.6))
    fig.subplots_adjust(left=.108,right=.964,bottom=.15,top=.815,wspace=.36,hspace=.65)
    fig.text(.036,.933,'首级共享更新在两套冻结权重上的表现',fontproperties=font(20,True))
    fig.text(.036,.882,'BraTS2020 验证集 55 人    /    每卷 18 窗，同一张 A100    /    B 表示保留原分辨率残差的 P4',color=muted,fontproperties=font(12))
    for ax,title in zip(axs.flat,['a   整卷延迟中位数（秒）','b   相对各自完整扫描的改判体素数',
                                  'c   宏 Dice 配对均差（百分点）','d   宏 HD95 配对均差（mm）']):
        ax.set_title(title,loc='left',pad=16,fontproperties=font(13,True))
        ax.grid(axis='x',color=line,lw=.8)
        ax.set_axisbelow(True)
        ax.spines[['top','left','right']].set_visible(False)
        ax.tick_params(axis='y',length=0,pad=9)
    ax = axs[0,0]
    times = s['time']['first']['levels']
    for j,k in enumerate(['O','A','B','AB','D','AD']):
        v = times[k]['median']
        color = [navy,navy,green,green,amber,amber][j]
        ax.barh(j,v,height=.60,color=color)
        ax.text(v+.05,j,f'{v:.3f}',ha='left',va='center',fontsize=10,color=ink)
    ax.set_yticks(range(6),['原版','A','B','A+B','原版+D4','A+D4'],fontproperties=font(11))
    ax.set_xlim(0, max(t['median'] for t in times.values())*1.2)
    ax.invert_yaxis()
    ax = axs[0,1]
    ax.set_xscale('log')
    ax.xaxis.set_minor_locator(NullLocator())
    xmax=1
    rng = np.random.default_rng(42)
    for j,k in enumerate(['B-O','D-O','AB-A','AD-A']):
        v = np.array([int(r[k+'_changed']) for r in changes])
        color = [green,amber][j%2]
        coord = 1+v
        xmax=max(xmax,coord.max())
        ax.scatter(coord,j+rng.uniform(-.19,.19,len(v)),color=color,alpha=.50,s=15,lw=0)
        center = np.median(coord)
        ax.plot([center,center],[j-.26,j+.26],color=ink,lw=2)
        ax.text(center,j-.30,f'{center-1:,.0f}',ha='center',va='bottom',fontsize=10,color=ink)
    ticks = [0,10,100,1000,10000]
    ax.set_xticks([x+1 for x in ticks],[f'{x:,}' for x in ticks])
    ax.set_xlim(.85,max(11000,xmax*1.25))
    ax.set_ylim(3.5,-.8)
    ax.set_yticks(range(4),['B','原版+D4','A+B','A+D4'],fontproperties=font(11))
    pairs = ['B-O','AB-A','A-O','AB-O','B-D','AB-AD']
    for ax,field in zip(axs[1],['macro_dice','macro_hd95_mm']):
        ax.axvline(0,color=muted,lw=1,alpha=.7)
        for j,k in enumerate(pairs):
            e = s['all']['pairs'][k][field]
            lo,hi = e['ci95']
            color = [green,green,navy,navy,amber,amber][j]
            ax.plot([lo,hi],[j,j],color=color,lw=2.3)
            ax.scatter(e['mean'],j,s=48,c=color,zorder=4,edgecolor='white',linewidth=.8)
            if field=='macro_hd95_mm':
                ax.scatter(s['sensitivity']['086'][k][field],j+.16,s=35,marker='D',
                           facecolor='white',edgecolor=ink,zorder=5)
        ax.set_ylim(5.62,-.55)
        ax.set_yticks(range(6),['B − 原版','A+B − A','A − 原版','A+B − 原版','B − (原版+D4)','A+B − (A+D4)'],fontproperties=font(10))
    fig.text(.036,.071,'b   每点一人，竖线为中位数，横轴对体素数加 1 后取对数。  c、d   圆点与横线为全部 55 人配对均差和 95% 区间。',fontproperties=font(10),color=muted)
    fig.text(.036,.034,'d   空心菱形为去掉 086 后的均差，仅用于敏感性分析。该例在 A 和 A+B 上同时漏检 TC 和 ET。',fontproperties=font(10),color=muted)
    fig.savefig(root/'effects.png',dpi=170)
    plt.close(fig)


if __name__=='__main__':
    figure(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent)
