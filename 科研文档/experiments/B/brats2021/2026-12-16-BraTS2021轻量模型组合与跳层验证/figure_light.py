"""Validation chart from summary.json, paired.csv and changes.csv. Run in hwh-segmanba."""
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
    with (root/'paired.csv').open() as f:
        patients = list(csv.DictReader(f))
    assert len(changes)==len(patients)==187
    arms = ['O','A','AB','AI']
    colors = dict(O='#34536d',A='#b36725',AB='#00796e',AI='#6b52a3')
    labels = dict(O='原版 O',A='轻量 A',AB='A + P4',AI='A 直接跳层')
    ink,muted,line = '#102a43','#435e76','#dce5ed'
    plt.rcParams.update({'text.color':ink,'xtick.color':muted,'ytick.color':ink,'axes.edgecolor':line})
    fig,axs = plt.subplots(2,2,figsize=(13.5,8.4))
    fig.subplots_adjust(left=.130,right=.968,bottom=.16,top=.807,wspace=.40,hspace=.68)
    fig.text(.037,.929,'轻量模型 A 需要保留首级更新吗？',fontproperties=font(20,True))
    fig.text(.037,.875,'BraTS2021 验证集 187 人    /    两组父权重均为第 100 轮    /    A100 同卡整卷推理，每卷 18 窗',color=muted,fontproperties=font(12))
    for ax,title in zip(axs.flat,['a   整卷中位延迟（秒）','b   相对 A 的改判体素数',
                                  'c   宏 Dice 配对均差（百分点）','d   宏 HD95 配对均差（mm）']):
        ax.set_title(title,loc='left',pad=17,fontproperties=font(13,True))
        ax.grid(axis='x',color=line,lw=.8)
        ax.set_axisbelow(True)
        ax.spines[['top','left','right']].set_visible(False)
        ax.tick_params(axis='y',length=0,pad=10)
    ax = axs[0,0]
    times = s['time']['first']['levels']
    for j,k in enumerate(arms):
        v = times[k]['median']
        ax.barh(j,v,height=.57,color=colors[k])
        ax.text(v+.05,j,f'{v:.3f}',ha='left',va='center',fontsize=10,color=ink)
    ax.set_yticks(range(4),[labels[k] for k in arms],fontproperties=font(11))
    ax.set_xlim(0, max(t['median'] for t in times.values())*1.20)
    ax.invert_yaxis()
    ax = axs[0,1]
    ax.set_xscale('log')
    ax.xaxis.set_minor_locator(NullLocator())
    xmax = 1
    rng = np.random.default_rng(42)
    for j,k in enumerate(arms[2:]):
        v = np.array([int(r[k+'-A_changed']) for r in changes])
        coord = 1+v
        xmax = max(xmax,coord.max())
        ax.scatter(coord,j+rng.uniform(-.19,.19,len(v)),color=colors[k],alpha=.38,s=12,lw=0)
        center = np.median(coord)
        ax.plot([center,center],[j-.25,j+.25],color=ink,lw=2.2)
        ax.text(center,j-.28,f'{center-1:,.0f}',ha='center',va='bottom',fontsize=10,color=ink)
    ticks = [0,4,10,30,100,300,1000]
    ax.set_xticks([x+1 for x in ticks],[f'{x:,}' for x in ticks])
    ax.set_xlim(.85,max(1150,xmax*1.25))
    ax.set_ylim(1.45,-.61)
    ax.set_yticks(range(2),[labels[k] for k in arms[2:]],fontproperties=font(11))
    pairs = ['AB-A','AI-A','AB-AI']
    for ax,field in zip(axs[1],['macro_dice','macro_hd95_mm']):
        ax.axvline(0,color=muted,lw=1,alpha=.8)
        for j,k in enumerate(pairs):
            a,b = k.split('-')
            e = s['all']['pairs'][k][field]
            values = [float(r[a+'_'+field])-float(r[b+'_'+field]) for r in patients]
            assert abs(np.mean(values)-e['mean'])<1.e-10
            lo,hi = e['ci95']
            color = colors[a] if b=='A' else ink
            ax.plot([lo,hi],[j-.10,j-.10],color=color,lw=2.3)
            ax.scatter(e['mean'],j-.10,s=46,c=color,zorder=4,edgecolor='white',linewidth=.8)
            subset = s['distinct']['pairs'][k][field]
            ax.plot(subset['ci95'],[j+.16]*2,color=muted,lw=1)
            ax.scatter(subset['mean'],j+.16,s=29,marker='D',
                       facecolor='white',edgecolor=ink,zorder=5)
        ax.set_ylim(2.55,-.60)
        ax.axhline(1.5,lw=.9,color=line)
        ax.set_yticks(range(len(pairs)),['P4 − 完整 A','跳层 − 完整 A','P4 − 跳层'],fontproperties=font(11))
        ax.locator_params(axis='x',nbins=6)
    fig.text(.037,.075,'b   每点一人，竖线为中位数。改判数加 1 后取对数。    c、d   比较均在轻量模型上，Dice 越高越好，HD95 越低越好。',fontproperties=font(10),color=muted)
    fig.text(.037,.036,'实心点为全组 187 人配对均差。空心菱形为排除 7 对跨年重合影像后 180 人的均差。横线为各自的 95% 配对区间。',fontproperties=font(10),color=muted)
    fig.savefig(root/'effects.png',dpi=170)
    plt.close(fig)


if __name__=='__main__':
    figure(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent)
