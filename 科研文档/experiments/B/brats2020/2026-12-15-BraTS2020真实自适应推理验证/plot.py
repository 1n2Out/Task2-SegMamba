"""Plot observed latency distributions, distinguishing the two runtime paths."""
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np


def make_figure(out):
    with (out/'paired.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    stats = json.loads((out/'summary.json').read_text())
    def col(k):
        return np.array([float(row[k]) for row in rows])
    triggered = col('trigger') == 1
    plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':11,
        'text.color':'#1d3041','axes.labelcolor':'#1d3041','xtick.color':'#435467',
        'ytick.color':'#1d3041','axes.unicode_minus':False})
    fig, ax = plt.subplots(figsize=(11,5.0))
    fig.subplots_adjust(left=.145,right=.786,bottom=.18,top=.79)
    dark,teal,red = '#183044','#127d79','#c05424'
    fig.text(.036,.912,'BraTS2020 验证集的整卷推理时间',fontsize=17,weight='bold')
    fig.text(.036,.844,'55 例同卡轮换计时，每个点代表一例。橙色标出预测熵达到阈值的病例。',fontsize=11,color='#475968')
    names = ['orig','E2','F10','R2']
    labels = ['原版 18 窗','E2 固定 8 窗','F10 固定 10 窗','R2 自适应']
    ax.set_yticks(range(4),labels)
    ax.set_ylim(3.52,-.52)
    xmax = max(col(k+'_seconds').max() for k in names)
    ax.set_xlim(0,np.ceil(xmax+.2))
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.set_xlabel('整卷时间（秒）',labelpad=6)
    ax.grid(axis='x',color='#e5ebec',lw=.85)
    ax.set_axisbelow(True)
    ax.tick_params(axis='both',length=0,pad=7)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for x,t in [(1.085,'中位数'),(1.245,'P90')]:
        ax.text(x,-.52,t,transform=ax.get_yaxis_transform(),ha='center',va='bottom',weight='bold')
    rng=np.random.default_rng(42)
    offsets = rng.permutation(np.linspace(-.29,.29,len(rows)))
    for i,name in enumerate(names):
        x = col(name+'_seconds')
        for keep, color in [(~triggered,teal),(triggered,red)]:
            ax.scatter(x[keep],i+offsets[keep],s=26,c=color,alpha=.77,edgecolors='white',linewidths=.45,zorder=3)
        for coord,key in [(1.085,'median'),(1.245,'p90')]:
            v=stats['methods'][name]['timing'][key]
            ax.text(coord,i,f'{v:.3f} s',ha='center',va='center',transform=ax.get_yaxis_transform(),color=dark)
    fig.text(.036,.027,'RTX 6000 Ada  ·  128³ 窗口  ·  FP16 AMP  ·  CPU 融合  ·  含触发后的完整回退，排除读写和评分',fontsize=9,color='#526776')
    fig.savefig(out/'latency.png',dpi=185,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    make_figure(Path(sys.argv[1]))
