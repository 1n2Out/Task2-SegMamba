"""Render an efficiency comparison and paired changes from the archived outputs."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import NullLocator
import numpy as np

root = Path(__file__).resolve().parent
stats = json.loads((root/'summary.json').read_text())
with (root/'paired.csv').open() as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 55
dark, grey, pale = '#142d46', '#4e657c', '#dae2eb'
colors = dict(G='#385474', P='#007d76', D='#b65328', N='#8060aa', I='#8999ab')
labels = dict(G='完整扫描', P='保留残差', D='整体池化', N='范数剪枝', I='跳过两层')
plt.rcParams.update({'font.size':10, 'text.color':dark, 'axes.labelcolor':grey,
                     'xtick.color':grey, 'ytick.color':dark, 'axes.edgecolor':pale})
def font(size=11, bold=False):
    name = 'Bold' if bold else 'Regular'
    return FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-'+name+'.ttc', size=size)

fig = plt.figure(figsize=(12,6.2),facecolor='white')
fig.text(.035,.917,'首级 Mamba 序列压缩   /   整卷耗时与逐例分割变化',fontproperties=font(18,True))
fig.text(.035,.855,'BraTS2020 验证集  ·  55 人  ·  冻结 A  ·  每人 18 窗  ·  A100 80GB PCIe  ·  同卡首轮计时',fontproperties=font(11),color=grey)
a,b = fig.add_axes([.15,.36,.29,.38]),fig.add_axes([.575,.36,.38,.38])
fig.text(.035,.77,'A    整卷延迟中位数（秒）',fontproperties=font(13,True))
fig.text(.53,.77,'B    相对完整扫描，宏 Dice 变化的绝对值',fontproperties=font(13,True))
for axis in [a,b]:
    axis.set_axisbelow(True)
    axis.grid(axis='x',color=pale,lw=.72)
    axis.tick_params(length=0,pad=6)
    for side in ('top','right','left'):
        axis.spines[side].set_visible(False)

arms='GPDNI'
a.set_yticks(range(5))
a.set_yticklabels([k+'   '+labels[k] for k in arms],fontproperties=font())
a.set_xlim(0,2.65)
a.set_xticks(np.arange(0,2.51,.5))
a.set_ylim(4.55,-.55)
for i,k in enumerate(arms):
    t = stats['time']['first'][k]['median']
    a.barh(i,t,height=.55,color=colors[k])
    a.text(t+.055,i,f'{t:.3f}',va='center',fontsize=10,color=colors[k],weight='bold')
for k in 'PDNI':
    v = np.array([abs(float(r[k+'_macro_dice'])-float(r['G_macro_dice'])) for r in rows])
    x = np.array([.0001]+sorted(np.maximum(v,.0001))+[100])
    y = np.r_[0,np.arange(1,56),55]
    b.step(x,y,where='post',color=colors[k],label=k,lw=2)
b.set_xscale('log')
b.set_xticks([.001,.01,.1,1,10,100])
b.set_xticklabels(['0.001','0.01','0.1','1','10','100'])
b.xaxis.set_minor_locator(NullLocator())
b.set_xlim(.001,100)
b.set_ylim(0,58)
b.set_yticks([0,10,20,30,40,50,55])
b.grid(axis='y',lw=.55,color=pale)
b.set_ylabel('累计人数',fontproperties=font(10))
b.legend(loc='lower right',ncol=2,frameon=True,edgecolor='none',framealpha=.9)
fig.text(.15,.265,'各组使用同一份权重，参数量均为 43.33 M。',fontproperties=font(10),color=grey)
fig.text(.575,.265,'横轴为百分点（对数刻度）。曲线越靠左，结果越接近 G。',fontproperties=font(10),color=grey)
fig.add_artist(plt.Line2D([.035,.96],[.216,.216],color=pale,linewidth=1))
for j,(key,name) in enumerate([('PG','P 相对 G'),('PD','P 相对 D')]):
    m = stats['all']['pairs'][key]['macro_dice']
    x = .035+j*.495
    fig.text(x,.15,f"{name}     宏 Dice 均差 {m['mean']:+.3f} 个百分点",fontproperties=font(12,True))
    lo,hi=m['ci95']
    fig.text(x,.082,f"95% 置信区间 [{lo:+.3f}, {hi:+.3f}]    ·    改善 {m['better']} 人，下降 {m['worse']} 人",fontproperties=font(10.5),color=grey)
fig.savefig(root/'effects.png',dpi=165)
