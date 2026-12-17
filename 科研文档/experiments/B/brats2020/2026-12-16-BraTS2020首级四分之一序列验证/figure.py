"""Render three separate comparisons from the archived tables."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import NullLocator
import numpy as np

root = Path(__file__).resolve().parent
s = json.loads((root/'summary.json').read_text())
with (root/'changes.csv').open() as f:
    changes = list(csv.DictReader(f))
assert len(changes)==55
dark, gray, line = '#142f46', '#445e73', '#dde6ed'
palette = {'G':'#466482','P':'#007a70','D':'#bd5725'}


def font(size=11, bold=False):
    tag = 'Bold' if bold else 'Regular'
    return FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-'+tag+'.ttc',size=size)


plt.rcParams.update({'text.color':dark,'xtick.color':gray,'ytick.color':dark,'axes.edgecolor':line})
fig = plt.figure(figsize=(13.6,6),facecolor='white')
fig.text(.034,.906,'首级 Mamba 共享更新   /   扫描长度、输出变化与分割质量',fontproperties=font(18,True))
fig.text(.034,.839,'BraTS2020  ·  验证集 55 人  ·  冻结 A  ·  同卡整卷推理  ·  G 完整扫描    P 保留残差    D 整体池化    2 和 4 表示序列压缩至一半和四分之一',fontproperties=font(11),color=gray)
a,b,c = [fig.add_axes([x,.283,w,.416]) for x,w in [(.073,.224),(.390,.222),(.728,.236)]]
for x, title in [(.034,'A   整卷耗时中位数（秒）'),(.347,'B   与 G 不同的体素数（对数轴）'),(.659,'C   宏 Dice 均差（百分点）')]:
    fig.text(x,.739,title,fontproperties=font(12.5,True))
for ax in (a,b,c):
    ax.set_axisbelow(True)
    ax.grid(axis='x',color=line,lw=.8)
    ax.tick_params(length=0,pad=6)
    for edge in ('top','right','left'):
        ax.spines[edge].set_visible(False)
arms = ['G','P2','D2','P4','D4']
a.set_yticks(range(5),arms)
a.set_ylim(4.6,-.6)
a.set_xlim(0,2.6)
a.set_xticks([0,.5,1,1.5,2,2.5])
for i,k in enumerate(arms):
    x = s['time']['first']['levels'][k]['median']
    color = palette[k[0]]
    a.barh(i,x,height=.54,color=color)
    a.text(x+.06,i,f'{x:.3f}',va='center',color=color,weight='bold')
b.set_xscale('log')
b.set_ylim(3.63,-.64)
b.set_yticks(range(4),arms[1:])
jitter = np.random.default_rng(42).uniform(-.18,.18,len(changes))
for i,k in enumerate(arms[1:]):
    color = palette[k[0]]
    x = np.array([int(r[k+'-G_changed']) for r in changes])
    assert x.min()>=1
    b.scatter(x,i+jitter,color=color,s=13,alpha=.36,edgecolors='none')
    med = np.median(x)
    b.scatter(med,i,s=60,color=color,marker='D',edgecolor='white',linewidth=1)
    b.text(med,i-.30,f'{med:,.0f}',ha='center',va='center',color=color,weight='bold')
b.set_xlim(.75,25000)
b.set_xticks([1,10,100,1000,10000],['1','10','100','1,000','10,000'])
b.xaxis.set_minor_locator(NullLocator())
keys = ['P2-G','P4-G','P4-P2','P2-D2','P4-D4']
c.set_yticks(range(5),[k.replace('-',' − ') for k in keys])
c.set_ylim(4.6,-.75)
c.axvline(0,color=gray,lw=1,ls='--')
bound = max(abs(x) for k in keys for x in s['all']['pairs'][k]['macro_dice']['ci95'])
c.set_xlim(-bound*1.13,bound*1.13)
for i,k in enumerate(keys):
    v = s['all']['pairs'][k]['macro_dice']
    m = v['mean']
    color = palette['P' if i<3 else 'D']
    c.plot(v['ci95'],[i,i],lw=2.2,color=color,solid_capstyle='round')
    c.scatter(m,i,s=48,color=color,edgecolor='white',zorder=3)
    c.text(m,i-.31,f'{m:+.3f}',ha='center',va='center',weight='bold',color=color,
           bbox=dict(facecolor='white',edgecolor='none',pad=.25))
t = s['time']['first']['pairs']
f = s['all']['fidelity']['quarter']
fig.text(.034,.134,f"P4 对 G 配对中位节时 {t['P4-G']['median']:.2f}%，对 P2 再节时 {t['P4-P2']['median']:.2f}%。",fontproperties=font(11,True))
fig.text(.48,.134,f"P4 比 D4 更接近 G 的有 {f['positive']}/55 人。右图独立比较对真值的分割表现。",fontproperties=font(11,True))
fig.text(.034,.062,'中图圆点为各患者，菱形为中位数。右图按患者配对，点为均差，线为 95% 自助法区间，正值表示前者 Dice 较高。',fontproperties=font(10),color=gray)
fig.savefig(root/'effects.png',dpi=165)
