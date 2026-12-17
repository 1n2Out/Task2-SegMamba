"""Render the four-arm paired effects from the final audited report."""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from design import ARMS


def font(size, bold=False):
    wt = 'Bold' if bold else 'Regular'
    return FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-'+wt+'.ttc',size=size)


def draw(root):
    def read(name):
        return json.loads((root/name).read_text())
    s = read('summary.json')
    assert s['criteria']==read('audit.json')['criteria']
    meta = read('protocol.json')
    gpu = meta['gpu'].replace('NVIDIA ','').replace(' Generation','')
    ink,sub,grid = '#142d40','#475e71','#dce4e9'
    navy,green,orange = '#305781','#007469','#b04d20'
    plt.rcParams.update({'text.color':ink,'xtick.color':sub,'ytick.color':ink,'axes.edgecolor':grid})
    fig,axs = plt.subplots(2,2,figsize=(12.8,8.4))
    fig.subplots_adjust(left=.122,right=.96,bottom=.155,top=.81,wspace=.37,hspace=.62)
    fig.text(.036,.925,'保留原解码器后，深层旁路和首级共享更新各自改变了什么？',fontproperties=font(19,True))
    fig.text(.036,.875,'BraTS2020 开发验证  ·  55 人同场配对  ·  18 窗，GPU 高斯融合  ·  '+gpu,
             fontproperties=font(11),color=sub)
    for ax,title in zip(axs.flat,['A    模型参数量（百万）','B    整卷推理时间（秒）',
                                  'C    宏 Dice 配对均差（百分点）','D    宏 HD95 配对均差（mm）']):
        ax.set_title(title,loc='left',fontproperties=font(13,True),pad=13)
        ax.grid(axis='x',color=grid,lw=.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis='y',length=0,pad=8)
        ax.spines[['top','left','right']].set_visible(False)
    for j,ax in enumerate(axs[0]):
        for i,k in enumerate(ARMS):
            cost = s['time']['first']['levels'][k]
            v = cost['median'] if j else meta['variants'][k]['parameters']/1e6
            color = [navy,green,navy,green][i] if not j else [navy,navy,green,green][i]
            ax.barh(i,v,height=.58,color=color)
            offset = 0
            if j:
                ax.scatter(cost['p90'],i,marker='D',c=orange,s=28,zorder=4,edgecolors='white',lw=.5)
                offset = cost['p90']-v
            ax.annotate(f'{v:.3f}',(v+offset,i),xytext=(8,0),textcoords='offset points',va='center',fontsize=10)
        ax.set_yticks(range(4),['O  原版','E  仅旁路','P4  仅共享','EP4  组合'],fontproperties=font(10))
        ax.set_xlim(0,ax.get_xlim()[1]*1.17)
        ax.invert_yaxis()
    pairs=['E-O','EP4-P4','P4-O','EP4-E','EP4-O']
    for ax,field,limit in zip(axs[1],['macro_dice','macro_hd95_mm'],[-.5,.25]):
        ax.axvline(0,color=sub,lw=1)
        ax.axvline(limit,color=orange,lw=1.2,ls='--')
        for i,key in enumerate(pairs):
            rec = s['all']['pairs'][key][field]
            color = [navy,navy,green,green,ink][i]
            ax.plot(rec['ci95'],[i,i],color=color,lw=2.6)
            ax.scatter(rec['mean'],i,c=color,s=55,zorder=4,edgecolors='white',lw=.8)
        ax.set_ylim(4.65,-.65)
        ax.set_yticks(range(5),[k.replace('-',' − ') for k in pairs],fontsize=10)
        ax.margins(x=.09)
    fig.text(.036,.068,'B    条形为首轮中位数，菱形为 P90。    C、D    圆点为候选减参照的均差，线段为患者配对 bootstrap 95% 区间，虚线为均差容差。',
             fontproperties=font(10),color=sub)
    fig.text(.036,.031,'宏 Dice 越高越好，宏 HD95 越低越好。筛选还要求分区质量、ET 判空事件和相应成本达标。区间仅反映固定权重下的患者抽样波动。',
             fontproperties=font(10),color=sub)
    with (root/'effects.png').open('xb') as stream:
        fig.savefig(stream,format='png',dpi=160)
    plt.close(fig)


if __name__=='__main__':
    draw(Path(sys.argv[1]))
