"""Absolute endpoint curves. No line implies evaluation at an intermediate reduction."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import MaxNLocator
import numpy as np

from spec_d import rows,read


def font(size,bold=False):
    weight = 'Bold' if bold else 'Regular'
    return FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-'+weight+'.ttc',size=size)


def draw(folder):
    records = rows(folder/'frontier.csv')
    anchors = rows(folder/'reference.csv')
    points = read(folder/'observations.json')
    assert len(records)==20 and len(anchors)==6
    navy,slate,muted = '#112d47','#42586c','#778da0'
    names = [('V-Auto','#007667','o'),('W','#335b9e','s'),('P-L1','#b55923','^'),('V-Fixed','#672e74','D')]
    plt.rcParams.update({'text.color':navy,'xtick.color':slate,'ytick.color':slate,
        'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,
        'axes.edgecolor':'#aac1cc','pdf.fonttype':42})
    fig,axes = plt.subplots(4,2,figsize=(12,12.7))
    fig.subplots_adjust(left=.083,right=.963,top=.844,bottom=.122,wspace=.22,hspace=.63)
    fig.text(.05,.951,'整网压缩与分割质量的权衡',fontproperties=font(19,True))
    which = '完整验证首轮' if points['formal'] else '共享卡质量复核'
    fig.text(.05,.916,which+'    /    横轴取实模减参率。虚线为各次同场原版的得分，按对应目标档位对齐。',fontproperties=font(10.5),color=slate)
    legend = [Line2D([],[],marker=m,color=c,lw=2 if k!='V-Fixed' else 0,ms=7,mfc=c if k=='V-Auto' else 'none',label=k) for k,c,m in names]
    legend.append(Line2D([],[],color=muted,lw=1.2,ls='--',label='O'))
    fig.legend(handles=legend,loc='upper left',bbox_to_anchor=(.046,.907),ncol=5,frameon=False,fontsize=11)
    for j,y in enumerate(['2020','2021']):
        subset = [x for x in records if x['year']==y]
        reference = [r for r in anchors if r['year']==y]
        assert len(reference)==3 and len(subset)==10
        denom = subset[0]['et_negatives']
        descriptions = [('macro_dice','宏 Dice（%） ↑'),('macro_hd95_mm','宏 HD95（mm） ↓'),
                        ('small_recall','小 ET 召回（%） ↑   ·   '+subset[0]['small_n']+' 人'),
                        ('fp_cases','ET 阴性误报人数 ↓   ·   共 '+denom+' 人')]
        for i,(f,title) in enumerate(descriptions):
            ax = axes[i,j]
            desc = 'BraTS'+y+'    ·    '+title
            ax.set_title(desc,loc='left',fontproperties=font(11.5,True),pad=10)
            ax.set_xlim(28.5,51.5)
            ax.set_xticks([30,40,50],['30%','40%','50%'])
            ax.tick_params(length=0,pad=5)
            ax.ticklabel_format(axis='y',useOffset=False,style='plain')
            ax.set_axisbelow(True)
            ax.grid(axis='y',c='#d9e2e7',lw=.85)
            ax.plot([int(r['budget']) for r in reference],[float(r[f]) for r in reference],ls='--',lw=1.5,color=muted,zorder=1)
            for k,c,marker in reversed(names):
                data = [r for r in subset if r['method']==k]
                xx = [float(r['reduction_pct']) for r in data]
                yy = [float(r[f]) for r in data]
                assert len(xx)==(1 if k=='V-Fixed' else 3) and all(np.diff(xx)>0)
                ax.plot(xx,yy,marker=marker,color=c,ms={'V-Auto':5,'W':8,'P-L1':11,'V-Fixed':6}[k],
                    mfc=c if k=='V-Auto' else 'none',mew=1.65,lw=2.1 if k=='V-Auto' else 1.45,
                    ls=':' if k=='P-L1' else '-',zorder=4 if k=='V-Auto' else 3)
            ax.margins(y=.20)
            if i==3:
                ax.set_ylim(-.33,float(denom)+.45)
                ax.set_yticks(range(int(denom)+1))
                ax.set_xlabel('实际整网减参率',fontproperties=font(10.6),color=slate)
            else:
                ax.yaxis.set_major_locator(MaxNLocator(5))
    fig.text(.05,.052,'V-Fixed 仅有约 30% 减参点。连线用于追踪三个观测档位。各年单独读图，同场 O 仅用作质量参照。',fontproperties=font(10),color=slate)
    fig.text(.05,.027,'同一坐标处可能有多条曲线重合。完整数值、配对区间、判空与误报体积见随表数据。',fontproperties=font(10),color=slate)
    fig.savefig(folder/'frontier.png',dpi=160)
    fig.savefig(folder/'frontier.pdf',metadata={'CreationDate':None})
    plt.close(fig)


if __name__=='__main__':
    draw(Path(sys.argv[1]))
