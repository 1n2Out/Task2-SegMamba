"""Patient 361. The quantile and surface statistics use the same pooled distances."""
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
from plot30 import font
from study import rows,read


def draw(folder):
    s = read(folder/'tail361.json')
    curves = rows(folder/'tail361.csv')
    data = s['methods']
    navy,slate,hot,blue,teal,grid = '#122f46','#4d6475','#ba481f','#345993','#00786d','#d8e3ea'
    plt.rcParams.update({'pdf.fonttype':42,'text.color':navy,'ytick.color':slate,'xtick.color':slate,
                         'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#b3c5ce'})
    fig,(ax,bar) = plt.subplots(1,2,figsize=(12.6,5.8),gridspec_kw={'width_ratios':[1.35,1]})
    fig.subplots_adjust(left=.075,right=.96,wspace=.39,top=.717,bottom=.265)
    fig.text(.046,.88,'远处误报与 WT 表面距离的第 95 百分位',fontproperties=font(18,True))
    fig.text(.046,.796,'BraTS2020  验证病例 361    /    整网减参约 30%    /    合并预测到真值、真值到预测的双向距离',fontproperties=font(11),color=slate)
    ax.set_title('按百分位读取距离（mm）',loc='left',fontproperties=font(11.6,True),pad=9)
    ax.grid(axis='y',color=grid,lw=.75)
    ax.set_axisbelow(True)
    ax.set_xlim(90,100)
    ax.set_ylim(0,110)
    ax.set_xticks([90,92,94,95,96,98,100])
    ax.xaxis.set_major_formatter(PercentFormatter(100,0))
    ax.axvline(95,ls='--',color=slate,lw=1)
    for k,c in [('O',blue),('P-L1',hot)]:
        x = [float(r['percentile']) for r in curves]
        y = [float(r[k]) for r in curves]
        v = data[k]['HD95']
        assert abs(y[np.argmin(np.abs(np.array(x)-95))]-v)<1e-7
        ax.plot(x,y,c=c,lw=2.4)
        ax.scatter(95,v,s=70,ec='white',fc=c,zorder=4)
        ax.text(95.26 if k=='O' else 94.55,v+5,f'{k}   {v:.2f} mm',ha='left' if k=='O' else 'right',
                va='bottom',color=c,fontproperties=font(10.6,True))
    bar.set_title('远处孤立误报表面点占比',loc='left',fontproperties=font(11.6,True),pad=9)
    names = list(data)
    bar.set_axisbelow(True)
    bar.set_xlim(0,6.65)
    bar.set_ylim(5.65,-.65)
    bar.set_yticks(range(len(names)),names)
    bar.tick_params(axis='y',length=0,pad=7)
    bar.set_xticks([0,2,4,5,6])
    bar.xaxis.set_major_formatter(PercentFormatter(100,0))
    bar.spines['left'].set_visible(False)
    bar.grid(axis='x',color=grid,lw=.75)
    bar.axvline(5,ls='--',color=slate,lw=1)
    for j,k in enumerate(names):
        value = data[k]['pct_remote_surface']
        c = {'P-L1':hot,'V-Auto':teal,'O':blue}.get(k,'#89a1b0')
        bar.barh(j,value,color=c,height=.6)
        bar.text(value+.12,j,f'{value:.2f}%',ha='left',va='center',fontproperties=font(10.1,True),color=c if c!='#89a1b0' else slate)
    fig.text(.046,.115,'事后复查    分母为双向距离总数。远处误报按与真值无交集且最短距离超过 20 mm 的 26 连通分量统计。',fontproperties=font(10.3),color=slate)
    fig.text(.046,.057,'虚线标记第 95 百分位及其对应的 5% 尾部。该病例所有超过 20 mm 的距离均来自预测侧。',fontproperties=font(10.3),color=slate)
    fig.savefig(folder/'tail361.png',dpi=155)
    fig.savefig(folder/'tail361.pdf',metadata={'CreationDate':None})
    plt.close(fig)


if __name__=='__main__':
    draw(Path(sys.argv[1]))
