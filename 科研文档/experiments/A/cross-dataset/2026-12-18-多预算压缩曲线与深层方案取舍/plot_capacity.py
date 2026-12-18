"""Display the feasible encoder5 share and the training-spectrum loss at 30%."""
import sys
from pathlib import Path

from plot_d import font,plt,Line2D,np,rows
from matplotlib.ticker import PercentFormatter


def draw(folder):
    grid = {(int(x['year']),int(x['budget'])):x for x in rows(folder/'capacity.csv')}
    assert len(grid)==8
    ink,desc,gridline = '#142f49','#41586a','#dae3ea'
    years = [(2020,'#006e70','o'),(2021,'#b84d24','D')]
    plt.rcParams.update({'pdf.fonttype':42,'text.color':ink,'axes.labelcolor':desc,
                         'xtick.color':desc,'ytick.color':desc,'font.size':10,
                         'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
                         'axes.edgecolor':'#acc0cb'})
    fig,(a,b) = plt.subplots(1,2,figsize=(13,6.6))
    fig.subplots_adjust(left=.073,right=.98,top=.72,bottom=.245,wspace=.435)
    fig.text(.036,.918,'跨层秩分配的可行范围',fontproperties=font(19,True))
    fig.text(.036,.861,'训练划分每年 8 人、每人 18 窗，基于原版响应谱核算。八个候选卷积层等权，未改层的误差按零计。',
             fontproperties=font(11),color=desc)
    legend = [Line2D([],[],label='BraTS'+str(y),marker=m,ms=7,color=c,lw=0) for y,c,m in years]
    fig.legend(handles=legend,loc='upper right',bbox_to_anchor=(.973,.955),frameon=False,ncol=2,fontsize=11)
    a.set_title('A    encoder5 占全部节省参数的份额',loc='left',pad=14,fontproperties=font(12,True))
    b.set_title('B    30% 档的平均响应重构误差',loc='left',pad=14,fontproperties=font(12,True))
    for ax in (a,b):
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=7)
    a.grid(axis='y',color=gridline,lw=.85)
    b.grid(axis='x',color=gridline,lw=.85)
    a.set(xlim=(15,55),ylim=(46,63.7),xticks=[20,30,40,50],yticks=[46,50,54,58,62])
    a.xaxis.set_major_formatter(PercentFormatter(100,0))
    a.yaxis.set_major_formatter(PercentFormatter(100,0))
    a.set_xlabel('整网减参目标',fontproperties=font(10.5),labelpad=7)
    a.axvspan(25,35,color='#eef4f8',zorder=0)
    a.axhline(100*8/15,color='#61798d',dashes=(3,3),lw=1.2)
    a.text(54.55,52.4,'候选层参数占比 53.33%',ha='right',color=desc,fontproperties=font(9))
    b.set_xlim(0,6)
    b.set_ylim(-.58,3.73)
    b.set_xticks(np.arange(0,6))
    b.xaxis.set_major_formatter(PercentFormatter(100,0))
    b.set_yticks([3,2,1,0],['V-Auto','只压 encoder5 的最小值','V-Fixed','同秩 W'],fontproperties=font(10.5))
    b.set_xlabel('丢失的中心化响应能量占比',fontproperties=font(10.5),labelpad=7)
    for j,(y,color,marker) in enumerate(years):
        for target in (20,30,40,50):
            lo,x,hi = [float(grid[y,target][k]) for k in ('share_low_pct','share_auto_pct','share_high_pct')]
            center = target+j*3-1.5
            a.errorbar(center,x,yerr=[[x-lo],[hi-x]],color=color,elinewidth=2.2,capsize=5,
                       capthick=1.75,marker=marker,ms=7,mec='white',mew=1.1,zorder=5)
            a.text(center,hi+.65,f'{x:.1f}',ha='center',fontsize=9.4,color=color,fontweight='bold')
        for i,key in enumerate(['calibration_auto_pct','encoder5_only_best_pct','fixed_pct','calibration_weight_pct']):
            v = float(grid[y,30][key])
            middle = 3-i+.155-j*.31
            b.barh(middle,v,height=.242,color=color)
            b.text(v+.08,middle,f'{v:.3f}%',va='center',ha='left',color=color,fontsize=9.5)
    fig.text(.036,.093,'A  点与数字为已冻结的分配，线段表示同档校准误差不高于该分配时的份额最小值和最大值。线段不表示抽样区间。',
        fontproperties=font(10),color=desc)
    fig.text(.036,.047,'B  限定 encoder5 的最小值由两层秩组合枚举得到，仅用于解释校准目标。各方的实际分割质量另用同场验证集衡量。',
        fontproperties=font(10),color=desc)
    fig.savefig(folder/'capacity.png',dpi=150)
    fig.savefig(folder/'capacity.pdf',metadata={'CreationDate':None})
    plt.close(fig)


if __name__=='__main__':
    draw(Path(sys.argv[1]))
