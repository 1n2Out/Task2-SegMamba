"""病例级距离分布图。95 分位为原登记指标，其余分位仅作事后解释。"""
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from spec_d import D,read,rows,sha
from plot_d import font


def main():
    for file,digest in read(D/'surface_audit.json')['outputs'].items():
        assert sha(D/file)==digest
    records=rows(D/'surface_summary.csv')
    series=rows(D/'surface_quantiles.csv')
    focus=[('BraTS20_Training_361','WT'),('BraTS2021_01464','TC'),('BraTS2021_01664','ET')]
    ink,muted,grid='#112d47','#42586c','#d9e2e7'
    styles=[('O','30','O','#213d59','-',2.3),
           ('P-L1','30','P-L1 30%','#007869','--',2.2),
           ('P-L1','40','P-L1 40%','#b65418','-',2.4),
           ('P-L1','50','P-L1 50%','#79418a',':',2.5)]
    plt.rcParams.update({'text.color':ink,'xtick.color':muted,'ytick.color':muted,
           'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
           'axes.edgecolor':'#aac1cc','pdf.fonttype':42})
    fig,axes=plt.subplots(1,3,figsize=(13.7,6.5),sharey=True)
    fig.subplots_adjust(left=.068,right=.963,top=.73,bottom=.35,wspace=.155)
    fig.text(.041,.92,'分割边界的远距离误差如何影响 HD95',fontproperties=font(18,True))
    fig.text(.042,.86,'合并两个方向的六邻域表面距离。虚线标出登记的第 95 分位，圆点给出各组在该分位的值。',fontproperties=font(10.7),c=muted)
    legend=[Line2D([],[],c=c,ls=ls,lw=lw,label=t) for k,b,t,c,ls,lw in styles]
    fig.legend(handles=legend,ncol=4,frameon=False,bbox_to_anchor=(.036,.848),loc='upper left',fontsize=10.5)
    axes[0].set_ylabel('距离（mm）',fontproperties=font(10.5))
    ymax=0
    for ax,(case,region) in zip(axes,focus):
        a=ax.get_position()
        year='2020' if 'Training' in case else '2021'
        ax.set_title(f"BraTS{year}   ·   {case.split('_')[-1]}   ·   {region}",fontproperties=font(12,True),loc='left',pad=8)
        ax.set_xticks([90,92,94,95,96,98,99])
        ax.tick_params(length=0,pad=5,labelsize=9.6)
        ax.set_xlim(90,99)
        ax.grid(axis='y',c=grid,lw=.75)
        ax.axvline(95,color=muted,ls=(0,(3,2)),zorder=1,lw=1.1)
        ax.set_axisbelow(True)
        ax.set_xlabel('表面距离分位数（%）',fontproperties=font(10),labelpad=6)
        for j,(k,b,short,c,ls,lw) in enumerate(styles):
            def selected(r):
                return (r['case'],r['region'],r['method'],r['budget'])==(case,region,k,b)
            data=[r for r in series if selected(r)]
            t,=[r for r in records if selected(r)]
            assert len(data)==91 and data[50]['percentile']=='95.0'
            v=[float(r['distance_mm']) for r in data]
            assert v[50]==float(t['hd95_mm'])
            ymax=max(ymax,max(v))
            ax.plot([float(r['percentile']) for r in data],v,c=c,ls=ls,lw=lw)
            ax.plot(95,v[50],marker='o',ms=7.5-j*.75,mec='white',mew=.7,c=c,zorder=5)
            xx=a.x0+(j+.5)*a.width/4
            fig.text(xx,.205,short.replace('P-L1 ',''),color=c,ha='center',fontsize=10.4,weight='bold')
            fig.text(xx,.162,f"{v[50]:.2f}",color=c,ha='center',fontsize=11.2)
            fig.text(xx,.125,f"{float(t['pct_gt20']):.2f}%",ha='center',fontsize=9.7,color=muted)
    axes[0].set_ylim(0,10*(int(ymax/10)+1))
    fig.text(.063,.162,'HD95',ha='right',fontsize=9.2,color=ink)
    fig.text(.063,.125,'>20 mm',ha='right',fontsize=9.2,color=muted)
    fig.text(.042,.047,'表中为 HD95（mm）与超过 20 mm 的距离占比。三例用于解释误差分布，不能据此估计发生率。各档原版预测完全一致。',fontproperties=font(10),c=muted)
    for filename in ['surface.png','surface.pdf']:
        p=D/filename
        assert not p.exists()
        fig.savefig(p,dpi=170,metadata={'CreationDate':None} if p.suffix=='.pdf' else None)
    plt.close(fig)


if __name__=='__main__':
    main()
