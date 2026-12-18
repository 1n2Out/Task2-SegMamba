"""展示两个预登记比较家族。重新从患者区域值核查全部 14 项均差和区间。"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from spec_d import D,read,rows,sha
from aggregate import dump,export
from frontier import directory
from plot_d import font


def prepare():
    audited=read(D/'curve_audit.json')
    table=D/'auto_comparisons.csv'
    assert audited['formal'] and audited['inputs'][table.name]==sha(table)
    recorded={(int(r['year']),int(r['budget']),r['reference']):r for r in rows(table)}
    data,inputs=[],{}
    for ref in ('V-Fixed','W','P-L1'):
        for b in ([30] if ref=='V-Fixed' else [30,40,50]):
            family=6 if b==30 else 8
            for y in (2020,2021):
                folder=directory(y,b,True)
                q=read(folder/'summary.json')
                assert q['year']==y and q['budget']==b and q['mode']=='formal'
                for f in ['paired.csv','effects.csv','summary.json']:
                    inputs[f'{y}-{b}/{f}']=sha(folder/f)
                    assert inputs[f'{y}-{b}/{f}']==read(D/'observations.json')['inputs'][f'{y}-{b}'][f]
                patients=rows(folder/'paired.csv')
                assert [p['case'] for p in patients]==read(folder/'protocol.json')['cases']
                def macro(k):
                    return np.array([[float(p[k+'_'+r+'_dice']) for r in ('WT','TC','ET')] for p in patients]).mean(axis=1)
                diff=macro('V-Auto')-macro(ref)
                n=len(patients)
                assert n==(55 if y==2020 else 187)
                rng=np.random.default_rng(42)
                boot=diff[rng.integers(0,n,size=(10000,n))].mean(axis=1)
                lo,hi,l,u=np.quantile(boot,[.025,.975,.025/family,1-.025/family])
                effect,=[r for r in rows(folder/'effects.csv')
                    if [r[k] for k in ['group','candidate','reference','metric']]==['all','V-Auto',ref,'macro_dice']]
                ref_stats=[float(effect[f]) for f in ['delta','lo95','hi95',f'lo_family{family}',f'hi_family{family}']]
                np.testing.assert_allclose([diff.mean(),lo,hi,l,u],ref_stats,rtol=0,atol=1.e-11)
                if ref!='V-Fixed':
                    r=recorded[y,b,ref]
                    np.testing.assert_allclose(ref_stats,[float(r[k]) for k in
                        ('macro_dice','lo95','hi95','lo_adjusted','hi_adjusted')],rtol=0,atol=1.e-11)
                data.append(dict(reference=ref,budget=b,year=y,n=n,family=family,
                    mean=ref_stats[0],lo95=ref_stats[1],hi95=ref_stats[2],
                    lower=ref_stats[3],upper=ref_stats[4],auto_gate=q['gates']['V-Auto']['passed'],
                    ref_gate=q['gates'][ref]['passed']))
    assert len(data)==14 and sum(r['family']==6 for r in data)==6
    return data,inputs


def draw(data,out):
    slate,ink,grid='#425b70','#112e45','#d9e4eb'
    colors={2020:'#315a9c',2021:'#007769'}
    plt.rcParams.update({'pdf.fonttype':42,'text.color':ink,'xtick.color':slate,'axes.spines.top':False,
        'axes.spines.bottom':False,'axes.spines.right':False,'axes.spines.left':False})
    fig=plt.figure(figsize=(12.6,10.6))
    def label(x,y,s,size=10,bold=False,align='left',c=ink):
        fig.text(x,y,s,ha=align,va='center',fontproperties=font(size,bold),color=c)
    label(.043,.953,'V-Auto 与各压缩对照的宏 Dice 配对差',19,True)
    label(.044,.912,'横轴为 V-Auto 减对照的均差（百分点），正值偏向 V-Auto。三个面板的横轴刻度不同。',11,c=slate)
    for x,t in [(.092,'目标减参'),(.178,'年份'),(.488,'均差与区间'),(.822,'均差  [校正区间]')]:
        label(x,.867,t,10,True,'center')
    for ref,tt,top,height in [('V-Fixed','固定两层秩',.812,.076),('W','同层同秩的权重 SVD',.669,.229),
                               ('P-L1','结构化通道剪枝',.372,.229)]:
        sub=[r for r in data if r['reference']==ref]
        m=len(sub)
        y0=top-height
        label(.044,top+.014,ref+'    '+tt,11,True)
        ax=fig.add_axes([.237,y0,.455,height])
        a=min([p['lower'] for p in sub]+[0])
        b=max([p['upper'] for p in sub]+[0])
        gap=(b-a)*.07
        ax.set_xlim(a-gap,b+gap)
        ax.set_ylim(-.5,m-.5)
        ax.set_yticks([])
        ticks=MaxNLocator(nbins=5,steps=[1,2,2.5,5,10]).tick_values(a-gap,b+gap)
        ax.set_xticks([t for t in ticks if a-gap<=t<=b+gap])
        ax.tick_params(length=0,pad=4,labelsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis='x',c=grid,lw=.8)
        ax.axvline(0,ls=(0,(3,2)),c='#577087',lw=1.25,zorder=1)
        for i,r in enumerate(sub):
            yy=m-i-1
            y=top-height*(i+.5)/m
            c=colors[r['year']]
            if i%2==0:
                label(.092,y-height/(2*m),str(r['budget'])+'%',10.5,True,'center')
                if i:
                    line=Line2D([.042,.964],[y+height/(2*m)]*2,transform=fig.transFigure,c=grid,lw=.7)
                    fig.add_artist(line)
            label(.178,y,str(r['year']),10,False,'center',c)
            ax.plot([r['lower'],r['upper']],[yy,yy],lw=1.35,c=c,solid_capstyle='butt')
            ax.plot([r['lo95'],r['hi95']],[yy,yy],lw=4,c=c,alpha=.56,solid_capstyle='butt')
            ax.plot(r['mean'],yy,marker='o' if r['year']==2020 else 's',ms=7.7,mec='white',mew=1,color=c)
            val=f"{r['mean']:+.4f}  [{r['lower']:+.4f}, {r['upper']:+.4f}]".replace('-','−')
            fig.text(.822,y,val,fontsize=9.8,fontfamily='DejaVu Sans Mono',color=ink,ha='center',va='center')
    label(.044,.071,'细线与右栏给出双侧 Bonferroni 校正区间，粗线为未校正 95% 区间。',10,c=slate)
    label(.044,.043,'两年分别为 55 和 187 人，患者配对抽样 10,000 次。30% 档校正 6 项，40% 与 50% 两档共同校正 8 项。',10,c=slate)
    for suffix in ('png','pdf'):
        p=out/('paired.'+suffix)
        assert not p.exists()
        fig.savefig(p,dpi=175,metadata={'CreationDate':None} if suffix=='pdf' else None)
    plt.close(fig)


if __name__=='__main__':
    assert __debug__
    data,inputs=prepare()
    export(D/'paired_comparisons.csv',data)
    draw(data,D)
    dump(D/'paired_check.json',dict(code=sha(Path(__file__)),inputs=inputs,
        outputs={f:sha(D/f) for f in ['paired_comparisons.csv','paired.png','paired.pdf']}))
