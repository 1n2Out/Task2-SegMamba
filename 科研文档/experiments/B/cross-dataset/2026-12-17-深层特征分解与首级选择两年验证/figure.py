"""Paired macro quality and end-to-end validation cost, stratified by year."""
import json,sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

def font(size,bold=False):
    name='Bold' if bold else 'Regular'
    return FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-'+name+'.ttc',size=size)

def draw(roots,out):
    rows=[]
    for root in roots:
        def read(n):return json.loads((root/n).read_text())
        report=read('summary.json')
        assert report['criteria']==read('audit.json')['criteria']
        assert report['joint']==read('review.json')['joint']
        y=read('protocol.json')['year']
        for arm in ['V','VP4','VI']:
            k=arm+'-O'
            t=report['time']['first']['pairs'][k]
            z=report['all']['pairs'][k]
            rows.append((str(y),arm,[t,z['macro_dice'],z['macro_hd95_mm']],arm=='V'+report['selected']))
    assert len(rows)==6
    navy,grey,blue,teal='#112f49','#435c70','#08679b','#007664'
    plt.rcParams.update({'text.color':navy,'xtick.color':grey,'ytick.color':grey,'axes.edgecolor':'#bbcbd2','axes.unicode_minus':True})
    fig,axs=plt.subplots(1,3,figsize=(13.5,6.9))
    fig.subplots_adjust(left=.125,right=.97,bottom=.235,top=.77,wspace=.23)
    fig.text(.038,.90,'深层特征分解与首级扫描简化的配对结果',fontproperties=font(19,True))
    fig.text(.038,.835,'BraTS2020  55 人     /     BraTS2021  187 人           各年以同场完整原版为参照，实心圆表示验证前选定的方案',fontproperties=font(11),color=grey)
    for j,ax in enumerate(axs):
        ax.spines[['top','right','left']].set_visible(False)
        ax.tick_params(axis='y',length=0,pad=10)
        ax.set_ylim(5.96,-.65)
        ax.axhline(2.5,color='#c2d3dc',linewidth=1)
        ax.axvline(0,color='#8599a6',lw=1)
        ax.grid(axis='x',lw=.65,c='#dae6eb')
        ax.set_axisbelow(True)
        ax.set_title(['整卷配对中位节时（%）','宏 Dice 均差（百分点）','宏 HD95 均差（mm）'][j],loc='left',fontproperties=font(12,True),pad=13)
        for i,(year,k,series,pick) in enumerate(rows):
            color=blue if i<3 else teal
            v=series[j]['median' if not j else 'mean']
            ax.plot(series[j]['ci95'],[i,i],color=color,lw=2.2)
            ax.scatter(v,i,edgecolor=color,facecolor=color if pick else 'white',s=59,lw=1.9,zorder=3)
            ax.annotate(('%+.2f' if j==0 else '%+.4f')%v,(v,i),xytext=(0,-18),textcoords='offset points',ha='center',fontsize=10,color=color)
        ax.set_yticks(range(6),[y+'   '+k for y,k,_,_ in rows] if not j else ['']*6,fontsize=11)
        ax.margins(x=.17)
        ax.locator_params(axis='x',nbins=5)
    fig.text(.038,.10,'V    深层特征分解        VP4    分解后共享首级更新        VI    分解后直接跳过首级两层',fontproperties=font(10),color=grey)
    fig.text(.038,.05,'线段为患者配对 bootstrap 95% 区间。节时和 Dice 正值较好，HD95 负值较好。两年验证影像有 7 对重合，分年报告。',fontproperties=font(10),color=grey)
    with out.open('xb') as f:fig.savefig(f,format='png',dpi=155)
    plt.close(fig)

if __name__=='__main__':draw([Path(k) for k in sys.argv[1:3]],Path(sys.argv[3]))
