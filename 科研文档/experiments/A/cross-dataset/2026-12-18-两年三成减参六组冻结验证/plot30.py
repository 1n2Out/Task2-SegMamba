"""Per-year gate table, shaded only for a prespecified threshold violation."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle

from study import read,sha
from tables30 import signed


def font(size,bold=False):
    weight = 'Bold' if bold else 'Regular'
    return FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-'+weight+'.ttc',size=size)


def draw(dirs,dest):
    reports = []
    for folder in dirs:
        assert sha(folder/'summary.json')==read(folder/'audit.json')['summary']
        reports.append(read(folder/'summary.json'))
    assert [r['year'] for r in reports]==[2020,2021]
    tags = [r['mode'] for r in reports]
    assert len(set(tags))==1
    navy,slate,teal,alert = '#102f48','#50657b','#006c69','#943812'
    line = '#d3dfe5'
    plt.rcParams.update({'pdf.fonttype':42,'text.color':navy})
    fig,ax = plt.subplots(figsize=(14.4,8.85))
    fig.subplots_adjust(left=.025,right=.975,bottom=.026,top=.98)
    ax.set_xlim(0,14.05)
    ax.set_ylim(0,9.1)
    ax.axis('off')
    def label(x,y,s,size=11,bold=False,c=navy,align='center'):
        ax.text(x,y,s,ha=align,va='center',fontproperties=font(size,bold),color=c)
    label(.05,8.75,'整网减参约 30% 后的分割变化',20,True,align='left')
    kind = '首轮同场开发验证' if tags[0]=='formal' else '限速质量复核，正式计时另列'
    label(.06,8.31,kind+'    /    候选减同年原版 O    /    E 为减参 35.43% 的结构参照',11,c=slate,align='left')
    ax.add_patch(Rectangle((11.24,8.60),.23,.23,fc='#ffdfc8',ec='none'))
    label(11.58,8.72,'超出登记容差',11,True,c=alert,align='left')
    xs = [1.94+i*.99 for i in range(4)]+[6.12+i*.99 for i in range(4)]+[10.30,11.32,12.34,13.45]
    for x1,x2,desc in [(0,1.35,'对照组'),(1.47,5.39,'Dice 均差（百分点）  ↑'),
                       (5.65,9.57,'HD95 均差（mm）  ↓'),(9.86,13.94,'ET 风险人数差与误报量差')]:
        label((x1+x2)/2,7.78,desc,12,True)
        ax.plot([x1,x2],[7.53,7.53],lw=1.7,c=navy)
    for x,s in zip(xs,['宏','WT','TC','ET']*2+['阳性空','零重叠','阴性误报','误报 mm³']):
        label(x,7.3,s,10,True,c=slate)
    fields = [r+'_'+f for f in ['dice','hd95_mm'] for r in ['macro','WT','TC','ET']]
    events = ['empty','nonempty_zero','fp_cases']
    for i,report in enumerate(reports):
        top = 6.90-i*2.90
        q = report['quality']['all']
        label(.08,top,f"BraTS{report['year']}    ·    {q['n']} 人，其中 ET 阴性 {q['n']-q['positive']} 人",
              11,True,c=teal,align='left')
        for j,k in enumerate(['E','W','P-L1','V-Fixed','V-Auto']):
            y = top-.46-j*.47
            ax.add_patch(Rectangle((.03,y-.218),13.95,.436,fc=('#e6f4f2' if k=='V-Auto' else '#f2f6f8' if j%2==0 else 'white'),ec='none'))
            label(.11,y,k,11,k=='V-Auto',teal if k=='V-Auto' else navy,'left')
            metrics = q['pairs'][k+'-O']
            lev,ref = q['levels'][k],q['levels']['O']
            values = [signed(metrics[f]['mean'],3) for f in fields]
            values.extend([f"{len(lev[e])-len(ref[e]):+d}" if len(lev[e])!=len(ref[e]) else '0' for e in events])
            v = lev['fp_voxels']-ref['fp_voxels']
            values.append(f'{v:+,}' if v else '0')
            for idx,(x,value) in enumerate(zip(xs,values)):
                fail = idx<11 and not report['gates'][k]['tests'][(fields+events)[idx]]
                if fail:
                    ax.add_patch(Rectangle((x-.466,y-.212),.932,.424,fc='#ffdfc8',ec='none'))
                label(x,y,value,10.4,fail,alert if fail else navy)
        for x in [1.40,5.53,9.70]:
            ax.plot([x,x],[top-2.58,top-.24],lw=.9,c=line)
    ax.plot([0,13.98],[1.21,1.21],lw=1,c=line)
    label(.07,.93,'门槛    Dice 均差 ≥ −0.50 点    /    宏 HD95 ≤ +0.25 mm，各区 ≤ +0.50 mm    /    ET 三类风险人数均不增加',10.7,True,align='left')
    label(.07,.57,'零重叠指 ET 阳性且预测非空但无交集。误报量只统计 ET 阴性病例，按 1 mm³ 体素求和，仅作描述。',10.4,c=slate,align='left')
    label(.07,.23,'颜色使用未舍入的均值和计数。两年分别判定，区间和病例详见分项表。',10.4,c=slate,align='left')
    fig.savefig(dest/'screening.png',dpi=155)
    fig.savefig(dest/'screening.pdf',metadata={'CreationDate':None})
    plt.close(fig)


if __name__=='__main__':
    draw([Path(sys.argv[1]),Path(sys.argv[2])],Path(sys.argv[3]))
