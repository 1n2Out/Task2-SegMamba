"""Build a human-readable numeric appendix from archived paired summaries."""
import json
from pathlib import Path
import sys

from design import ARMS, PAIRS

NAMES = dict(O='原版', A='A', B='B', AB='A+B', D='原版+D4', AD='A+D4')


def effect(x,n=3,field='mean'):
    lo,hi = x['ci95']
    return f"{x[field]:+.{n}f} [{lo:+.{n}f}, {hi:+.{n}f}]".replace('-', '−')


def render(root):
    s = json.loads((root/'summary.json').read_text())
    audit = json.loads((root/'audit.json').read_text())
    t,q = s['time'],s['all']
    lines = ['# BraTS2020 六组逐项结果','',
             '[实验正文](../2026-12-16-BraTS2020原版权重迁移与组合验证.md) · [统计快照](summary.json) · [生成脚本](tables.py)','',
             '55 人首轮，六组同卡。节时按参照减候选后除以参照，质量按候选减参照。Dice 用百分数，差用百分点，HD95 用 mm。方括号为患者配对 95% 区间。带符号的零为四舍五入。','']
    def table(title,header,rows):
        lines.extend(['## '+title,'','| '+' | '.join(header)+' |','|---|'+'---:|'*(len(header)-1)])
        lines.extend('| '+' | '.join(map(str,row))+' |' for row in rows)
        lines.append('')

    rows = []
    for k in ARMS:
        r = t['first']['levels'][k]
        rows.append([NAMES[k]]+[f'{r[f]:.4f}' for f in ('median','p90','total','peak_gib')])
    table('整卷成本',['方法','中位秒','P90 秒','总秒','峰值 GiB'],rows)
    rows = []
    for a,b in PAIRS:
        k = a+'-'+b
        r = t['first']['pairs'][k]
        vals = [t[x]['pairs'][k]['median'] for x in ('repeat_first','repeat_reverse','repeated_mean')]
        rows.append([NAMES[a]+' 对 '+NAMES[b],effect(r,2,'median'),f"{r['total_gain']:+.2f}",
                     f"{r['positive']} / {r['zero']} / {r['negative']}",
                     ' / '.join(f'{v:+.2f}' for v in vals),effect(r['seconds_saved'],4,'median')])
    table('配对节时',['候选对参照','中位节时 %','总节时 %','快 / 平 / 慢','复测 8 人首轮 / 反序 / 两轮先平均 %','逐人节省秒数中位'],rows)
    for f,name,n in [('dice','Dice',4),('hd95_mm','HD95',4)]:
        keys = [r+'_'+f for r in ['macro','WT','TC','ET']]
        table(name+' 绝对均值',['方法','宏','WT','TC','ET'],
              [[NAMES[k]]+[f"{q['levels'][k][v]:.{n}f}" for v in keys] for k in ARMS])
        rows = []
        for a,b in PAIRS:
            r = q['pairs'][a+'-'+b]
            rows.append([NAMES[a]+' 对 '+NAMES[b]]+[effect(r[v],n) for v in keys])
        rows.append(['增量差中差']+[effect(q['interaction'][v],n) for v in keys])
        table(name+' 患者配对均差',['候选对参照','宏','WT','TC','ET'],rows)
        lines.extend(['增量差中差为 (A+B − A) − (B − 原版)，对每个患者分别计算。',''])
        rows = []
        for a,b in PAIRS:
            r = q['pairs'][a+'-'+b]
            v = r[keys[0]]
            counts = [f"{r[k]['better']} / {r[k]['tied']} / {r[k]['worse']}" for k in keys]
            rows.append([NAMES[a]+' 对 '+NAMES[b],f"{v['median']:+.4f}",*counts,
                         f"{v['worst']:+.4f}（{v['worst_case'][-3:]}）",
                         ' 至 '.join(f'{x:+.4f}' for x in v['loo_range'])])
        table(name+' 患者分布',['候选对参照','宏差中位数','宏 好 / 平 / 差','WT 好 / 平 / 差',
              'TC 好 / 平 / 差','ET 好 / 平 / 差','宏差最差个例','逐一剔除后宏均差范围'],rows)
    rows = []
    for a,b in PAIRS:
        key = a+'-'+b
        r = q['pairs'][key]
        for reg in ('WT','TC','ET'):
            d = r['common'][reg]
            sd = audit['common_surface_dice_2mm'][key][reg]
            rows.append([NAMES[a]+' 对 '+NAMES[b],reg,d['n'],effect(d['dice']),effect(d['hd95_mm']),effect(sd),
                         ', '.join(c[-3:] for c in d['lost']) or '—',', '.join(c[-3:] for c in d['new']) or '—'])
    table('共同非空患者的配对均差',['候选对参照','区','人数','Dice','HD95','2 mm Surface Dice','转空 ID','转非空 ID'],rows)
    lines.extend(['共同非空要求真值和两组预测均非空。转空及转非空 ID 按全组列出。2 mm Surface Dice 为双向表面点中最近距离不超过 2 mm 的占比，差用百分点，仅作探索。',''])
    for group,name,reg in [('positive','ET 阳性','ET'),('small','小 ET','ET'),('low','低分 TC','TC')]:
        sub = s[group]
        rows = []
        for a,b in PAIRS:
            r = sub['pairs'][a+'-'+b]
            rows.append([NAMES[a]+' 对 '+NAMES[b]]+[effect(r[v]) for v in ('macro_dice','macro_hd95_mm',reg+'_dice',reg+'_hd95_mm')])
        table(name+f" {sub['n']} 人配对均差",['候选对参照','宏 Dice','宏 HD95',reg+' Dice',reg+' HD95'],rows)
    rows = []
    for a,b in PAIRS:
        key = a+'-'+b
        def both(r):
            return f"{r['macro_dice']:+.4f} / {r['macro_hd95_mm']:+.4f}"
        rows.append([NAMES[a]+' 对 '+NAMES[b],both({k:v['mean'] for k,v in q['pairs'][key].items() if k.startswith('macro_')})]+
                    [both(s['sensitivity'][k][key]) for k in ('086','298','281','086_298_281')])
    table('敏感性分析',['宏 Dice / 宏 HD95 均差','全部','去 086','去 298','去 281','三例均去'],rows)
    lines.append('敏感性分析仅用于解释患者影响。所有筛选按 55 人全组判定。')
    (root/'分项结果.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    render(Path(sys.argv[1]))
