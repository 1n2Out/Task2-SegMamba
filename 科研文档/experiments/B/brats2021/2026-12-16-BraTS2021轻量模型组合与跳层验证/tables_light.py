"""Generate the numeric appendix directly from summary.json. No patient data required."""
from pathlib import Path
import json
import sys


def effect(x,n=4,f='mean'):
    lo,hi = x['ci95']
    return f"{x[f]:+.{n}f} [{lo:+.{n}f}, {hi:+.{n}f}]".replace('-','−')


def ids(cases):
    return ', '.join(c[-5:] for c in cases) or '—'


def failed(check):
    names = dict(parameters='减参',speed='节时',p90='P90',total='总时',peak='显存',
                 empty='ET 阳性空预测',nonempty_zero='ET 阳性非空零重叠',fp_cases='ET 阴性误报')
    return '、'.join(names.get(k,k.replace('macro','宏').replace('_dice',' Dice').replace('_hd95',' HD95'))
                   for k,v in check['gates'].items() if not v) or '—'


def render(root):
    s = json.loads((root/'summary.json').read_text())
    t = s['time']
    arms = ['O','A','AB','AI']
    pairs = list(s['all']['pairs'])
    lines = ['# BraTS2021 轻量模型四组分项结果','',
        '[实验正文](../2026-12-16-BraTS2021轻量模型组合与跳层验证.md) · [统计快照](summary.json) · [生成脚本](tables_light.py)','',
        'O 为完整原版，A 为轻量 decoder2 加 encoder5 投影旁路，AB 为 A 加 P4，AI 为 A 直接跳过首级两层。质量差为前者减后者，节时比例为 1 减前者耗时与后者耗时的比值。Dice 差用百分点，HD95 用 mm。方括号为患者配对 95% 区间。带符号的零由舍入产生。','']
    def table(title,columns,rows):
        lines.extend(['## '+title,'','| '+' | '.join(columns)+' |','|---|'+'---:|'*(len(columns)-1)])
        lines.extend('| '+' | '.join(map(str,row))+' |' for row in rows)
        lines.append('')

    table('整卷开销',['方法','中位秒','P90 秒','总秒','已分配峰值 GiB'],
          [[k]+[f"{t['first']['levels'][k][f]:.4f}" for f in ('median','p90','total','peak_gib')] for k in arms])
    rows = []
    for k in pairs+['AI-AB']:
        r = t['first']['pairs'][k]
        rep = [t[x]['pairs'][k]['median'] for x in ('repeat_first','repeat_reverse','repeated_mean')]
        rows.append([k,effect(r,2,'median'),f"{r['total_gain']:+.2f}",f"{r['positive']} / {r['zero']} / {r['negative']}",
                     ' / '.join(f'{v:+.2f}' for v in rep),effect(r['seconds_saved'],4,'median')])
    table('逐人配对节时',['比较','中位节时 %','总节时 %','快 / 平 / 慢','复测 16 人首轮 / 反序 / 两轮先平均 %','节省秒数中位'],rows)
    table('按首轮起始组分层',['比较']+[k+f" 起始 {t['by_first'][k]['n']} 人" for k in arms],
          [[key]+[effect(t['by_first'][k]['pairs'][key],2,'median') for k in arms] for key in pairs])
    lines.extend(['分层为配对中位节时百分比。16 人反序复测的首轮起始方法各 4 人。区间仅描述单卡单次会话的患者抽样。',''])
    q = s['all']
    for f,name in [('dice','Dice'),('hd95_mm','HD95')]:
        keys = [r+'_'+f for r in ('macro','WT','TC','ET')]
        table(name+' 绝对均值',['方法','宏','WT','TC','ET'],
              [[k]+[f"{q['levels'][k][v]:.5f}" for v in keys] for k in arms])
        table(name+' 配对均差',['比较','宏','WT','TC','ET'],
              [[k]+[effect(q['pairs'][k][v],5) for v in keys] for k in pairs])
        rows = []
        for key in pairs:
            r = q['pairs'][key]
            v = r[keys[0]]
            counts = [f"{r[k]['better']} / {r[k]['tied']} / {r[k]['worse']}" for k in keys]
            rows.append([key,f"{v['median']:+.5f}",*counts,f"{v['worst']:+.4f}（{v['worst_case'][-5:]}）",
                         ' 至 '.join(f'{x:+.5f}' for x in v['loo_range'])])
        table(name+' 患者分布',['比较','宏差中位','宏 好 / 平 / 差','WT 好 / 平 / 差','TC 好 / 平 / 差',
              'ET 好 / 平 / 差','宏最差个例','逐一剔除后宏均差范围'],rows)
    rows = []
    for key in pairs:
        r = q['pairs'][key]
        for reg in ('WT','TC','ET'):
            d = r['common'][reg]
            rows.append([key,reg,d['n'],effect(d['dice']),effect(d['hd95_mm']),effect(d['surface2mm']),
                         ', '.join(c[-5:] for c in d['lost']) or '—',', '.join(c[-5:] for c in d['new']) or '—'])
    table('共同非空配对均差',['比较','区','人数','Dice','HD95','2 mm Surface Dice','转空 ID','转非空 ID'],rows)
    lines.extend(['共同非空要求真值和两组预测均非空。转空及转非空 ID 按全组列出。2 mm Surface Dice 为双向表面点中最近距离不超过 2 mm 的占比，差用百分点，仅作探索。',''])
    for g,name,reg in [('positive','ET 阳性','ET'),('small','小 ET','ET'),('low','低分 TC','TC')]:
        sub = s[g]
        table(name+f" {sub['n']} 人配对均差",['比较','宏 Dice','宏 HD95',reg+' Dice',reg+' HD95'],
              [[k]+[effect(sub['pairs'][k][v]) for v in ('macro_dice','macro_hd95_mm',reg+'_dice',reg+'_hd95_mm')] for k in pairs])
    table('预定筛选',['比较','187 人全组','未通过条件','旧宏 HD95 不升','180 人去重','去重未通过条件'],
          [[key,'通过' if check['passed'] else '未通过',failed(check),'是' if check['old_hd95'] else '否',
            '通过' if s['sensitivity'][key]['passed'] else '未通过',failed(s['sensitivity'][key])]
           for key,check in s['criteria'].items() if 'passed' in check])
    lines.extend(['增量以 A 为参照，总体以 O 为参照。判定用未舍入值。去重仅作敏感性分析。[逐项判据](registration.txt)',''])
    table('阳性低覆盖',['方法','ET 召回低于 10% 的 ID','其中召回低于 1% 的 ID','阳性累计漏分体素','阳性累计误报体素'],
          [[k,ids(v['below10']),ids(v['below1']),v['false_negatives'],v['false_positives']] for k,v in q['levels'].items()])
    table('阴性与阳性风险',['方法','空预测 / 非空零重叠 / 阴性误报人数','阴性误报体素数','阳性 ET 平均召回率 %'],
          [[k,' / '.join(str(len(q['levels'][k][f])) for f in ('empty','nonempty_zero','fp_cases')),
            q['levels'][k]['fp_voxels'],f"{q['levels'][k]['recall']:.4f}"] for k in arms])
    table('ET 风险患者',['方法','阳性空预测','阳性非空零重叠','阴性误报'],[
          [k]+[ids(v[f]) for f in ('empty','nonempty_zero','fp_cases')] for k,v in q['levels'].items()])
    table('逐例宏 Dice 大幅变化',['比较','下降超过 1 个百分点 ID','提高超过 1 个百分点 ID'],
          [[k]+[', '.join(c[-5:] for c in q['pairs'][k][f]) or '—' for f in ('drops','gains')] for k in pairs])
    fd = s['fidelity']
    table('四分类改判',['相对 A','中位数','总数','改对','改错','错类转换','净改对中位数'],
          [[k]+[v[f] for f in ('changed_median','changed_total','corrected','damaged','both_wrong')]+
           [effect(v['net_corrected'],1,'median')] for k,v in fd['levels'].items()])
    table('保留原预测',['比较','每人减少改判中位数','减少 / 同 / 增加人数','相对减少比例中位数 %','比例有效人数'],
          [[k,effect(v['saved'],1,'median'),' / '.join(str(v['saved'][f]) for f in ('positive','zero','negative')),
            effect(v['relative'],2,'median') if v['relative'] else '—',v['denominator']] for k,v in fd['savings'].items()])
    table('两个轻量方案的直接比较',['参照范围','AI 对 AB 再节时 %','AB 对 AI 宏 Dice 差','AB 对 AI 宏 HD95 差','AI 比 AB 多改判的中位数'],
          [[name,effect(t[period]['pairs']['AI-AB'],2,'median'),effect(s[g]['pairs']['AB-AI']['macro_dice'],5),
            effect(s[g]['pairs']['AB-AI']['macro_hd95_mm'],5),effect(s[fdname]['savings']['AB-AI']['saved'],1,'median')]
           for name,g,period,fdname in [('全组','all','first','fidelity'),('去重','distinct','distinct','fidelity_distinct')]])
    table('排除七对重合影像后',['比较','180 人配对中位节时 %','宏 Dice 均差','宏 HD95 均差','下降超过 1 个百分点人数'],
          [[k,effect(t['distinct']['pairs'][k],2,'median'),effect(s['distinct']['pairs'][k]['macro_dice'],5),
            effect(s['distinct']['pairs'][k]['macro_hd95_mm'],5),len(s['distinct']['pairs'][k]['drops'])] for k in pairs])
    lines.extend(['以上去重分析仅用于检查结论是否依赖已知的验证集重复影像。筛选始终按全组 187 人判定。',''])
    (root/'分项结果.md').write_text('\n'.join(lines))


if __name__=='__main__':
    render(Path(sys.argv[1]))
