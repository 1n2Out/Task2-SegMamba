"""Create the per-year Chinese report from a complete, audited cohort."""
from pathlib import Path
import sys

from study import ARMS,PAIRS,HERE,read,rows,sha
from effects import REGIONS


def signed(v,n=4):
    return f'{v:+.{n}f}'.replace('-','−')


def ci(s,median=False,digits=4,key='ci95'):
    x = s['median' if median else 'mean']
    lo,hi = s[key]
    return f'{signed(x,digits)} [{signed(lo,digits)}, {signed(hi,digits)}]'


def short(ids):
    return '、'.join(c.split('_')[-1] for c in ids) or '无'


def table(buf,header,body):
    buf.append('| '+' | '.join(header)+' |')
    buf.append('|---|'+'---:|'*(len(header)-1))
    for row in body:
        assert len(row)==len(header)
        buf.append('| '+' | '.join(str(c) for c in row)+' |')
    buf.append('')


def make(out,arms=ARMS,pairs=PAIRS):
    s = read(out/'summary.json')
    a = read(out/'audit.json')
    assert a['summary']==sha(out/'summary.json')
    m = read(out/'protocol.json')
    y = m['year']
    q = s['quality']
    main,small,low = q['all'],q['small'],q['low']
    formal = s['mode']=='formal'
    family = 6 if s['budget']==30 else 8
    name = '六组验证' if family==6 else f"{s['budget']}% 档四组验证"
    script = ('../' if family==6 else '../../'+HERE.name+'/')+'tables30.py'
    title = '正式场' if formal else '共享卡质量复核场'
    lines = [f'# BraTS{y} {name} · {title}','',
             f"{main['n']} 人首轮 · {m['gpu']} · [预登记](../registration.txt) · [统计快照](summary.json) · [独立复核](audit.json) · [表格脚本]({script})",'',
             '质量差均为候选减参照。Dice 与召回用百分数，差为百分点，HD95 用 mm。方括号为患者配对 bootstrap 区间，10,000 次，seed 42。小数显示不参与判定。','',
             '## 原版参照与判定','']
    if not formal:
        lines+=['此场主动限速，未保留耗时。仅报告质量核查及资源观察，正式筛选待独立计时场。','']
    def status(k):
        if k=='O':
            return '参照'
        gates = s['gates'][k]
        names = dict(empty='ET 阳性空预测',nonempty_zero='ET 阳性非空零重叠',fp_cases='ET 阴性误报',
                     peak_gib='峰值显存',parameters='减参')
        if gates['failed']:
            return '、'.join(names.get(f,f.replace('_hd95_mm',' HD95').replace('_dice',' Dice').replace('macro','宏')) for f in gates['failed'])
        return '全部通过' if formal else '未见超限'
    table(lines,['方法','整网减参 %','参数','宏 Dice','宏 HD95','降超 1 点人数','未通过的项目或状态'],[
        [k,f"{s['cost'][k]['reduction_pct']:.4f}",f"{s['cost'][k]['parameters']:,}",
         f"{main['levels'][k]['macro_dice']:.4f}",f"{main['levels'][k]['macro_hd95_mm']:.4f}",
         len(main['pairs'][k+'-O']['drops']) if k!='O' else '—',status(k)] for k in arms])
    lines+=['[逐人表](paired.csv) · [逐人差值](deltas.csv) · [全部均差和区间](effects.csv) · [全部判空转换](switches.json)','',
            '## 绝对值与配对差','']
    for r in ['macro','WT','TC','ET']:
        lines+=['### '+('宏平均' if r=='macro' else r),'']
        f,g = r+'_dice',r+'_hd95_mm'
        body = []
        for x,b in pairs:
            d = main['pairs'][x+'-'+b]
            ca,ref = main['levels'][x],main['levels'][b]
            body.append([x+' 对 '+b,f"{ca[f]:.4f} / {ref[f]:.4f}",ci(d[f]),
                          f"{ca[g]:.4f} / {ref[g]:.4f}",ci(d[g])])
        table(lines,['候选对参照','Dice 候选 / 参照','差及 95% 区间','HD95 候选 / 参照','差及 95% 区间'],body)
    lines+=['### 预登记的宏 Dice 比较','',
            f'最后一列为 {family} 个比较的 Bonferroni 双侧区间。只有 V-Auto 本档两年均过原版筛选，且同一比较两年下限均大于零，才能按登记支持一致优势。','']
    table(lines,['候选对参照','参数差','95% 区间',f'{100-5/family:.4f}% 区间'],[
        [x+' 对 '+b,f"{s['cost'][x]['parameters']-s['cost'][b]['parameters']:+,}",
         ci(main['pairs'][x+'-'+b]['macro_dice']),ci(main['pairs'][x+'-'+b]['macro_dice'],key='ci_family'+str(family))]
        for x,b in pairs if b!='O'])
    lines+=['## 分布与固定亚组','']
    body = []
    for x,b in pairs:
        pair = main['pairs'][x+'-'+b]
        row = [x+' 对 '+b]
        for f in ['macro_dice','macro_hd95_mm']:
            d = pair[f]
            row.extend([signed(d['median']),f"{d['better']} / {d['tied']} / {d['worse']}"])
        row.extend([len(pair['drops']),short([pair['macro_dice']['worst_case']])+' '+signed(pair['macro_dice']['worst'])])
        body.append(row)
    table(lines,['候选对参照','宏 Dice 差中位','好 / 平 / 差','宏 HD95 差中位','好 / 平 / 差','下降超 1 点','最低 Dice 差病例及差值'],body)
    lines+=[f"小 ET {small['n']} 人，低分 TC {low['n']} 人。小 ET 召回按每人命中体素数除以真值体素数再等权平均。[分组](groups.json)",'']
    table(lines,['候选对参照','小 ET 召回 候选 / 参照','召回差及 95% 区间','小 ET Dice 差','低分 TC Dice 差','低分 TC HD95 差'],[
        [x+' 对 '+b,f"{small['levels'][x]['recall']:.3f} / {small['levels'][b]['recall']:.3f}",
         ci(small['pairs'][x+'-'+b]['recall'],digits=3),ci(small['pairs'][x+'-'+b]['ET_dice'],digits=3),
         ci(low['pairs'][x+'-'+b]['TC_dice'],digits=3),ci(low['pairs'][x+'-'+b]['TC_hd95_mm'],digits=3)] for x,b in pairs])
    lines+=['## 判空与边界','',f"ET 阳性 {main['positive']} 人，阴性 {main['n']-main['positive']} 人。1 体素为 1 mm³。远处误报要求真值非空、26 连通分量与真值无交集且最近距离超过 20 mm。",'']
    risk = [r for r in rows(out/'risks.csv') if r['region']=='ET']
    table(lines,['方法','阳性空','阳性非空零重叠','阴性误报人数','阴性误报体素','远处误报人数','远处误报体素'],[
        [r['method']]+[r[k] for k in ['positive_empty','positive_zero_nonempty','negative_fp_count','negative_fp_voxels','remote_cases','remote_voxels']] for r in risk])
    lines+=['[逐人逐区](regions.csv) · [逐个无交集分量](components.csv) · [各区风险](risks.csv) · [标签改判](changes.csv) · [表面距离复算](surfaces.csv)','',
            '下表分母为真值、候选与参照均非空者。最后一列将 ET 判空转换造成的距离差按全部患者数平均，用于区分判空与定位。','']
    body = []
    for x,b in pairs:
        d = main['pairs'][x+'-'+b]['common']
        for r in REGIONS:
            z = d[r]
            body.append([x+' 对 '+b,r,z['n'],ci(z['dice']),ci(z['hd95_mm']),
                         len(z['new']),len(z['lost']),signed(z['hd95_mm_contribution']['switch']) if r=='ET' else '—'])
    table(lines,['候选对参照','区域','共同非空人数','Dice 差及 95% 区间','HD95 差及 95% 区间','空转非空','非空转空','ET 转换贡献 mm'],body)
    lines+=['## 历史风险病例','',
            '每格为命中体素 / 预测体素。阴性病例的预测体素均为误报。323 和 01366 为补充复查。[命中、远处误报及距离明细](focus.csv)','']
    focal = rows(out/'focus.csv')
    body = []
    for c in dict.fromkeys(x['case'] for x in focal):
        z = {r['method']:r for r in focal if r['case']==c}
        body.append([short([c]),z['O']['region'],z['O']['truth']]+[z[k]['hits']+' / '+z[k]['pred'] for k in arms])
    table(lines,['病例','分区','真值体素']+arms,body)
    if y==2021:
        focus = read(out/'coverage_01147.json')['methods']
        lines+=['[01147 的 WT 分量覆盖和双向距离](coverage_01147.json)需结合 1,137 体素分量的实际命中数解读。01664 仅计与 ET 真值分离且距离超过 20 mm 的误报。','']
        table(lines,['方法','01147 命中 / 1,137','WT HD95','WT 真值表面距离 >20 mm 的点','01664 远处 ET 误报体素'],[
            [k,focus[k]['hits_1137'],f"{focus[k]['wt_hd95_mm']:.4f}",focus[k]['gt_to_pred_over20'],
             next(r['remote_voxels'] for r in focal if r['case'].endswith('01664') and r['method']==k)] for k in arms])
        lines+=['## 敏感性复算','','下列两次剔除独立开展，均保留完整队列作为主结果。','']
        table(lines,['范围','人数','候选对参照','宏 Dice 差及 95% 区间','宏 HD95 差及 95% 区间','阴性 ET 误报人数 候选 / 参照'],[
            [name,q[tag]['n'],x+' 对 '+b,ci(q[tag]['pairs'][x+'-'+b]['macro_dice']),
             ci(q[tag]['pairs'][x+'-'+b]['macro_hd95_mm']),
             f"{len(q[tag]['levels'][x]['fp_cases'])} / {len(q[tag]['levels'][b]['fp_cases'])}"]
            for tag,name in [('without_overlap','去跨年重合'),('without_pilot','去先导')] for x,b in pairs])
    lines+=['## 开销与复核','','构建用时仅指 CPU 从已载入的父模型和已锁定配置构建副本，包含拷贝。采谱、分配和指纹核验另计。','']
    t = s['timing']['first']
    table(lines,['方法','FP32 状态字节','CPU 构建秒','显存峰值 GiB']+(['整卷中位秒','P90 秒','总秒'] if formal else []),[
        [k,f"{s['cost'][k]['state_bytes']:,}",f"{s['cost'][k]['cpu_build_s']:.4f}" if k!='O' else '—',
         f"{t['levels'][k]['peak_gib']:.4f}"]+([f"{t['levels'][k][f]:.4f}" for f in ['median','p90','total']] if formal else []) for k in arms])
    if formal:
        lines+=['逐人节时为参照减候选后除以参照。首轮报告中位数和患者配对区间。复测先平均指逐人逐组先对两轮耗时取平均，再算节时中位数。','']
        table(lines,['候选对参照','首轮节时 % 及 95% 区间','总节时 %','复测子组首轮 %','反序 %','先平均 %'],[
            [x+' 对 '+b,ci(t['pairs'][x+'-'+b],True,2),signed(t['pairs'][x+'-'+b]['total_gain'],2)]+
            [signed(s['timing'][key]['pairs'][x+'-'+b]['median'],2) for key in ['repeat_first','repeat_reverse','repeat_mean']] for x,b in pairs])
        lines+=[f"计时 {a['timings']} 条，{len(m['repeated'])} 人反序，复测掩膜差异 {a['repeat_different_masks']} 份。[计时](timing.csv)",'']
    else:
        lines+=['[显存记录](memory.csv)仅供复核共享场资源使用。','']
    matched = "历史 O、V-Fixed、E" if family==6 else "30% 场 O"
    lines+=[f"共复核 {a['masks']} 份掩膜、{a['regions']} 个患者与方法分区组合，独立 HD95 最大绝对误差 {a['max_hd95_error']:.3g} mm。与{matched} 的 {a['prior_masks']} 份比较中，{a['prior_differences']} 份有差异，合计 {a['prior_voxel_differences']} 个体素。",'',
            '[历史复现](replay.csv) · [参数与成本](levels.csv) · [分层节省](layers.csv) · [块级份额](blocks.csv) · [配置](protocol.json) · [完整性复核](audit.json)']
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    path = Path(sys.argv[1])
    with (path/'分项结果.md').open('x') as f:
        f.write(make(path))
