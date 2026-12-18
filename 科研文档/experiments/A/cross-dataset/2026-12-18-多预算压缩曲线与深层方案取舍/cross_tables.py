"""将六场分别复核过的正式指标按共同列名并排排版。只依赖随文产物。"""
from spec_d import C,D,read,rows,sha
from frontier import directory

LABELS={'fp_cases':'阴性 ET 误报','empty':'ET 阳性空预测','nonempty_zero':'ET 非空零重叠',
        'parameters':'参数','peak_gib':'显存'}
LABELS.update({a+'_'+b:a+' '+label for a in ['macro','WT','TC','ET']
            for b,label in [('dice','Dice'),('hd95_mm','HD95')]})
LABELS={k:v.replace('macro','宏') for k,v in LABELS.items()}


def n(x,p=3):
    return ('{0:.'+str(p)+'f}').format(float(x))


def d(x,p=3):
    return ('{0:+.'+str(p)+'f}').format(float(x)).replace('-','−')


def interval(x,y,z,p=3):
    return f"{d(x,p)} [{d(y,p)}, {d(z,p)}]"


def pair(q,group,key,field):
    return q['quality'][group]['pairs'][key][field]


def show(s,p=3):
    return interval(s['mean'],*s['ci95'],p)


def table(out,header,body):
    width=len(header)
    assert all(len(row)==width for row in body)
    out+=['| '+' | '.join(map(str,r))+' |' for r in [header,['---']+['---:']*(width-1)]+body]+['']


def main():
    assert __debug__
    audit=read(D/'curve_audit.json')
    assert audit['formal']
    for file,h in audit['inputs'].items():
        assert sha(D/file)==h
    assert sha(D/'timing_summary.csv')==read(D/'timing_check.json')['output']
    assert sha(D/'omit_one_quality.csv')==read(D/'sensitivity_audit.json')['outputs']['omit_one_quality.csv']
    nfiles=read(D/'agreement_audit.json')
    assert sum(a['checked_masks'] for a in nfiles['checked'])==3388
    def keyed(name):
        return {(int(r['year']),int(r['budget']),r['method']):r for r in rows(D/name)}
    timing=keyed('timing_summary.csv')
    changed=keyed('agreement.csv')
    leave=keyed('omit_one_quality.csv')
    assert set(leave)==set(changed)=={k for k in timing if k[2]!='O'}
    assert len(timing)==28 and len(leave)==22
    result,latency,repeat,risk,stable,alternatives,links=[],[],[],[],[],[],[]
    for y in [2020,2021]:
        for budget in [30,40,50]:
            f=directory(y,budget,True)
            link=(f'../{C.name}/' if budget==30 else '')+f.name
            label=f'{y} 年 {budget}%'
            links.append([f'[{label}]({link}/分项结果.md)',f'[判定]({link}/summary.json)',
                f'[患者]({link}/paired.csv)',f'[区间]({link}/effects.csv)',f'[误报]({link}/risks.csv)',
                f'[采样]({link}/timing.csv)',f'[审计]({link}/audit.json)',f'[校验]({link}/outputs.sha256)'])
            q=read(f/'summary.json')
            assert sha(f/'summary.json')==read(f/'audit.json')['summary']
            rows_in={r['method']:r for r in rows(f/'levels.csv')}
            remote={r['method']:r for r in rows(f/'risks.csv') if r['region']=='ET'}
            for k in ('O','V-Auto','W','P-L1','V-Fixed','E'):
                if k not in rows_in:
                    assert budget!=30 and k in ('V-Fixed','E')
                    continue
                record=rows_in[k]
                tag=(y,budget,k)
                t=timing[tag]
                earlier=[f'{y} · {budget}%',k]
                latency.append(earlier+[f"{int(record['parameters']):,}",n(record['reduction_pct'],4),
                    n(record['cpu_build_s']) if k!='O' else '—',n(t['median_s'],4),n(t['p90_s'],4),n(t['total_s'],2),
                    n(t['peak_gib']),interval(t['first_pct'],t['lo95'],t['hi95']) if k!='O' else '—'])
                h=remote[k]
                risk.append(earlier+[record['empty'],record['nonempty_zero'],f"{record['fp_cases']}/{h['negative']}",
                    f"{int(record['fp_voxels']):,}",h['remote_cases'],h['remote_components'],
                    f"{int(h['remote_voxels']):,}",n(record['small_recall']),n(record['low_TC'])])
                if k=='O':
                    continue
                key=k+'-O'
                g=q['gates'][k]
                assert g['passed']==(record['passed']=='True')
                score=pair(q,'all',key,'macro_dice')
                result.append(earlier+[show(score,4),show(pair(q,'all',key,'macro_hd95_mm'),4),
                    d(score['median'],4),'/'.join(str(score[a]) for a in ('better','tied','worse')),
                    record['drops'],'、'.join(LABELS[nm] for nm in g['failed']) or '通过'])
                repeat.append(earlier+[d(t['mean_saved_ms']),d(t['total_pct']),d(t['repeat_first_pct']),
                    d(t['repeat_reverse_pct']),d(t['repeat_mean_pct']),f"{t['flipped']}/{t['repeated']}",
                    n(t['abs_change_repeat_ms'])])
                v=changed[tag]
                mark=leave[tag]
                assert g['quality']==(mark['quality_pass']=='True')
                stable.append(earlier+[n(v['changed_median'],1),n(v['changed_p90'],1),n(v['mean_abs_macro_dice_pp'],4),
                    show(pair(q,'small',key,'recall')),show(pair(q,'low',key,'TC_dice')),
                    f"{mark['quality_pass_omit_one']}/{mark['n']}",mark['changes_status'].replace('|','、') or '—'])
                if y==2021:
                    skip=[]
                    for group in ('without_overlap','without_pilot'):
                        skip.extend(show(pair(q,group,key,field),4) for field in ('macro_dice','macro_hd95_mm'))
                    alternatives.append([str(budget)+'%',k,*skip])
    assert len(result)==len(repeat)==len(stable)==22 and len(latency)==len(risk)==28
    out=['# 六场正式验证的分项对照','',
        'BraTS2020 验证 55 人，BraTS2021 验证 187 人。每场内部独立配对。30% 档复用 P0-1c，E 为减参 35.43% 的结构参照。各档 O 保留全部 67,416,196 个参数。各场首轮为主分析，显示精度不参与判定。','',
        '差值取候选减同场 O，Dice 和召回差用百分点，HD95 用 mm。节时以 O 为分母，正值表示加快。方括号为按患者配对的 95% 百分位区间，10,000 次，seed 42。方法间宏 Dice 优势的判定另见[校正区间](paired_comparisons.csv)。','',
        '## 质量与筛选','',
        '中位、改善／持平／变差人数和下降超过 1 点的人数均为患者宏 Dice 差。末栏列出所有超限项。','']
    table(out,['年份与目标','方法','宏 Dice 差','宏 HD95 差','中位','改善／平／差','降超 1 点','筛选'],result)
    out+=['## 整卷耗时与显存','',
        '构建为从已载入父模型和冻结配置在 CPU 端重建一次的秒数。显存为峰值已分配量，节时为逐患者节时中位数。','']
    table(out,['年份与目标','方法','常驻参数','减参 %','构建 s','中位 s','P90 s','总时 s','显存 GiB','节时 %'],latency)
    out+=['## 计时稳定性','',
        '前两项用全体首轮。其余只用分年固定的 8／17 人。两轮合计按每人的两轮耗时之和计算节时，再取中位数。反号为候选相对 O 首轮与反序节时异号的人数。末列为同一候选两轮耗时绝对差的中位数。反序复测仅作诊断。[完整计量](timing_summary.csv) · [复算](timing_check.json)','']
    table(out,['年份与目标','方法','平均节省 ms','总节时 %','子集首轮 %','反序 %','两轮合计 %','反号','绝对差 ms'],repeat)
    out+=['## ET 判空与分组', '',
        '阳性空预测、非空零重叠分母为 50／181 人。阴性体积是所有 ET 阴性者的误报体素合计。远处列仅来自 ET 阳性者中与真值无交集且最近点严格大于 20 mm 的 26 连通分量。每体素 1 mm³。小 ET 取 25／90 人，低分 TC 取 11／37 人。','']
    table(out,['年份与目标','方法','空预测','非空零重叠','阴性误报','阴性 mm³','远处人数','远处分量','远处 mm³','小 ET 召回 %','低分 TC Dice %'],risk)
    out+=['## 判别变化与逐一剔除','',
        '前两项为相对 O 在整卷上的四分类改判体素数，第三项为逐人宏 Dice 差绝对值的均值，均属补充描述。最后两项为每次去掉一人后仍满足全部质量条件的次数及与完整队列判定不同的被剔除者。完整结果保留所有患者。[改判](agreement.csv) · [条件明细](omit_one.csv) · [事件明细](et_event_changes.csv)','']
    table(out,['年份与目标','方法','改判中位','改判 P90','宏 Dice 绝对差','小 ET 召回差','低分 TC Dice 差','剔除后通过','改变判定的病例'],stable)
    out+=['## 2021 年分开复核','',
        '分别从 187 人剔除重合 7 对对应的 7 人和先导 22 人，得到 180 人和 165 人两个重叠的分析集。165 人全部 ET 阳性，不能核验阴性误报。','']
    table(out,['目标','方法','180 人宏 Dice 差','180 人宏 HD95 差','165 人宏 Dice 差','165 人宏 HD95 差'],alternatives)
    out+=['## 来源','']
    table(out,['分项与分区结果','统计','逐人','配对','风险','计时','复核','原始文件'],links)
    out+=['[排版脚本](cross_tables.py) · [同期的 O](reference.csv) · [已评档的压缩方案](frontier.csv) · [20% 至 50% 秩表](ranks.csv)','']
    with (D/'六场分项.md').open('x') as stream:
        stream.write('\n'.join(out))


if __name__=='__main__':
    main()
