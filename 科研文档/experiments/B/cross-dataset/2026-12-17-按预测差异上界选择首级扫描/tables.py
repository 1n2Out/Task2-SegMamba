from pathlib import Path
import sys,json
from collections import Counter
def read(p):return json.loads(p.read_text())

def fmt(d,field='mean',n=4):
    return (f"{d[field]:+.{n}f} ["+', '.join(f'{x:+.{n}f}' for x in d['ci95'])+']').replace('-','−')

def main(root):
    stats=read(root/'evaluation.json')['conditions']
    choices=read(root/'selection.json')['conditions']
    output=['# 首级选择的逐项结果','','[实验报告](../2026-12-17-按预测差异上界选择首级扫描.md) · [逐人结果](patients.csv) · [掩膜计数](bounds.csv) · [统计快照](evaluation.json)','',
        'I 直接跳层，P4 共享更新，F 完整扫描。每对以同场完整扫描为分母，A 为历史轻量模型。首轮患者等权，Dice 用百分数，差值为百分点，HD95 用 mm。方括号为患者配对 95% 区间。','']
    def table(name,head,rows):
        output.extend(['## '+name,'','| '+' | '.join(head)+' |','|---|'+'---:|'*(len(head)-1)])
        output.extend('| '+' | '.join(map(str,row))+' |' for row in rows)
        output.append('')
    rows=[]
    for name,v in choices.items():
        for arm in ('I','P4'):
            x=v['primary']
            rows.append([name,arm]+[' / '.join(f"{100*x[f]['means'][arm][r]:.4f}" for r in ('WT','TC','ET')) for f in ('U','gap')]+[x['switches'][arm],x['U']['pick'],x['gap']['pick']])
    table('校准上界与预测间差异（百分点）',['父权重','候选','平均上界 WT / TC / ET','平均差异 WT / TC / ET','判空切换','上界选','一致性选'],rows)
    rows=[]
    for name,v in choices.items():
        for f in ('U','gap'):
            cnt=Counter(x[f]['pick'] for x in v['shifts'])
            rows.append([name,'上界' if f=='U' else '一致性',' / '.join(str(cnt[k]) for k in ('I','P4','F')),
                ' / '.join(str(v['draws'][f].get(k,0)) for k in ('I','P4','F'))])
    table('校准抽样敏感性',['权重','规则','不同起点 I / P4 / F','千次随机 I / P4 / F'],rows)
    rows=[]
    for name,val in stats.items():
        for k,y in val['arms'].items():
            for a,z in y['primary']['arms'].items():
                rows.append([name+' · '+k,a]+[f"{z[f]:.4f}" for f in ('median','p90','total','peak')]+[f"{y['calibration_s'][a]:.4f}"])
    table('各场完整 F 与相应候选 C 的首轮开销',['父权重与比较','组','中位 s','P90 s','合计 s','峰值 GiB','另列校准 s'],rows)
    output+=['同场的 F 可复用，2020 A 对 I 和对 P4 是两场，完整预测逐体素一致。不得相减异场耗时。','']
    for key,title in [('primary','不含校准'),('full','全部开发验证'),('distinct','另去除跨年重复')]:
        sub=[(n,k,y[key]) for n,v in stats.items() for k,y in v['arms'].items() if key in y]
        rows=[]
        for n,k,x in sub:
            z=x['quality']
            rows.append([n,k,x['n'],fmt(x['saving'],'median',2),fmt(z['macro_dice']),fmt(z['macro_hd95_mm']),
                         len(x['drops']),', '.join(f for f,b in x['gates'].items() if not b) or '通过'])
        table(title,['父权重','方法','人数','配对中位节时 %','宏 Dice 差','宏 HD95 差','下降超 1 点','失败项'],rows)
        if key!='primary': continue
        for metric in ('dice','hd95_mm'):
            rows=[]
            for n,k,x in sub:
                for a,z in x['arms'].items():
                    rows.append([n+' · '+k,a]+[f"{z['quality'][r+'_'+metric]:.4f}" for r in ('macro','WT','TC','ET')])
                rows.append([n+' · '+k,'差']+[fmt(x['quality'][r+'_'+metric]) for r in ('macro','WT','TC','ET')])
            table('主分析 '+metric,['父权重与比较','组','宏','WT','TC','ET'],rows)
        rows=[]
        for n,k,x in sub:
            def risk(z):return ' / '.join(str(len(z[f])) for f in ('positive_empty','zero','fp'))+' / '+str(z['fp_voxels'])
            rows.append([n,k,risk(x['arms']['F']),risk(x['arms']['C']),x['small_recall']['n'],fmt(x['small_recall']),
                         x['low_tc']['n'],fmt(x['low_tc'])])
        table('主分析风险',['父权重','方法','完整 空 / 零 / 误报 / 体素','候选 空 / 零 / 误报 / 体素','小 ET 人数','召回差','低 TC 人数','TC Dice 差'],rows)
    output+=['ET 空指阳性空预测，零指阳性预测非空但无交集，误报用阴性人数和总体素。共同非空子组、差值方向和逐一剔除均差范围见 [evaluation.json](evaluation.json)。','']
    with (root/'分项结果.md').open('x') as f:f.write('\n'.join(output))

if __name__=='__main__':main(Path(sys.argv[1]))
