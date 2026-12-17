"""Post hoc checks of absolute latency drift and paired speed on observed cases."""
import csv
import json
from pathlib import Path
import sys
import numpy as np


def run(out):
    with (out/'paired.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==55
    def col(k):
        return np.array([float(r[k]) for r in rows])
    trigger = col('trigger')>0
    index = np.arange(len(rows))
    result = {}
    for label, mask in [('first27',index<27),('last28',index>=27),('trigger',trigger),('no_trigger',~trigger)]:
        stats = dict(n=int(mask.sum()), triggers=int(trigger[mask].sum()))
        for method in ('orig','E2','F10','R2'):
            sec = col(method+'_seconds')[mask]
            ref = col('orig_seconds')[mask]
            stats[method] = dict(median=float(np.median(sec)), fastest=float(sec.min()),
                slowest=float(sec.max()), median_paired_reduction=float(np.median(100*(1-sec/ref))),
                total_reduction=float(100*(1-sec.sum()/ref.sum())),
                median_diff_s=float(np.median(sec-ref)),
                diff_vs_E2_s=float(np.median(sec-col('E2_seconds')[mask])),
                gain_vs_E2_pp=float((col(method+'_macro_dice')-col('E2_macro_dice'))[mask].mean()),
                diff_vs_F10_s=float(np.median(sec-col('F10_seconds')[mask])))
        result[label] = stats
    result['position_counts'] = {name:[sum(r['order'].split()[j]==name for r in rows) for j in range(4)]
                                 for name in ('orig','E2','F10','R2')}
    result['slowest_7_are_triggers'] = bool(np.all(trigger[np.argsort(-col('R2_seconds'))[:7]]))
    result['trigger_fraction_of_R2_time'] = float(col('R2_seconds')[trigger].sum()/col('R2_seconds').sum())
    result['extra_time_s_trigger_vs_orig'] = float((col('R2_seconds')-col('orig_seconds'))[trigger].sum())
    result['saved_time_s_no_trigger_vs_orig'] = float((col('orig_seconds')-col('R2_seconds'))[~trigger].sum())
    # Quality-only replay of switching to F10 on the same seven patients.
    delta = col('F10_macro_dice') - col('E2_macro_dice')
    result['F10_if_triggered'] = dict(gain_pp=float(delta[trigger].sum()/len(rows)),
        triggered_mean_pp=float(delta[trigger].mean()),
        hd_change_mm=float((col('F10_macro_hd95_mm')-col('E2_macro_hd95_mm'))[trigger].sum()/len(rows)),
        improved=int((delta[trigger]>0).sum()), worse=int((delta[trigger]<0).sum()))
    (out/'sensitivity.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    run(Path(sys.argv[1]))
