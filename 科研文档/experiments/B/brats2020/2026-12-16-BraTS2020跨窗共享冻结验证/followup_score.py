"""Use the original thresholds and the original reference subgroups."""
import sys
from pathlib import Path
from analyze import data, reduce_time, screen, group_scores, evaluate, digest, read, HERE


def main(out):
    meta = read(out/'protocol.json')
    ids,arms = meta['cases'],meta['methods']
    old = read(out.parent/'protocol.json')
    assert meta['manifest']==old['manifest'] and meta['uuid']==old['uuid']
    assert ids in (old['cases'],old['val'])
    assert meta['timed']==old['timed']
    report = dict(timing=reduce_time(out,meta['timed'],arms,2))
    db,sub = evaluate(out,ids,arms,meta)
    for label,cases in [('all',ids),('timed',meta['timed']),('extra',[c for c in ids if c not in meta['timed']])]:
        report[label] = group_scores(db,cases,arms,sub)
    report['failed'] = screen(report['timing'],report['all'],1 if len(ids)==16 else 3)
    report['sha'] = {p.name:digest(p) for p in (Path(__file__),HERE/'analyze.py',out/'protocol.json',
                                               out/'paired.csv',out/'timing.csv')}
    report['snapshots'] = sorted({read(out/'runs'/f'{c}.json')[k] for c in ids for k in ('before','after')})
    data.write_json(out/'summary.json',report)
    print(report['all']['quality'],report['failed'])


if __name__=='__main__':
    main(Path(sys.argv[1]))
