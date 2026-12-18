"""Use the same patient estimands and audits as the primary 30% comparison."""
from pathlib import Path
import sys

import spec_d as study
import aggregate
import verify30
import case_checks
import tables30
import bundle30


def summarize(root,out):
    year,budget = study.run_id(root)
    meta = study.read(root/'protocol.json')
    assert meta['registration']==study.REG and meta['budget']==budget
    _,anchor = study.anchor(year,meta['mode']=='formal')
    assert meta['anchor']==str(anchor)
    aggregate.main(root,out,study)
    verify30.audit(out)
    case_checks.main(out,study.METHODS,study.PAIRS)
    with (out/'分项结果.md').open('x') as f:
        f.write(tables30.make(out,study.METHODS,study.PAIRS))
    bundle30.bundle(out,study)


if __name__=='__main__':
    summarize(Path(sys.argv[1]),Path(sys.argv[2]))
