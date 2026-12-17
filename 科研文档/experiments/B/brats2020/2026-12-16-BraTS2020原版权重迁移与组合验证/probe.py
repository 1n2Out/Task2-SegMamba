"""Exploratory stage-only diagnostics. Run after main inference. No timed measurements."""
import csv
from datetime import datetime,timezone
from pathlib import Path
import sys
import json

import numpy as np
import torch

from design import HERE
from validate_transfer import Quarter, get_image, setup, prev, load, DEVICE, data
from quarter import pool, restore


def distances(x,g,p,d):
    x,g,p,d = (v.float() for v in (x,g,p,d))
    def norm(v):
        return torch.linalg.vector_norm(v)
    detail = x-restore(pool(x))
    update = norm(g-x)
    return dict(update=update/norm(x), detail=norm(detail)/norm(x),
                p_bias=norm(p-g)/norm(g), d_bias=norm(d-g)/norm(g),
                error_vs_update=norm(p-g)/update, identity_error=norm(p-d-detail)/norm(detail))


@torch.inference_mode()
def probe(root):
    m = json.loads((root/'protocol.json').read_text())
    assert json.loads((root/'complete.json').read_text())['cases']==55
    manifest,meta,light,_ = setup()
    assert m['uuid']==meta['uuid'] and meta['timed']==m['repeated'] and meta['grid']==m['grid']
    models = {'O':load(False,meta), 'A':light}
    for k in ['A','original']:
        assert meta[k]['sha256']==m[k]['sha256']
    rows = []
    for c in m['repeated']:
        assert c in manifest['splits']['val']
        x = get_image(c,manifest)[0].to(DEVICE)
        for parent,model in models.items():
            v = model.vit
            g = v.stages[0]
            p,d = Quarter(g,True).eval(), Quarter(g,False).eval()
            for j,(z,a,b) in enumerate(m['grid']):
                patch = x[:,:,z:z+128,a:a+128,b:b+128].contiguous()
                with torch.autocast('cuda',dtype=torch.float16):
                    t = v.gscs[0](v.downsample_layers[0](patch))
                    assert t.shape==(1,48,64,64,64)
                    full,kept,pooled = g(t),p(t),d(t)
                props = distances(t,full,kept,pooled)
                vals = {k:float(v.item()) for k,v in props.items()}
                assert np.isfinite(list(vals.values())).all()
                rows.append(dict(case=c,parent=parent,window=j,**vals))
        print('Probed',c,flush=True)
    assert len(rows)==288
    with (root/'probe.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for parent in models:
        summary[parent] = {}
        for k in props:
            patients = [float(np.median([r[k] for r in rows if r['case']==c and r['parent']==parent]))
                        for c in m['repeated']]
            summary[parent][k] = dict(median=float(np.median(patients)), min=min(patients),
                                      max=max(patients),patients=patients)
    data.write_json(root/'probe.json',dict(summary=summary,patients=m['repeated'],windows=18,
        finished=datetime.now(timezone.utc).isoformat(),pid=meta['pid'],gpu=meta['uuid'],
        files={str(p):prev.sha256(p) for p in [Path(__file__), HERE/'probe-plan.txt',root/'probe.csv',
                                              root/'protocol.json']}))


if __name__=='__main__':
    with prev.configure_cpu_threads(4):
        probe(Path(sys.argv[1]))
