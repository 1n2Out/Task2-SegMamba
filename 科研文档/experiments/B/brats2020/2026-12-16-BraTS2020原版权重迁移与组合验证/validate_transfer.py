"""One GPU, one resident parent, validation cases only."""
import json
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys

import nibabel as nib
import numpy as np
import torch

from design import HERE, QUARTER, OLD, ARMS, REPLAY, PARENTS, order
sys.path.insert(0, str(QUARTER))
from validate_quarter import check_mapping, Quarter, setup, get_image, prev, data, timed, predict
from run import load, DEVICE


def now():
    return datetime.now(timezone.utc).isoformat()


@torch.inference_mode()
def main(out):
    check_mapping()
    old = json.loads((QUARTER/'protocol.json').read_text())
    manifest, m, light, engines = setup()
    assert m['val'] == old['cases'] and m['grid'] == old['grid'] and m['A'] == old['A']
    assert m['timed'] == old['repeated'] and m['cases'] == old['pilot']
    models = {'A': light.cpu(), 'O': load(False, m).cpu()}
    for key in ('trigger','control','train'):
        del m[key]
    m.update(pilot=m['cases'], cases=m['val'], repeated=m['timed'], timed=m['val'],
             methods=ARMS, parents=PARENTS, started=now(), registration=prev.sha256(HERE/'registration.txt'),
             driver=subprocess.check_output(['nvidia-smi','-i',m['uuid'],'--query-gpu=driver_version',
                                             '--format=csv,noheader'],text=True).strip())
    assert m['registration']=='c5742af61099145fae5811331c8bb92a2c1422e7e6ca8b964fff9f1d8a554621'
    for p in [Path(__file__), HERE/'design.py', HERE/'registration.txt', QUARTER/'quarter.py',
              QUARTER/'validate_quarter.py', QUARTER/'protocol.json', QUARTER/'paired.csv',
              Path('model_segmamba/projection.py'), Path('evaluate_brats2020.py'),
              Path(sys.modules['mamba_ssm.modules.mamba_simple'].__file__), Path(data.__file__),
              Path(sys.modules['validate_residual'].__file__),Path(sys.modules['sequence'].__file__)]:
        m['files'][str(p)] = prev.sha256(p)
    variants = {}
    for parent, model in models.items():
        rec = m['original' if parent=='O' else 'A']
        assert rec['epoch'] == 100 and rec['config']['patch_size']==[128]*3
        model.requires_grad_(False)
        rec['state_bytes'] = sum(v.numel()*v.element_size() for v in model.state_dict().values())
        layers = model.vit.stages[0]
        assert len(layers)==2 and all(l.mamba.nslices==64 and not l.direction_gate and
                                      not l.complementary_scan for l in layers)
        for k,v in zip(PARENTS[parent], (layers, Quarter(layers,True), Quarter(layers,False))):
            variants[k] = (model,v.eval())
            model.vit.stages[0] = v
            assert sum(p.numel() for p in model.parameters())==rec['parameters']
            assert rec['state_bytes']==sum(v.numel()*v.element_size() for v in model.state_dict().values())
    out.mkdir(parents=True, exist_ok=False)
    data.write_json(out/'protocol.json',m)
    print('START', m['started'], m['gpu'], m['uuid'], flush=True)

    def activate(k):
        model, stage = variants[k]
        other = light if model is models['O'] else models['O']
        other.cpu()
        model.vit.stages[0] = stage
        model.to(DEVICE)
        assert all(not x.is_cuda for x in list(other.parameters())+list(other.buffers()))
        assert not model.training and all(x.is_cuda and not x.requires_grad for x in model.parameters())
        return model

    for i,case in enumerate(m['cases']):
        assert case==manifest['splits']['val'][i]
        image,info = get_image(case,manifest)
        def run():
            return predict(model,image,engines,'G',m['grid'])
        if not i:
            for k in ARMS:
                model = activate(k)
                run()
            torch.cuda.synchronize()
            print('Warmup complete',now(),flush=True)
        orders = [order(i)]
        if case in m['repeated']:
            orders.append(order(i)[::-1])
        rec = dict(case=case, before=prev.snapshot(), orders=orders, runs=[], replay={}, repeat_diff={})
        masks = {}
        for current in orders:
            trial = {}
            for k in current:
                model = activate(k)
                pred,trial[k] = timed(run)
                if k in masks:
                    rec['repeat_diff'][k] = int(np.count_nonzero(masks[k]!=pred))
                else:
                    masks[k] = pred
            rec['runs'].append(trial)
        rec['after'] = prev.snapshot()
        for k,pred in masks.items():
            if k in REPLAY:
                ref = np.asarray(nib.load(OLD/REPLAY[k]/(case+'.nii.gz')).dataobj)
                rec['replay'][k] = int(np.count_nonzero(ref!=pred))
            data.save_prediction(pred,info,out/k/(case+'.nii.gz'))
        data.write_json(out/'runs'/(case+'.json'), rec)
        print(i+1,case,[round(rec['runs'][0][k]['seconds'],3) for k in ARMS],
              rec['replay'],rec['repeat_diff'],flush=True)
    data.write_json(out/'complete.json',dict(finished=now(),cases=len(m['cases'])))
    print('COMPLETE',now(),flush=True)


if __name__=='__main__':
    with prev.configure_cpu_threads(4):
        main(Path(sys.argv[1]))
