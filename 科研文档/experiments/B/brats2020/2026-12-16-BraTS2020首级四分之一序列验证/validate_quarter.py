"""Frozen, paired BraTS2020 validation only. Launch from the SegMamba root."""
from pathlib import Path
import sys
from datetime import datetime, timezone

import nibabel as nib
import numpy as np
import torch

from quarter import Quarter, pool, restore

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / '2026-12-16-BraTS2020首级序列压缩与残差验证'
sys.path.insert(0, str(PREV))
import validate_residual as prior
from validate_residual import setup, get_image, prev, data, timed, predict, sequence

ARMS = ['G', 'P2', 'D2', 'P4', 'D4']
REPLAY = {'G':'G', 'P2':'P', 'D2':'D'}
OLD = Path('results/brats2020/analysis/2026-12-16-stage0-residual')


def check_mapping():
    prior.check_mapping()
    x = torch.arange(2*3*4*6, dtype=torch.float32).view(1,2,3,4,6)
    expected = torch.nn.functional.avg_pool3d(x,(1,2,2))
    assert pool(x).shape == (1,2,3,2,3)
    assert torch.equal(pool(x), expected)
    assert torch.equal(restore(expected), torch.nn.functional.interpolate(expected, size=(3,4,6)))


@torch.inference_mode()
def main(out):
    check_mapping()
    manifest, meta, model, engines = setup()
    stages = model.vit.stages
    layers = stages[0]
    assert len(layers) == 2 and meta['A']['epoch'] == 100
    for layer in layers:
        assert layer.mamba.nslices == 64 and not layer.direction_gate and not layer.complementary_scan
    variants = dict(G=layers, P2=sequence.Stage(layers,'P').eval(), D2=prior.PooledResidual(layers).eval(),
                    P4=Quarter(layers,True).eval(), D4=Quarter(layers,False).eval())
    meta.update(pilot=meta['cases'], cases=meta['val'], repeated=meta['timed'], timed=meta['val'],
                methods=ARMS, started=datetime.now(timezone.utc).isoformat(),
                registration=prev.sha256(HERE/'registration.txt'))
    for p in [Path(__file__), HERE/'registration.txt', HERE/'quarter.py', Path(prior.__file__),
              Path(sequence.__file__), Path('model_segmamba/projection.py'),
              Path(sys.modules['mamba_ssm.modules.mamba_simple'].__file__),
              OLD/'protocol.json', OLD/'paired.csv']:
        meta['files'][str(p)] = prev.sha256(p)
    out.mkdir(parents=True, exist_ok=False)
    data.write_json(out/'protocol.json', meta)
    print('START',meta['gpu'],meta['uuid'],meta['registration'],flush=True)
    for i,case in enumerate(meta['cases']):
        image,info = get_image(case, manifest)
        def run():
            return predict(model,image,engines,'G',meta['grid'])
        if i==0:
            for k in ARMS:
                stages[0] = variants[k]
                run()
            torch.cuda.synchronize()
            print('Warmup complete',flush=True)
        shift = i % len(ARMS)
        order = ARMS[shift:] + ARMS[:shift]
        orders = [order, order[::-1]] if case in meta['repeated'] else [order]
        rec = dict(case=case,before=prev.snapshot(),orders=orders,runs=[],replay={})
        predictions = {}
        for current in orders:
            trial = {}
            for k in current:
                stages[0] = variants[k]
                pred, trial[k] = timed(run)
                if k in predictions:
                    assert np.array_equal(predictions[k],pred), (case,k)
                predictions[k] = pred
            rec['runs'].append(trial)
        rec['after'] = prev.snapshot()
        for k,pred in predictions.items():
            if k in REPLAY:
                old = np.asarray(nib.load(OLD/REPLAY[k]/(case+'.nii.gz')).dataobj)
                rec['replay'][k] = int(np.count_nonzero(old != pred))
            data.save_prediction(pred, info, out/k/(case+'.nii.gz'))
        data.write_json(out/'runs'/(case+'.json'),rec)
        print(i+1,case,[round(rec['runs'][0][a]['seconds'],3) for a in ARMS],rec['replay'],flush=True)
    print('COMPLETE', datetime.now(timezone.utc).isoformat(), flush=True)


if __name__ == '__main__':
    with prev.configure_cpu_threads(4):
        main(Path(sys.argv[1]))
