"""Frozen validation of the stage-0 residual, run from SegMamba root."""
from pathlib import Path
import sys
from datetime import datetime, timezone

import nibabel as nib
import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
HISTORY = HERE.parent / '2026-12-16-BraTS2020跨窗共享冻结验证'
sys.path.insert(0, str(HISTORY))
from run import setup, get_image, prev, data, timed, predict
import sequence

ARMS = 'GINDP'
OLD = Path('results/brats2020/analysis/2026-12-16-sharing/sequence')


def pool_all(x, layers):
    """D. Same pooled scan as P, but also pool the residual at each layer."""
    for layer in layers:
        small = sequence.compress(x, 'P', None)
        tokens = small.flatten(2).transpose(1, 2)
        update = layer.mamba(layer.norm(tokens)).transpose(1, 2).reshape_as(small)
        x = sequence.expand(small + update, 'P', None)
    return x


class PooledResidual(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.layers = layers

    def forward(self, x):
        assert x.shape == (1, 48, 64, 64, 64)
        return pool_all(x, self.layers)


def check_mapping():
    sequence.test_mapping()
    x = torch.arange(64, dtype=torch.float32).view(1, 2, 2, 2, 8)
    layer = nn.Module()
    layer.norm = nn.Identity()
    layer.mamba = nn.Identity()
    y = pool_all(x, (layer, layer))
    mean = (x[..., ::2] + x[..., 1::2]) / 2
    assert torch.equal(y[..., ::2], 4 * mean) and torch.equal(y[..., ::2], y[..., 1::2])
    z = x
    for _ in range(2):
        z = z + sequence.expand(sequence.compress(z, 'P', None), 'P', None)
    assert torch.equal(z - y, x - mean.repeat_interleave(2, -1))


@torch.inference_mode()
def main(out):
    check_mapping()
    manifest, meta, model, engines = setup()
    stages = model.vit.stages
    layers = stages[0]
    assert len(layers) == 2 and meta['A']['epoch'] == 100
    for layer in layers:
        assert layer.mamba.nslices == 64 and not layer.direction_gate and not layer.complementary_scan
    variants = {k: sequence.Stage(layers, k).eval() for k in 'INP'}
    variants.update(G=layers, D=PooledResidual(layers).eval())
    meta.update(pilot=meta['cases'], cases=meta['val'], repeated=meta['timed'], timed=meta['val'],
                methods=ARMS, started=datetime.now(timezone.utc).isoformat(),
                registration=prev.sha256(HERE/'registration.txt'))
    for p in [Path(__file__), HERE/'registration.txt', Path(sequence.__file__),
              Path('model_segmamba/projection.py'), Path(sys.modules['mamba_ssm.modules.mamba_simple'].__file__),
              OLD/'protocol.json', OLD/'paired.csv']:
        meta['files'][str(p)] = prev.sha256(p)
    out.mkdir(parents=True, exist_ok=False)
    data.write_json(out/'protocol.json', meta)
    print('START', meta['gpu'], meta['uuid'], meta['registration'], flush=True)
    for i, case in enumerate(meta['cases']):
        image, info = get_image(case, manifest)
        def run(k):
            return predict(model, image, engines, 'G', meta['grid'])
        if i == 0:
            for k in ARMS:
                stages[0] = variants[k]
                run(k)
            torch.cuda.synchronize()
            print('Warmup complete', flush=True)
        shift = i % len(ARMS)
        order = ARMS[shift:] + ARMS[:shift]
        orders = [order, order[::-1]] if case in meta['repeated'] else [order]
        rec = dict(case=case, before=prev.snapshot(), orders=orders, runs=[], replay={})
        predictions = {}
        for current in orders:
            trial = {}
            for k in current:
                stages[0] = variants[k]
                pred, trial[k] = timed(lambda: run(k))
                if k in predictions:
                    assert np.array_equal(predictions[k], pred), (case, k)
                predictions[k] = pred
            rec['runs'].append(trial)
        rec['after'] = prev.snapshot()
        for k, pred in predictions.items():
            if case in meta['pilot'] and k != 'D':
                old = np.asarray(nib.load(OLD/k/(case+'.nii.gz')).dataobj)
                rec['replay'][k] = int(np.count_nonzero(old != pred))
            data.save_prediction(pred, info, out/k/(case+'.nii.gz'))
        data.write_json(out/'runs'/(case+'.json'), rec)
        print(i+1, case, [round(rec['runs'][0][a]['seconds'],3) for a in ARMS], rec['replay'], flush=True)
    print('COMPLETE', datetime.now(timezone.utc).isoformat(), flush=True)


if __name__ == '__main__':
    with prev.configure_cpu_threads(4):
        main(Path(sys.argv[1]))
