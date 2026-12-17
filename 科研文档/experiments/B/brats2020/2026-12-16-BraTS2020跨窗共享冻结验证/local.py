"""Frozen follow-up: reuse high-resolution convolutions, retain window statistics."""
from pathlib import Path
import sys
import torch
import numpy as np
import nibabel as nib
from run import setup, get_image, prev, data, DEVICE, HERE, timed, decode, predict


def local_predict(model,image,engines,grid):
    layer = model.encoder1.layer
    seen = []
    def net(window,coords):
        idx = tuple(coords[0])
        seen.append([int(v.start) for v in idx[2:]])
        # Center each branch independently in its own window before nonlinear addition.
        u = layer.norm2(main[idx].contiguous())
        v = layer.norm3(residual[idx].contiguous())
        return decode(model,window.contiguous(),layer.lrelu(u+v),False)
    with torch.autocast('cuda',dtype=torch.float16):
        x = image.to(DEVICE)
        main = layer.conv2(layer.lrelu(layer.norm1(layer.conv1(x))))
        residual = layer.conv3(x)
        z = engines[1](x,net)
    assert seen==grid and z.shape==image.shape and torch.isfinite(z).all().item()
    pred = z.argmax(1)[0].byte().cpu().numpy()
    pred[pred==3] = 4
    return np.moveaxis(pred,0,-1)


@torch.inference_mode()
def paired_run(parent,folder,arms,method,registration,script,light=True,full=False):
    manifest,meta,model,engines = setup(light)
    out = parent/folder
    out.mkdir(exist_ok=False)
    meta.update(methods=arms,registration=prev.sha256(HERE/registration),
                source=prev.sha256(Path(script)),runner=prev.sha256(Path(__file__)))
    if full:
        meta['cases'] = meta['val']
    data.write_json(out/'protocol.json',meta)
    for i,c in enumerate(meta['cases']):
        image,info = get_image(c,manifest)
        def run(k):
            if k=='G':
                return predict(model,image,engines,k,meta['grid'])
            return method(k,model,image,engines,meta['grid'])
        if not i:
            for k in arms:
                run(k)
        shift = i%len(arms)
        order = arms[shift:]+arms[:shift]
        orders = [order,order[::-1]] if c in meta['timed'] else [order]
        rec = dict(case=c,before=prev.snapshot(),orders=orders,runs=[])
        preds = {}
        for order in orders:
            trial = {}
            for k in order:
                pred,trial[k] = timed(lambda:run(k))
                if k in preds:
                    assert np.array_equal(pred,preds[k])
                preds[k] = pred
            rec['runs'].append(trial)
        rec['after'] = prev.snapshot()
        if light and (parent/'G'/f'{c}.nii.gz').exists():
            assert np.array_equal(preds['G'],np.asarray(nib.load(parent/'G'/f'{c}.nii.gz').dataobj))
        for k,p in preds.items():
            data.save_prediction(p,info,out/k/f'{c}.nii.gz')
        data.write_json(out/'runs'/f'{c}.json',rec)
        print(c,[[round(t[k]['seconds'],3) for k in arms] for t in rec['runs']],flush=True)


if __name__=='__main__':
    with prev.configure_cpu_threads(4):
        paired_run(Path(sys.argv[1]),'local','GL',lambda k,*args:local_predict(*args),
                   'local.txt',__file__)
