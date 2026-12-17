"""Separate CUDA-event and skip-statistics pass, outside the wall clock benchmark."""
from run import setup, predict, prev, data, get_image, DEVICE, HERE
from pathlib import Path
import json
import sys
import nibabel as nib
import numpy as np
import torch


def events(m, run, ref, arm):
    blocks = {k:v for k,v in m.named_children() if k != 'vit'}
    for name in ('downsample_layers','gscs','stages','mlps'):
        blocks.update({f'{name}.{i}':v for i,v in enumerate(getattr(m.vit,name))})
    blocks.update({f'norm{i}':getattr(m.vit,f'norm{i}') for i in range(4)})
    times = {k:[] for k in blocks}
    def mark(k):
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        times[k].append(e)
    hooks = []
    for k,v in blocks.items():
        hooks.append(v.register_forward_pre_hook(lambda m,x,key=k:mark(key)))
        hooks.append(v.register_forward_hook(lambda m,x,y,key=k:mark(key)))
    try:
        pred = run()
        torch.cuda.synchronize()
        assert np.array_equal(pred,ref)
    finally:
        for h in hooks:
            h.remove()
    out = {}
    for k,v in times.items():
        once = (arm=='E' and k=='encoder1') or (arm=='D' and k in ('decoder1','out'))
        assert len(v)==(2 if once else 36)
        out[k] = [a.elapsed_time(b) for a,b in zip(v[::2],v[1::2])]
    return out


def skip_probe(model,image,grid):
    # Test local centering/scaling on the two branches before residual addition.
    layer = model.encoder1.layer
    assert all(not norm.track_running_stats for norm in (layer.norm1,layer.norm2,layer.norm3))
    x = image.to(DEVICE)
    global_skip = model.encoder1(x)
    a = layer.conv1(x)
    main = layer.conv2(layer.lrelu(layer.norm1(a)))
    residual = layer.conv3(x)
    reconstructed = layer.lrelu(layer.norm2(main)+layer.norm3(residual))
    assert torch.equal(global_skip,reconstructed)
    del reconstructed
    def moments(t):
        return torch.std_mean(t.float(),dim=(2,3,4),unbiased=False)
    gs,gm = moments(a)
    records = []
    for loc in grid:
        idx = (...,)+tuple(slice(i,i+128) for i in loc)
        patch = x[idx].contiguous()
        target = model.encoder1(patch)
        ls,lm = moments(layer.conv1(patch))
        local = layer.lrelu(layer.norm2(main[idx].contiguous())+layer.norm3(residual[idx].contiguous()))
        row = dict(start=loc,norm1_mean_shift_sd=float(((lm-gm)/gs.clamp_min(1e-5)).abs().mean()),
                   norm1_sd_ratio=float((ls/gs.clamp_min(1e-5)).mean()))
        for key,feat in [('ref',torch.zeros_like(target)),('E',global_skip[idx]),('local',local)]:
            err = (target.float()-feat.float()).abs().mean((0,1))
            interior = err[2:-2,2:-2,2:-2]
            row[key+'_inner'] = float(interior.mean())
            row[key+'_edge'] = float((err.sum()-interior.sum())/(err.numel()-interior.numel()))
        records.append(row)
    return records


@torch.inference_mode()
def main(out):
    manifest,meta,m,eng = setup()
    old = json.loads((out/'protocol.json').read_text())
    for k in ('cases','uuid','A','grid'):
        assert old[k] == meta[k]
    assert {Path(k).resolve():v for k,v in old['files'].items()} == {Path(k).resolve():v for k,v in meta['files'].items()}
    dest = out/'diagnosis'
    dest.mkdir(exist_ok=False)
    meta['script'] = prev.sha256(Path(__file__))
    data.write_json(dest/'protocol.json',meta)
    np.save(dest/'kernel.npy',eng[0].roi_weight_map.cpu().numpy().reshape(128,128,128))
    for i,c in enumerate(meta['timed'][:3]):
        x,_ = get_image(c,manifest)
        run = lambda:predict(m,x,eng,k,meta['grid'])
        record = {}
        for k in 'GED':
            if not i:
                run()
            ref = np.asarray(nib.load(out/k/f'{c}.nii.gz').dataobj)
            record[k] = events(m,run,ref,k)
        with torch.autocast('cuda',dtype=torch.float16):
            record['skip'] = skip_probe(m,x,meta['grid'])
        data.write_json(dest/f'{c}.json',record)
        print(c,'matched',flush=True)


if __name__ == '__main__':
    with prev.configure_cpu_threads(4):
        main(Path(sys.argv[1]))
