"""Frozen BraTS2020 inference only. Run from the SegMamba repository root."""
from pathlib import Path
from time import perf_counter
import sys
import subprocess
import numpy as np
import torch
import nibabel as nib

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent/'2026-12-16-BraTS2020固定八窗与补窗诊断'
sys.path.insert(0, str(PILOT))
from pilot import init, load, get_image, prev, DEVICE, data, b

ARCHIVE = Path('results/brats2020/analysis/2026-12-16-window-pilot')
EXTRA = '086 250 272 281 298 321 330 361'.split()


def setup(light=True):
    manifest, meta = init()
    props = torch.cuda.get_device_properties(DEVICE)
    torch.cuda.set_per_process_memory_fraction(14*2**30/props.total_memory, DEVICE)
    model = load(light, meta)
    cfg = meta['A' if light else 'original']['config']
    cpu, gpu = [prev.make_inferer(cfg, DEVICE) for _ in range(2)]
    gpu.device = DEVICE
    gpu.with_coord = True
    grid = prev.starts([0,240,0,240],cpu)
    assert grid == [[z,x,y] for z in (0,27) for x in (0,64,112) for y in (0,64,112)]
    extra = [c for c in meta['val'] if c[-3:] in EXTRA]
    cases = meta['timed'] + extra
    assert len(set(cases)) == len(cases) == 16
    meta.update(grid=grid, cases=cases, python=sys.version, monai=prev.monai.__version__,
                head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    for p in [HERE/'registration.txt', Path(__file__), PILOT/'pilot.py',
              ARCHIVE/'paired.csv', Path('monai/networks/blocks/dynunet_block.py'),
              Path('monai/inferers/inferer.py')]:
        meta['files'][str(p)] = prev.sha256(p)
    return manifest, meta, model, (cpu,gpu)


def decode(m, x, skip, early):
    # Same graph as SegMamba.forward through decoder2, with explicit skip and exit.
    assert m.shallow_modality_fusion is None and m.et_refinement is None
    stages = m.vit(x)
    skip = m.encoder1(x) if skip is None else skip
    a, b2, c, h = [op(v) for op,v in zip((m.encoder2,m.encoder3,m.encoder4,m.encoder5), stages)]
    y = m.decoder2(m.decoder3(m.decoder4(m.decoder5(h,c),b2),a),skip)
    return y if early else m.out(m.decoder1(y))


def predict(m, image, engines, arm, grid):
    cpu, gpu = engines
    seen = []
    def net(window, loc):
        idx = tuple(loc[0])
        seen.append([int(s.start) for s in idx[2:]])
        if arm == 'F':
            return m(window)
        return decode(m, window.contiguous(), None if shared is None else shared[idx].contiguous(),
                      arm == 'D')
    if arm == 'C':
        pred, rec = b.run('orig',image,m,{'orig':cpu})
        assert rec['windows'] == 18
        return pred
    with torch.autocast('cuda',dtype=torch.float16):
        x = image if arm == 'F' else image.to(DEVICE)
        shared = m.encoder1(x) if arm == 'E' else None
        z = gpu(x,net)
        if arm == 'D':
            assert z.shape[1] == 48
            z = m.out(m.decoder1(z.half())).float()
    assert seen == grid and z.shape == image.shape
    if arm == 'F':
        z = z.cpu()
    assert torch.isfinite(z).all().item()
    if arm == 'F':
        return b.logits_to_prediction(z)
    pred = z.argmax(1)[0].byte().cpu().numpy()
    pred[pred == 3] = 4
    return np.moveaxis(pred,0,-1)


def timed(run):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    pred = run()
    torch.cuda.synchronize()
    return pred, dict(seconds=perf_counter()-start,peak=torch.cuda.max_memory_allocated(),
                      reserved=torch.cuda.max_memory_reserved())


@torch.inference_mode()
def main(out):
    manifest, meta, model, engines = setup()
    out.mkdir(parents=True,exist_ok=False)
    data.write_json(out/'protocol.json',meta)
    for i,c in enumerate(meta['cases']):
        image,info = get_image(c,manifest)
        run = lambda k: predict(model,image,engines,k,meta['grid'])
        if not i:
            for k in 'CFGED':
                pred,r = timed(lambda:run(k))
                print('warmup',k,r,flush=True)
        arms = 'CFGED' if c in meta['timed'] else 'GED'
        shift = i%len(arms)
        order = arms[shift:]+arms[:shift]
        orders = [order]
        if c in meta['timed']:
            orders.append(''.join(k for k in order[::-1] if k in 'GED'))
        rec = dict(case=c,before=prev.snapshot(),orders=orders,runs=[])
        preds = {}
        for order in orders:
            trial = {}
            for k in order:
                pred,trial[k] = timed(lambda:run(k))
                if k in preds:
                    assert np.array_equal(preds[k],pred), (c,k)
                preds[k] = pred
            rec['runs'].append(trial)
        rec['after'] = prev.snapshot()
        if 'C' in preds:
            old = np.asarray(nib.load(ARCHIVE/'G1'/f'{c}.nii.gz').dataobj)
            rec['diff_C'] = {k:int(np.count_nonzero(preds['C']!=p))
                             for k,p in [('archive',old),('F',preds['F']),('G',preds['G'])]}
        for k,p in preds.items():
            data.save_prediction(p,info,out/k/f'{c}.nii.gz')
        data.write_json(out/'runs'/f'{c}.json',rec)
        print(i+1,c,rec.get('diff_C'),[{k:round(v['seconds'],3) for k,v in t.items()}
                                      for t in rec['runs']],flush=True)
    print('Complete',flush=True)


if __name__ == '__main__':
    with prev.configure_cpu_threads(4):
        main(Path(sys.argv[1]))
