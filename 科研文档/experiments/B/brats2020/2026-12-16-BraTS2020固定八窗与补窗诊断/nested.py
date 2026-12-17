"""Separate matched-grid diagnostic. No benchmark claims, no student updates."""
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

from pilot import init, get_image, load, engines, prev, DEVICE, data, b


def grid(shape):
    z,x,y = (s-128 for s in shape)
    assert z==27 and 0<x<=112 and 0<y<=112
    corners = [(a,i,j) for a in (0,z) for i in (0,x) for j in (0,y)]
    extra = [(a,i,j) for a in (0,z) for i in (0,x//2,x) for j in (0,y//2,y)
             if i==x//2 or j==y//2]
    mid = [i for i,(a,u,v) in enumerate(extra) if u==x//2 and (v!=y//2 or a==0)]
    assert len(set(corners+extra))==18 and len(mid)==5
    return corners+extra, [mid,list(range(5))]


def measure(logits, truth, weights):
    # XYZ labels are moved to ZXY. Network index 3 corresponds to raw label 4.
    masks = [x.argmax(0) for x in logits]
    old, full = masks[:2]
    groups = {'WT':([1,2,3],[0]), 'TC':([1,3],[0,2]), 'ET':([3],[0,1,2])}
    summary = {}
    for name,(pos,neg) in groups.items():
        def region(x):
            return (x!=0) if name=='WT' else ((x==1)|(x==3)) if name=='TC' else (x==3)
        g = region(truth)
        init, final = region(old),region(full)
        right, better = init==g, final==g
        gain, harm = ~right & better, right & ~better
        # Include any voxel positive in truth, first round or full prediction.
        roi = g | init | final
        idx = torch.where(roi.flatten())[0]
        at = lambda t:t.flatten()[idx]
        def loss(v):
            a = v.reshape(4,-1)[:,idx].double()
            margin = torch.logsumexp(a[pos],0)-torch.logsumexp(a[neg],0)
            return F.softplus(torch.where(at(g),-margin,margin))
        num = lambda t:int(t.sum().item())
        rec = dict(roi=num(roi),target=num(g),gain=num(gain),harm=num(harm),
                   base_errors=num(~right),full_errors=num(~better))
        l0 = loss(logits[0])
        for j,tag in enumerate(('cross','depth')):
            wa,wb = weights[2*j:2*j+2]
            common = (wa>=.10)&(wb>=.10)
            i = 2+2*j
            both_up = (region(masks[i])==g)&(region(masks[i+1])==g)
            both_down = (region(masks[i])!=g)&(region(masks[i+1])!=g)
            score = torch.minimum(l0-loss(logits[i]),l0-loss(logits[i+1]))
            active = at(common)&(score>0)
            rec[tag] = dict(covered=num(common&roi),gain_covered=num(common&gain),
                stable_fix=num(common&~right&both_up),stable_break=num(common&right&both_down),
                stable_fix_full=num(common&gain&both_up),stable_break_full=num(common&harm&both_down),
                improved=num(active),gain_improved=num(at(gain)&active),
                harm_improved=num(at(harm)&active),positive_mass=float(score[active].sum()))
        summary[name] = rec
    return summary


def predict(model,image,engine,training):
    box = prev.crop_box(image)
    x,u,y,v = box
    crop = image[:,:,:,x:u,y:v]
    shape = tuple(crop.shape[2:])
    windows, splits = grid(shape)
    coords = [[a,i+x,j+y] for a,i,j in windows]
    assert coords[:8] == prev.starts(box,engine)
    kernel = engine.roi_weight_map.to(DEVICE).float().reshape(128,128,128)
    total = torch.zeros((4,*shape),device=DEVICE)
    mass = torch.zeros(shape,device=DEVICE)
    extra = []
    with torch.autocast('cuda',dtype=torch.float16):
        for k,pt in enumerate(windows):
            s = tuple(slice(p,p+128) for p in pt)
            raw = model(crop[(slice(None),slice(None))+s].to(DEVICE))
            # Mirror MONAI in-place multiplication before FP32 accumulation.
            raw.mul_(kernel)
            total[(slice(None),)+s] += raw[0]
            mass[s] += kernel
            if k==7:
                assert torch.all(mass>0)
                first, base = total.clone(), mass.clone()
            elif k>=8 and training:
                extra.append((s,raw[0]))
    logits = [first/base,total/mass]
    weights = []
    if training:
        for chosen in splits:
            recombined = base.clone()
            for use in (True,False):
                plus, w = torch.zeros_like(first),torch.zeros_like(base)
                for k,(s,val) in enumerate(extra):
                    if (k in chosen)==use:
                        plus[(slice(None),)+s] += val
                        w[s] += kernel
                weights.append(w/(base+w))
                logits.append((first+plus)/(base+w))
                recombined += w
            assert torch.allclose(recombined, mass, rtol=1e-5,atol=1e-7)
    assert all(torch.isfinite(t).all() for t in logits)
    return box, coords, splits, logits, weights


@torch.inference_mode()
def main(out):
    manifest,meta = init()
    model = load(False,meta)
    engine = engines(meta)['E2']
    meta['script'] = prev.sha256(Path(__file__))
    out.mkdir(parents=True,exist_ok=False)
    data.write_json(out/'protocol.json',meta)
    for group in ('trigger','control','train'):
        for case in meta[group]:
            img,info = get_image(case,manifest)
            training = group=='train'
            box,coords,splits,logits,w = predict(model,img,engine,training)
            x,u,y,v = box
            rec = dict(case=case,group=group,box=box,grid=coords,split_indices=splits)
            if training:
                target = np.load(data.DEFAULT_CACHE_DIR/case/'label.npy',mmap_mode='r')
                crop = target[:,x:u,y:v]
                assert np.count_nonzero(crop)==np.count_nonzero(target)
                t = torch.tensor(crop,device=DEVICE)
                t[t==4]=3
                rec['regions'] = measure(logits,t,w)
            else:
                for tag,z in zip(('first','full'),logits):
                    pred = np.zeros((240,240,155),np.uint8)
                    pred[x:u,y:v] = b.logits_to_prediction(z[None].cpu())
                    if tag=='first':
                        old = np.asarray(nib.load(b.OLD/'E2'/f'{case}.nii.gz').dataobj)
                        rec['diff_archive'] = int(np.count_nonzero(pred!=old))
                        if case==meta['trigger'][0]:
                            check,_ = b.run('E2',img,model,{'E2':engine})
                            assert np.array_equal(check,pred)
                            rec['monai_check'] = True
                    data.save_prediction(pred,info,out/tag/f'{case}.nii.gz')
            data.write_json(out/'runs'/f'{case}.json',rec)
            print(group,case,rec.get('diff_archive','ok'),flush=True)
            del logits,w,img
    print('Complete',flush=True)


if __name__=='__main__':
    with prev.configure_cpu_threads(4):
        main(Path(sys.argv[1]))
