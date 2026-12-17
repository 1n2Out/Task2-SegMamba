"""Post-hoc same-grid replication on A using the same previously fixed cases."""
import sys
from pathlib import Path

import numpy as np
import nibabel as nib
import torch
from pilot import init, load, data, prev, get_image, b, DEVICE, HERE
from nested import predict


@torch.inference_mode()
def main(out):
    manifest,meta = init()
    model = load(True,meta)
    engine = prev.SlidingWindowInferer(roi_size=[128]*3,sw_batch_size=1,overlap=.125,
        mode='gaussian',sw_device=DEVICE,device='cpu',cache_roi_weight_map=True)
    original = prev.make_inferer(meta['A']['config'],DEVICE)
    meta['files'].update({s:prev.sha256(HERE/s) for s in ['followup.py','followup.txt','nested.py']})
    out.mkdir(parents=True,exist_ok=False)
    data.write_json(out/'protocol.json',meta)
    for key in ['trigger','control']:
        for c in meta[key]:
            image,info = get_image(c,manifest)
            box,grid,splits,logits,_ = predict(model,image,engine,False)
            x,u,y,v = box
            for name,z in zip(('first','full'),logits):
                pred = np.zeros((240,240,155),np.uint8)
                pred[x:u,y:v] = b.logits_to_prediction(z[None].cpu())
                if name=='first':
                    old = np.asarray(nib.load(out.parent/'G3'/f'{c}.nii.gz').dataobj)
                    diff = int(np.count_nonzero(old!=pred))
                data.save_prediction(pred,info,out/name/f'{c}.nii.gz')
            if key=='trigger':
                old = prev.predict_volume(model,image,original)
                data.save_prediction(old,info,out/'matched'/f'{c}.nii.gz')
            data.write_json(out/'runs'/f'{c}.json',dict(case=c,group=key,box=box,grid=grid,
                            split_indices=splits,diff_archive=diff))
            print(c,diff,flush=True)
    print('Complete',flush=True)


if __name__=='__main__':
    with prev.configure_cpu_threads(4):
        main(Path(sys.argv[1]))
