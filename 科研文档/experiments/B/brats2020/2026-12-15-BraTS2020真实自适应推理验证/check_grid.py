"""CPU-only check of F10 layout and Gaussian fusion on synthetic position-dependent logits."""
import itertools
import numpy as np
import torch

from benchmark import ten_slices, make_ten, prev


def check_shapes():
    for x,y in itertools.product(range(192,241), repeat=2):
        dims = (155,x,y)
        sl = ten_slices(dims,(128,)*3,(112,)*3)
        starts = [tuple(k.start for k in s) for s in sl]
        expected = list(itertools.product((0,27),(0,x-128),(0,y-128)))
        expected += [(z,(x-128)//2,(y-128)//2) for z in (0,27)]
        assert starts == expected
        assert all(0<=k.start and k.stop<=sz and k.stop-k.start==128
                   for s in sl for k,sz in zip(s,dims))
    print('All 2401 cropped sizes passed.')


@torch.inference_mode()
def check_fusion():
    dims = (155,201,193)
    base = prev.SlidingWindowInferer(roi_size=[128]*3,sw_batch_size=1,overlap=.125,
        mode='gaussian',sw_device='cpu',device='cpu',cache_roi_weight_map=True)
    volume = torch.arange(np.prod(dims),dtype=torch.float32).reshape(1,1,*dims)
    seen = []
    def predict(x):
        origin = np.unravel_index(int(x[0,0,0,0,0]),dims)
        seen.append(origin)
        return torch.tensor([sum(origin),len(seen)],dtype=torch.float32).reshape(1,2,1,1,1).expand(1,2,128,128,128).clone()
    actual = make_ten(base)(volume,predict)[0].numpy()
    expected = list(itertools.product((0,27),(0,73),(0,65)))+[(0,36,32),(27,36,32)]
    assert seen == expected
    rng = np.random.default_rng(42)
    pts = np.concatenate([rng.integers(dims,size=(10000,3)), np.array([[0,0,0],[154,200,192],[77,100,96]])])
    accum = np.zeros((len(pts),2))
    weights = np.zeros(len(pts))
    for i,origin in enumerate(expected,1):
        rel = pts-np.array(origin)
        mask = ((rel>=0)&(rel<128)).all(axis=1)
        w = np.maximum(1e-3,np.exp(-np.square(rel[mask]-63.5).sum(axis=1)/512))
        accum[mask] += w[:,None]*np.array([sum(origin),i])
        weights[mask] += w
    assert (weights>0).all()
    target = accum/weights[:,None]
    measured = actual[(slice(None),)+tuple(pts.T)].T
    np.testing.assert_allclose(measured,target,rtol=2e-6,atol=1e-5)
    print('Gaussian fusion OK. Points:',len(pts),'max abs error:',np.abs(measured-target).max())


if __name__=='__main__':
    with prev.configure_cpu_threads(2):
        check_shapes()
        check_fusion()
