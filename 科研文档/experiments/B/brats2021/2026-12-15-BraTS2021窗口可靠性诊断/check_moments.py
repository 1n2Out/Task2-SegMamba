from pathlib import Path
import sys
import numpy as np
import torch
import itertools
from scipy.special import softmax
from scipy.stats import entropy
src=next(Path('科研文档/experiments/B/brats2021').glob('*窗口可靠性诊断'))
sys.path.insert(0,str(src.resolve()))
from export import maps
from monai.data.utils import compute_importance_map
torch.manual_seed(42)
rng=np.random.default_rng(42)
grid=list(itertools.product((0,27),(0,64),(0,72)))
shape=(155,192,200)
w=compute_importance_map((128,)*3,mode='gaussian',device='cpu')
probs=[torch.softmax(torch.randn(4,128,128,128),0) for _ in grid]
logits=torch.randn(4,*shape)
a,b,c,d=maps(probs,grid,w,logits)
points=rng.integers(shape,size=(4096,3))
idx=tuple(points.T)
refa=entropy(softmax(logits.numpy()[(slice(None),)+idx].astype('float64'),axis=0),axis=0)
allw=np.zeros(len(points))
first=np.zeros((len(points),4)); second=first.copy()
dist=np.full(len(points),np.inf)
count=np.zeros(len(points),int)
for s,p in zip(grid,probs):
    loc=points-np.array(s)
    ok=np.all((loc>=0)&(loc<128),axis=1)
    count[ok]+=1
    radius2=((loc[ok]-63.5)**2).sum(axis=1)
    dist[ok]=np.minimum(dist[ok],np.sqrt(radius2))
    weight=np.maximum(1e-3,np.exp(-radius2/512))
    values=p.numpy()[(slice(None),)+tuple(loc[ok].T)].T.astype('float64')
    first[ok]+=values*weight[:,None]
    second[ok]+=values**2*weight[:,None]
    allw[ok]+=weight
refb=(second/allw[:,None]-(first/allw[:,None])**2).sum(1)
for t,ref,tol in [(a,refa,1e-6),(b,refb,1e-6),(c,dist,1e-5),(d,count,0)]:
    mx=np.max(np.abs(t.numpy()[idx]-ref))
    print('max abs error',mx)
    assert mx<=tol
print('OK, sample coverage counts',np.unique(count))
