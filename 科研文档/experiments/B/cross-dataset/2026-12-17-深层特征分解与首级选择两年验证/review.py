"""Bind factors to checkpoint and pilot, recompute scan choice conclusion and monitor traces."""
from pathlib import Path
import sys,hashlib,json
import numpy as np
from design import PILOT,HERE,ARMS
from score_projection import read,digest
sys.path.insert(0,str(PILOT))
from subspace import split
import torch

def main(root):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    p=read(root/'protocol.json')
    check=read(root/'checks.json')
    audit=read(root/'audit.json')
    for info in (check['inputs'],audit['artifacts']):
        for f,h in info.items():assert digest(root/f)==h
    assert audit['script']==digest(HERE/'audit.py')
    sel=read(root/'selection.json')
    summary=read(root/'summary.json')
    assert audit['criteria']==summary['criteria']
    assert check['choice']==summary['selected']==sel['U']['pick']
    a=check['choice']
    gates=a in ('I','P4') and all(audit['criteria'][k]['passed'] for k in ('V-O','V'+a+'-V','V'+a+'-O'))
    assert gates==summary['joint']
    assert digest(root/'moments.npz')==p['moments_sha']
    grams=np.load(root/'moments.npz')
    ck=torch.load(p['original']['path'],map_location='cpu',weights_only=True)['model']
    errs=[]
    for i,(rank,inch) in enumerate([(96,384),(112,768)],1):
        name='conv'+str(i)
        gram=torch.from_numpy(grams[name])
        assert torch.allclose(gram,gram.T)
        conv=torch.nn.Conv3d(inch,768,3,padding=1,bias=False)
        conv.weight.data.copy_(ck['encoder5.layer.'+name+'.conv.weight'])
        net,stats=split(conv,gram,rank,1e-5,'V')
        for f,w in net.state_dict().items():
            assert hashlib.sha256(w.numpy().tobytes()).hexdigest()==p['factor_sha'][name+'.'+f]
        u=net[1].weight.detach().double().flatten(1)
        eig=np.linalg.eigvalsh(gram.numpy())
        assert np.allclose(u.T@u,np.eye(rank),atol=1e-6)
        err=abs(float(torch.trace(u.T@gram@u)/torch.trace(gram))-eig[-rank:].sum()/eig.sum())
        assert err<1e-6
        errs.append(float(err))
    fingerprint=lambda x:hashlib.sha256(x.numpy().tobytes()).hexdigest()
    assert fingerprint(ck['encoder5.layer.conv3.conv.weight'])==p['factor_sha']['conv3.conv.weight']
    mon=Path(str(root)+'.pmon.log')
    samples=set()
    permitted={int(z.split(',')[0]) for z in p['initial'].splitlines()}
    for line in mon.read_text().splitlines():
        z=line.split()
        if z[1]=='#':continue
        samples.add(float(z[0]))
        if z[3]=='G' or z[2]=='-' or int(z[2])==p['pid']:continue
        assert int(z[2]) in permitted and all(t in ('-','0') for t in z[4:6])
    assert len(samples)>len(p['cases'])
    with (root/'review.json').open('x') as f:
        json.dump(dict(n_monitor=len(samples),pmon=digest(mon),joint=gates,choice=a,
            projection_error=errs,hashes={k:digest(root/k) for k in ['audit.json','checks.json','summary.json']},
            script=digest(Path(__file__))),f,indent=2)
    print('OK',gates,a,errs,len(samples))

if __name__=='__main__':main(Path(sys.argv[1]))
