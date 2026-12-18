"""Single finite validation job. Only controls its own inference and monitor subprocesses."""
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
import time

from study import HERE, ROOT
from idle import query


def stamp():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def select(year,device=None):
    deadline = time.monotonic()+3600*18
    last, last_print = set(),0.
    while time.monotonic()<deadline:
        gpus = query('gpu','index,uuid,utilization.gpu,memory.used,memory.free')
        ctxs = query('compute-apps','gpu_uuid,pid,used_memory')
        free = {}
        for idx,u,util,mem,left in gpus:
            ctx = {p:s for g,p,s in ctxs if g==u}
            if device is not None and device==idx:
                assert int(left)>20*1024 and int(util)>0, (idx,left,util)
                return idx,u,ctx
            if int(util)==0 and int(mem)<1024 and all(int(s)<=512 for s in ctx.values()):
                free[idx]=(u,ctx)
        if time.monotonic()-last_print>=240 or free:
            print(stamp(),year,'util/used',*[idx+':'+v+'/'+m for idx,_,v,m,_ in gpus],flush=True)
            last_print = time.monotonic()
        for idx in ['3','2','4','5','1','0']:
            if idx in last and idx in free:
                return idx,*free[idx]
        last = set(free)
        time.sleep(15 if free else 30)
    raise TimeoutError(year)


def dest(year,quality):
    folder = Path('results')/('brats'+str(year))/'analysis'
    name = datetime.now().strftime('%Y-%m-%d')+'-p01c-budget30'+('-quality' if quality else '')
    assert folder.is_dir() and ROOT in folder.resolve().parents
    for i in range(1,100):
        path = folder/(name if i==1 else name+'-r'+str(i))
        if not path.exists() and not any(folder.glob(path.name+'.*')):
            return path
    raise RuntimeError(name)


def guard(out,idx,uuid,ctx,quality):
    print(stamp(),'preflight',out,idx,uuid,ctx,flush=True)
    with open(str(out)+'.pmon.log','x') as trace,open(str(out)+'.infer.log','x') as log:
        watcher = subprocess.Popen(['nvidia-smi','pmon','-i',idx,'-s','um','-d','1'],
                                    stdout=subprocess.PIPE,text=True,bufsize=1)
        proc = None
        start = time.monotonic()
        try:
            for line in watcher.stdout:
                dt = time.monotonic()-start
                print(round(dt,2),line.strip(),file=trace,flush=True)
                if proc is not None and proc.poll() is not None:
                    if proc.returncode!=0:
                        raise RuntimeError('Check '+str(out)+'.infer.log')
                    print(stamp(),'finished',out,round(dt,2),flush=True)
                    return
                if not line.strip() or line.lstrip().startswith('#'):
                    continue
                fields = line.split()
                pid = fields[1]
                if not quality and pid not in ('-',str(getattr(proc,'pid',None))) and fields[2]!='G':
                    if pid not in ctx or fields[9]!=ctx[pid] or any(v not in ('-','0') for v in fields[3:5]):
                        raise InterruptedError('other process '+line.strip())
                if proc is None and dt>=(1 if quality else 15):
                    _,u,util,mem,left = next(x for x in query('gpu','index,uuid,utilization.gpu,memory.used,memory.free') if x[0]==idx)
                    assert u==uuid
                    if not quality:
                        curr = {p:s for g,p,s in query('compute-apps','gpu_uuid,pid,used_memory') if g==u}
                        if curr!=ctx or int(util)>0 or int(mem)>=1024:
                            raise InterruptedError('device status changed')
                    else:
                        assert int(left)>20*1024
                    env = dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,IDLE_CONTEXTS=','.join(ctx),
                               OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',
                               NUMEXPR_NUM_THREADS='1',MPLCONFIGDIR='/tmp/hwh-mpl-p01c')
                    proc = subprocess.Popen([sys.executable,'-B','-u',str(HERE/'infer30.py'),str(out)],
                                            env=env,stdout=log,stderr=subprocess.STDOUT)
                    print(stamp(),'running',out,proc.pid,flush=True)
            raise RuntimeError('GPU monitor ended')
        finally:
            watcher.terminate()
            watcher.wait()
            if proc is not None and proc.poll() is None:
                proc.terminate()
                proc.wait()
            print('duration_seconds',round(time.monotonic()-start,3),file=trace)


def main(args):
    assert __debug__ and Path.cwd()==ROOT
    quality = args[0]=='quality'
    assert args[0] in ('quality','formal')
    device = args[1] if quality else None
    years = [int(s) for s in args[2 if quality else 1:]]
    assert years in [[2020],[2021],[2020,2021]]
    for y in years:
        for attempt in range(10):
            idx,uuid,ctx = select(y,device)
            path = dest(y,quality)
            if not quality:
                for p in path.parent.glob('*-p01c-budget30-quality*'):
                    if p.is_dir() and not any((p/f).exists() for f in ['complete.json','interrupted.json']):
                        Path(str(p)+'.stop').touch(exist_ok=True)
            try:
                guard(path,idx,uuid,ctx,quality)
                break
            except InterruptedError as exc:
                print(stamp(),str(exc),'discarded',path,flush=True)
        else:
            raise RuntimeError('Too many interrupted runs')


if __name__=='__main__':
    main(sys.argv[1:])
