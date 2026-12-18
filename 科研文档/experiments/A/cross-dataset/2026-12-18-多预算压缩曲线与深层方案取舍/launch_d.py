"""Single finite validation job. Only controls its own inference and monitor subprocesses."""
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
import time

from spec_d import D,ROOT,JOBS,locked,anchor
from launch import select
from idle import query


def stamp():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def dest(year,budget,quality):
    folder = Path('results')/('brats'+str(year))/'analysis'
    name = datetime.now().strftime('%Y-%m-%d')+f'-p01d-frontier-b{budget}'+('-quality' if quality else '')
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
                               NUMEXPR_NUM_THREADS='1',MPLCONFIGDIR='/tmp/hwh-mpl-p01d')
                    proc = subprocess.Popen([sys.executable,'-B','-u',str(D/'infer_d.py'),str(out)],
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
    assert __debug__ and Path.cwd()==ROOT and args[0] in ('formal','quality')
    quality = args[0]=='quality'
    device = args[1] if quality else None
    jobs = args[2 if quality else 1:]
    selected = [tuple(map(int,key.split('-'))) for key in jobs] if jobs else JOBS
    assert selected==[job for job in JOBS if job in selected] and selected
    for y,budget in selected:
        locked(y,budget)
        anchor(y,not quality)
        for attempt in range(10):
            idx,uuid,ctx = select(y,device)
            path = dest(y,budget,quality)
            if not quality:
                for p in path.parent.glob(f'*-p01d-frontier-b{budget}-quality*'):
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
