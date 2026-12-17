"""Use a compute-idle GPU. Permit only a small, unchanged idle context.
Check utilization at admission and sample GPU process activity every second.
"""
from pathlib import Path
import os, subprocess, sys, time
from idle import query

def preflight(idx):
    gpu = next(row for row in query('gpu','index,uuid,utilization.gpu,memory.used') if row[0]==idx)
    _,uuid,util,mb = gpu
    assert int(util)==0 and int(mb)<1024,gpu
    ctx = {p:m for u,p,m in query('compute-apps','gpu_uuid,pid,used_memory') if u==uuid}
    assert all(int(v)<=512 for v in ctx.values()),ctx
    return uuid,ctx

def run(out,idx,script):
    assert not out.exists()
    uuid,ctx = preflight(idx)
    print('Preflight',uuid,ctx,flush=True)
    with open(str(out)+'.pmon.log','x') as trace:
        watcher = subprocess.Popen(['nvidia-smi','pmon','-i',idx,'-s','um','-d','1'],
                                   stdout=subprocess.PIPE,text=True,bufsize=1)
        process = None
        start = time.monotonic()
        try:
            for line in watcher.stdout:
                print(round(time.monotonic()-start,2),line.strip(),file=trace,flush=True)
                if process is not None and process.poll() is not None:
                    assert process.returncode==0,process.returncode
                    print('Finished',out,flush=True)
                    return
                if not line.strip() or line.startswith('#'):
                    continue
                fields = line.split()
                pid = fields[1]
                if pid not in ('-',str(getattr(process,'pid',None))) and fields[2]!='G':
                    if pid not in ctx or fields[9]!=ctx[pid] or any(v not in ('-','0') for v in fields[3:5]):
                        raise RuntimeError('Other compute activity detected: '+line)
                if process is None and time.monotonic()-start>=15:
                    assert preflight(idx)==(uuid,ctx)
                    log = open(str(out)+'.infer.log','a')
                    assert log.tell()==0
                    process = subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).with_name(script)),
                                     str(out)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,
                                     IDLE_CONTEXTS=','.join(ctx),OMP_NUM_THREADS='4',MKL_NUM_THREADS='1',
                                     OPENBLAS_NUM_THREADS='1'),stdout=log,stderr=subprocess.STDOUT)
                    print('Running',process.pid,flush=True)
            raise RuntimeError('Monitor ended')
        finally:
            watcher.terminate()
            watcher.wait()
            if process is not None and process.poll() is None:
                process.terminate()
                process.wait()

if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
