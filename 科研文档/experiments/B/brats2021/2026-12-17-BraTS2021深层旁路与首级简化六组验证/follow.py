"""CPU only. Recompute results with independent scoring and review before archiving."""
import os,subprocess,sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
here=Path(__file__).resolve().parent
out=Path(sys.argv[1])
def wait(file,seconds):
    end=time.monotonic()+seconds
    while not (out/file).is_file():
        assert time.monotonic()<end,file
        time.sleep(2)
def run(k,*args,logname=None):
    with open(str(out)+'.'+(logname or k)+'.log','x') as log:
        subprocess.run([sys.executable,'-B','-u',str(here/(k+'.py')),str(out),*args],
            check=True,stdout=log,stderr=subprocess.STDOUT,
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
    print('done',k,flush=True)

if __name__=='__main__':
    wait('protocol.json',1000)
    with ThreadPoolExecutor(max_workers=3) as pool:
        audit=pool.submit(run,'audit','--masks-only','--follow',logname='mask_audit')
        diag=pool.submit(run,'diagnostics')
        run('score_projection','--follow')
        wait('complete.json',60)
        diag.result()
        component=pool.submit(run,'verify','--components',logname='components')
        run('analyze')
        run('tables')
        audit.result()
        run('audit','--summary-only')
        run('figure')
        component.result()
        run('verify')
