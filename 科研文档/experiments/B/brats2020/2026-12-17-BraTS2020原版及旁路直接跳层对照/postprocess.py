"""CPU pipeline. Start alongside launch.py or after a successful inference."""
from pathlib import Path
import os
import subprocess
import sys
from time import monotonic, sleep
from concurrent.futures import ThreadPoolExecutor

HERE = Path(__file__).resolve().parent


def run(script,*args):
    with open(str(out)+'.'+script+'.log','x') as log:
        subprocess.run([sys.executable,'-B','-u',str(HERE/(script+'.py')),str(out),*args],
                       env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',
                                OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),
                       check=True,stdout=log,stderr=subprocess.STDOUT)


if __name__=='__main__':
    out = Path(sys.argv[1])
    until = monotonic()+int(sys.argv[2])
    while not (out/'protocol.json').exists():
        log = Path(str(out)+'.infer.log')
        if log.is_file() and 'Traceback (most recent call last)' in log.read_text():
            raise RuntimeError(str(log))
        if monotonic()>=until:
            raise TimeoutError('No inference started')
        sleep(5)
    with ThreadPoolExecutor(max_workers=2) as workers:
        future = workers.submit(run,'audit','--follow')
        run('score_projection','--follow')
        while not (out/'complete.json').exists():
            if monotonic()>until+1800:
                raise TimeoutError('Missing complete.json')
            sleep(1)
        run('analyze')
        diag = workers.submit(run,'diagnostics')
        run('tables')
        future.result()
        diag.result()
    print('Complete',out)
