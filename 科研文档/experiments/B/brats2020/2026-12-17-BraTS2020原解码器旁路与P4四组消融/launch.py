"""Wait for an idle card and run one registered validation, in the foreground."""
import os
from pathlib import Path
import subprocess
import sys
from idle import wait

here = Path(__file__).resolve().parent
out = Path(sys.argv[1])
assert not out.exists()
with open(str(out)+'.infer.log','x') as log:
    uuid = wait(int(sys.argv[2]))
    print('Starting',uuid,flush=True)
    subprocess.run([sys.executable,'-B','-u',str(here/'infer_projection.py'),str(out)],
                   env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,OMP_NUM_THREADS='4',
                            OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),
                   check=True,stdout=log,stderr=subprocess.STDOUT)
