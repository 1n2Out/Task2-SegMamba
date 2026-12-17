from pathlib import Path
import sys,subprocess,time,os
folder=Path(__file__).resolve().parent
root=Path(sys.argv[1])
end=time.monotonic()+600
while not (root/'complete.json').is_file() or not (root/'risk.json').is_file():
    assert time.monotonic()<end
    time.sleep(2)
for key in ['analyze','tables','audit']:
    with open(str(root)+'.'+key+'.log','x') as log:
        subprocess.run([sys.executable,'-B','-u',str(folder/(key+'.py')),str(root)],check=True,
                       env=dict(os.environ,OMP_NUM_THREADS="4",MKL_NUM_THREADS="4",OPENBLAS_NUM_THREADS="1"),
                       stdout=log,stderr=subprocess.STDOUT)
