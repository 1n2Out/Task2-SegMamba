"""Wait in sequence for a compute-idle device, then enter the guarded launcher."""
from guard import run,preflight
from idle import query
from pathlib import Path
import sys,time,datetime
def choose(previous):
    last=set()
    deadline=time.monotonic()+4200
    while time.monotonic()<deadline:
        seen=query('gpu','index,uuid,utilization.gpu,memory.used')
        current=set()
        for i,uuid,load,mem in seen:
            if load=='0' and int(mem)<1024:
                try:
                    preflight(i)
                except AssertionError:continue
                current.add(i)
        print(datetime.datetime.now().isoformat(),[i+':'+u+'/'+m for i,_,u,m in seen],sorted(current),flush=True)
        for i in [previous,'4','2','5','3','0','1']:
            if i in last&current:return i
        last=current
        time.sleep(15 if current else 30)
    raise RuntimeError('No available GPU')
if __name__=='__main__':
    prev=None
    for p in sys.argv[1:]:
        dest=Path(p)
        assert p.startswith('results/brats20') and 'vscan' in p and not dest.exists()
        prev=choose(prev)
        run(dest,prev,'run_vscan.py')
