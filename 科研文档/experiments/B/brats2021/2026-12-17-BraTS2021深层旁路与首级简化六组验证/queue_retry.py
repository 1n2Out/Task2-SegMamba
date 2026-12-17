"""Run a fresh guarded attempt only after the separate pilot has released this device."""
import sys,time
from pathlib import Path
from guard import run,preflight
pilot,out,idx=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
assert not out.exists()
for _ in range(240):
    if (pilot/'complete.json').exists():
        time.sleep(4)
        preflight(idx)
        run(out,idx,'infer_skip.py')
        break
    time.sleep(3)
else:
    raise TimeoutError('pilot did not complete')
