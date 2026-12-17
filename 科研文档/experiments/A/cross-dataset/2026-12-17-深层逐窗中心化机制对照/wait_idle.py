from guard import preflight,run
import time,sys
from pathlib import Path
out=Path(sys.argv[1])
i=sys.argv[2]
assert not out.exists() and out.name.endswith('window-centering')
last=False
for _ in range(80):
    try:
        uuid,ctx=preflight(i)
        idle=not ctx
    except AssertionError:
        idle=False
    if idle and last:
        run(out,i,'extract.py')
        break
    last=idle
    time.sleep(15)
else:raise RuntimeError('No free card')
