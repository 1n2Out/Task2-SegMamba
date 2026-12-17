"""Observe GPU UUIDs only. No reservation or CUDA initialization."""
import datetime
import os
import subprocess
from time import sleep, monotonic

def query(flag, fields):
    out = subprocess.check_output(['nvidia-smi', '--query-'+flag+'='+fields,
                                  '--format=csv,noheader,nounits'],text=True)
    return [[v.strip() for v in row.split(',')] for row in out.splitlines()]

def available():
    busy = {uuid for uuid,name,pid in query('compute-apps','gpu_uuid,process_name,pid')
            if not name.endswith('/gnome-remote-desktop-daemon') and pid not in os.getenv('IDLE_CONTEXTS','').split(',')}
    gpus = query('gpu','index,uuid,utilization.gpu,memory.used')
    priority = ['1','0','2','3','4','5']
    idle = {i:uuid for i,uuid,load,mb in gpus if uuid not in busy and int(load)==0 and int(mb)<1024}
    return [idle[i] for i in priority if i in idle], ' '.join(i+':'+v+'/'+mb for i,_,v,mb in gpus)

def wait(seconds):
    deadline = monotonic()+seconds
    last = []
    while monotonic()<deadline:
        free,summary = available()
        print(datetime.datetime.now().isoformat(),summary,free,flush=True)
        for uuid in free:
            if uuid in last:
                return uuid
        last = free
        sleep(15 if free else 30)
    raise TimeoutError('No idle card')

if __name__=='__main__':
    print(wait(3600))
