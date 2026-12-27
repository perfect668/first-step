"""Explicit re-entry only. No operation is re-armed beyond the time fence."""
import os,subprocess,sys,time,signal
from pathlib import Path
from queue9 import Z,N,Q,stamp,read,atomic,ticks,lock,add,DRAIN,END,new

def alive(rec):
    return rec and ticks(rec['pid']) is not None and rec.get('ticks')==ticks(rec['pid'])

def wait(probe,p):
    for _ in range(120):
        if probe():return
        if p.poll() is not None:raise RuntimeError(('process terminated',p.pid,p.returncode))
        time.sleep(.5)
    raise TimeoutError(p.pid)

def run():
    if time.time()>=DRAIN:
        print('No new dispatch. Cutoff',stamp(END),read(Z/'progress.json'))
        return
    from freeze9 import verify
    seal=verify()
    mutex=lock(Q/'resume.lock')
    if (Q/'finish').exists():
        print('Queue intentionally sealed',read(Z/'progress.json'))
        return
    current=read(Q/'supervisor.json')
    if not alive(current):
        for p in sorted((Q/'status').glob('*.json')):
            rec=read(p)
            if rec['state']=='running':
                if alive(rec):raise RuntimeError(('worker still active',rec['pid']))
                rec.update(state='interrupted',checked=stamp())
                atomic(p,rec)
        eye=read(Z/'eye.json')
        if not eye or not ticks(eye['pid']) or os.fsencode(str(N/'eye9.py')) not in Path(
                f"/proc/{eye['pid']}/cmdline").read_bytes().split(b'\0'):
            sock=Z/'eye.sock'
            if sock.is_socket():sock.rename(Z/('stale.'+str(time.time_ns())+'.sock'))
            p=new([os.environ['TRAIN_PY'],'-u',str(N/'eye9.py')],Z/'logs/eye-resume.log')
            wait(lambda:sock.exists() and read(Z/'eye.json',{}).get('pid')==p.pid,p)
        if not (Q/'test.json').is_file():
            subprocess.run([sys.executable,str(N/'queue9.py'),'smoke'],check=True)
        p=new([sys.executable,'-u',str(N/'queue9.py'),'start'],Z/'logs/supervisor-resume.log')
        wait(lambda:alive(read(Q/'supervisor.json')),p)
    current=read(Q/'supervisor.json')
    assert alive(current) and alive(current['inference'])
    def pending(script):
        for p in (Q/'jobs').glob('*.json'):
            j=read(p)
            if j['script']==script and read(Q/'status'/p.name,{}).get('state','running')=='running':return True
        return False
    batch=str(time.time_ns())
    count=sum(len(list((Z/t).glob('m9_*/*/complete.json'))) for t in ('normal','disturb'))
    cams=sum(len(list((Z/'cameras'/t).glob('m9_*/*/capture.json'))) for t in ('normal','disturb'))
    if count<160 and not pending('formal9.py'):add('series-'+batch,'sim','formal9.py',[],350)
    if not pending('post9.py') and not pending('capture9.py') and (cams<160 or count<160):
        add('review-'+batch,'cpu','post9.py',[],180)
    print('ACTIVE',current['pid'],seal,count,cams)

if __name__=='__main__':run()
