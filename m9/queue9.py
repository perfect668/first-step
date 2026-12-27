"""Finite run supervisor. One simulation lane, one diagnostic CPU lane.
No recurring jobs. No daemon survives the user-specified absolute deadline.
"""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import os,sys,time,signal,fcntl,subprocess,shutil,json,traceback,hashlib,re

ZONE=timezone(timedelta(hours=8))
END=int(datetime.fromisoformat('2026-12-28T08:00:00+08:00').timestamp())
assert END==1798416000
REVIEW=END-1200
DRAIN=END-600
SAVE=END-120
HALT=SAVE-30
Z=Path(os.environ['Z']).resolve()
N=Path(__file__).resolve().parent
Q=Z/'queue'
PY=sys.executable
NAME='M9-'+Z.name.split('_')[-1]

def stamp(t=None):
    return datetime.fromtimestamp(time.time() if t is None else t,ZONE).isoformat(timespec='seconds')

def atomic(p,d):
    p.parent.mkdir(exist_ok=True,parents=True)
    temp=p.with_name(p.name+f'.{os.getpid()}.part')
    temp.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    temp.replace(p)

def read(p,default=None):
    return json.loads(p.read_text()) if p.is_file() else default

def lock(p):
    p.parent.mkdir(exist_ok=True,parents=True)
    f=p.open('a')
    fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return f

def ticks(pid):
    try:return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19]
    except FileNotFoundError:return None

def note(*args):print(stamp(),*args,flush=True)
def new(cmd,log):
    log.parent.mkdir(exist_ok=True,parents=True)
    with log.open('ab',buffering=0) as w:
        return subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=w,stderr=subprocess.STDOUT,
                                start_new_session=True,close_fds=True)

def stop_group(proc):
    # Each command has a private process group, including its workers.
    for sig in [signal.SIGTERM,signal.SIGKILL]:
        try:os.killpg(proc.pid,sig)
        except ProcessLookupError:break
        if sig==signal.SIGTERM:time.sleep(.6)
    return proc.wait(timeout=4)

def stop_eye(rec):
    if rec and ticks(rec['pid'])==rec['ticks']:
        cmd=Path('/proc/%d/cmdline'%rec['pid']).read_bytes().split(b'\0')
        if os.fsencode(str(N/'eye9.py')) in cmd:os.kill(rec['pid'],signal.SIGTERM)

def fixture(root):
    if not (root/'one.json').is_file():
        time.sleep(.35)
        atomic(root/'one.json',dict(pid=os.getpid(),tick=stamp()))
    while not (root/'resume').exists():time.sleep(.05)
    time.sleep(.35)
    atomic(root/'two.json',dict(pid=os.getpid(),tick=stamp(),one=read(root/'one.json')))

def smoke():
    root=Q/('test-'+str(time.time_ns()))
    root.mkdir(parents=True)
    log=root/'smoke.log'
    proof=[]
    for attempt in range(2):
        if attempt:(root/'resume').touch()
        start=time.time()
        deadline=start+(2.3 if not attempt else 4.)
        proc=new([PY,__file__,'fixture',str(root)],log)
        while proc.poll() is None and time.time()<deadline:time.sleep(.03)
        done=proc.poll() is not None
        code=proc.returncode if done else stop_group(proc)
        assert (root/'one.json').is_file() and done==bool(attempt)
        assert (root/'two.json').is_file()==bool(attempt) and ((code==0)==bool(attempt))
        proof.append(dict(pid=proc.pid,timeout=not done,status=code,deadline=deadline,
                 start=start,end=time.time(),saved=read(root/'one.json'),resumed=read(root/'two.json')))
    assert proof[1]['resumed']['one']==proof[0]['saved']
    atomic(Q/'test.json',proof)
    note('Timeout and resume verified',proof)

def add(name,lane,script,args,estimate=0):
    assert lane in ('sim','cpu') and re.fullmatch('[a-zA-Z0-9_.-]+',name)
    assert re.fullmatch('[a-zA-Z0-9_]+9[.]py',script) and (N/script).is_file()
    assert time.time()<(DRAIN if lane=='sim' else HALT)
    item=dict(id=name,lane=lane,script=script,args=args,created=time.time(),estimate=int(estimate))
    path=Q/'jobs'/(name+'.json')
    if path.exists():raise FileExistsError(path)
    atomic(path,item)
    note('Queued',name,lane)

def progress(meta,busy):
    d=dict(meta,now=stamp(),phase='wrap' if time.time()>=DRAIN else
           'review' if time.time()>=REVIEW else 'active',free_gib=round(shutil.disk_usage(Z).free/2**30,2),
           running=[dict(job=t['id'],pid=p.pid,pgid=p.pid,started=stamp(t['start'])) for p,t in busy.values()],
           experiment=read(Z/'summary_progress.json',{}),post=read(Z/'post_progress.json',{}),
           cameras=read(Z/'camera_progress.json',{}))
    d['jobs']={p.stem:read(p)['state'] for p in sorted((Q/'status').glob('*.json'))}
    atomic(Z/'progress.json',d)
    return d

def main():
    if time.time()>=END:raise SystemExit('Deadline already passed. Read status only.')
    mutex=lock(Q/'supervisor.lock')
    assert read(Q/'test.json')[-1]['status']==0
    eye=read(Z/'eye.json')
    eye_guard=None
    if eye:
        pid=eye['pid']
        live=ticks(pid)
        if live and os.fsencode(str(N/'eye9.py')) in Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0'):
            eye_guard=dict(pid=pid,ticks=live)
    meta=dict(queue=NAME,pid=os.getpid(),session=os.getsid(0),ticks=ticks(os.getpid()),start=stamp(),
              review=stamp(REVIEW),no_new_simulation=stamp(DRAIN),stop_children=stamp(HALT),
              checkpoint_by=stamp(SAVE),deadline=stamp(END),epoch=END,inference=eye_guard,
              source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    atomic(Q/'supervisor.json',meta)
    note('READY',meta)
    busy={}
    def alarm(*_):raise SystemExit('scope shutdown')
    signal.signal(signal.SIGALRM,alarm)
    signal.signal(signal.SIGTERM,alarm)
    signal.setitimer(signal.ITIMER_REAL,max(.1,END-time.time()-45))
    last=update=0
    def save(info):atomic(Q/'status'/(info['id']+'.json'),info)
    try:
        while time.time()<HALT and not (Q/'finish').exists():
            change=False
            for lane,(p,t) in list(busy.items()):
                status=p.poll()
                if status is None:continue
                t.update(end=time.time(),status=status,wall_s=round(time.time()-t['start'],3),
                         state='done' if status==0 else 'error')
                note('END',t['id'],status,t['wall_s'])
                save(t)
                del busy[lane]
                change=True
            for job in sorted((Q/'jobs').glob('*.json'),key=lambda x:x.stat().st_mtime_ns):
                if (Q/'status'/job.name).exists():continue
                task=read(job)
                lane=task['lane']
                if lane in busy or (Q/('pause-'+lane)).exists():continue
                if time.time()>=HALT or (lane=='sim' and time.time()>=DRAIN):continue
                if time.time()+task['estimate']>HALT or shutil.disk_usage(Z).free<3*2**30:continue
                cmd=[PY,'-u',str(N/task['script']),*task['args']]
                log=Z/'logs'/(task['id']+'.log')
                task.update(start=time.time(),command=cmd,log=str(log))
                p=new(cmd,log)
                task.update(state='running',pid=p.pid,ticks=ticks(p.pid))
                busy[lane]=(p,task)
                save(task)
                note('BEGIN',task['id'],p.pid,log)
                change=True
            if change or time.time()-update>=15:
                d=progress(meta,busy)
                update=time.time()
                if change or update-last>=600:
                    note('CHECK',d['free_gib'],d['running'],d['experiment'],d['post'],d['cameras'])
                    last=update
            time.sleep(1.)
    finally:
        for p,t in list(busy.values()):
            code=stop_group(p)
            t.update(end=time.time(),status=code,state='interrupted',wall_s=time.time()-t['start'])
            save(t)
            note('INTERRUPTED',t['id'],code)
        busy.clear()
        stop_eye(eye_guard)
        meta.update(stopped=stamp())
        progress(meta,busy)
        atomic(Q/'ended.json',meta)
        note('EXIT',meta)

if __name__=='__main__':
    op=sys.argv[1]
    if op=='fixture':fixture(Path(sys.argv[2]))
    elif op=='smoke' and time.time()<HALT:smoke()
    elif op=='start':main()
    elif op=='add':add(*sys.argv[2:5],sys.argv[6:],sys.argv[5])
    elif op=='status':print(read(Z/'progress.json'))
    else:raise ValueError(op)
