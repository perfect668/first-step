"""Finite, separately restartable CPU work on finalized trajectories."""
import os,sys,time,subprocess,traceback
from common9 import Z,N,KEYS,TESTS,ARMS,read,sha,utc
from queue9 import atomic,lock,HALT

def work():
    mutex=lock(Z/'locks/post.lock')
    while not (Z/'freeze.json').exists():
        if time.time()>=HALT-240:return
        time.sleep(6)
    seal=sha(Z/'freeze.json')
    py=sys.executable
    paths=[f'{t}/{k}/{g}' for t in TESTS for k in KEYS for g in 'CDAB']
    def log(name,args):
        path=Z/'logs'/(name+'.log')
        with path.open('ab',buffering=0) as stream:
            proc=subprocess.Popen([py,'-u',*map(str,args)],stdin=subprocess.DEVNULL,
                                  stdout=stream,stderr=subprocess.STDOUT)
        print('START',name,proc.pid,utc(),flush=True)
        return proc

    # All children inherit this command's own process group. No CUDA work.
    cameras=log('rig',[N/'capture9.py','--workers','7'])
    first=log('film00',[N/'film9.py','normal/m9_00','--wait','--workers','4'])
    errors=[]
    done=0
    last=0
    try:
        from measure9 import analyze
        while time.time()<HALT-30:
            n=0
            for name in paths:
                p=Z/name
                complete=p/'complete.json'
                if not complete.is_file() or name in errors:continue
                dst=Z/'measures'/name
                if (dst/'report.json').is_file():
                    n+=1
                    continue
                try:
                    assert read(complete)['seal']==seal
                    analyze(p,dst)
                    n+=1
                except Exception:
                    traceback.print_exc()
                    errors.append(name)
            if time.time()-last>90 or done!=n:
                done=n
                last=time.time()
                data=dict(utc=utc(),measured=done,exceptions=errors,acquisition=cameras.poll(),film00=first.poll())
                atomic(Z/'review_progress.json',data)
                print('POST',data,flush=True)
            if n+len(errors)==160:break
            time.sleep(8)
    finally:
        video_code=first.wait()
        rig_code=cameras.wait()
    print('POST ENDED',done,errors,video_code,rig_code,flush=True)
    if errors or video_code or rig_code:raise SystemExit(1)

if __name__=='__main__':work()
