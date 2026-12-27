"""One foreground reproducibility command, isolated from the original queue."""
from pathlib import Path
import argparse,os,sys,subprocess,time,shutil,re
from common9 import Z,N,M,E,BASE,TESTS,KEYS,sha,read,dump,hashes,SENSOR
from queue9 import lock,ticks

ORIGINAL=BASE.parent/'results/m9_20261227T1439Z'
RECORD=N/'evidence/freeze.json'

def precheck():
    from freeze9 import files,split
    assert Z.resolve().parent==(BASE.parent/'results').resolve()
    assert re.fullmatch('replay_m9_[A-Za-z0-9_-]{1,30}',Z.name) and not Z.is_symlink()
    assert Z.resolve()!=ORIGINAL.resolve()
    assert len(os.fsencode(SENSOR))<108
    record=read(RECORD)
    assert record['source']==files() and record['models']==hashes()
    assert record['seeds']==split()
    for key,h in record['libraries'].items():
        if key!='separate9.so':assert h==sha(Path(os.environ['M5_LIB'])/key)
    assert Path(os.environ['TRAIN_PY']).is_file()
    print('Frozen input check passed',sha(RECORD),'destination',Z,flush=True)

def safe_root():
    # A new named directory is either empty or explicitly owned by this replay.
    claim=Z/'manual-reproduction.json'
    if Z.exists() and any(Z.iterdir()) and not claim.is_file():raise FileExistsError(Z)
    if not claim.exists():
        Z.mkdir(exist_ok=True,parents=True)
        dump(claim,dict(seal=sha(RECORD),path=str(Z)))
    assert read(claim)==dict(seal=sha(RECORD),path=str(Z))
    mutex=lock(Z/'locks/manual.lock')
    for k in ['evidence','logs','normal','disturb','lib','cameras','measures','queue']:(Z/k).mkdir(exist_ok=True)
    for p in [Z/'freeze.json',Z/'evidence/freeze.json']:
        if not p.exists():shutil.copyfile(RECORD,p)
        assert sha(p)==sha(RECORD)
    lib=Z/'lib/separate9.so'
    if not lib.exists():
        subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared',str(N/'separate9.cc'),'-o',str(lib)],check=True)
    from freeze9 import verify
    assert verify()==sha(RECORD)
    return mutex

def eye_start():
    if SENSOR.exists():
        old=Z/'eye.json'
        if not old.is_file() or ticks(read(old)['pid']) is not None:raise RuntimeError('inspect existing eye socket')
        SENSOR.rename(Z/('expired-'+str(time.time_ns())+'.sock'))
    with (Z/'logs/eye.log').open('ab') as f:
        proc=subprocess.Popen([os.environ['TRAIN_PY'],'-Bu',str(N/'eye9.py')],stdout=f,stderr=subprocess.STDOUT)
    try:
        for _ in range(180):
            if proc.poll() is not None:raise RuntimeError('see '+str(Z/'logs/eye.log'))
            if SENSOR.exists() and (Z/'eye.json').is_file() and read(Z/'eye.json')['pid']==proc.pid:return proc
            time.sleep(.5)
        raise TimeoutError(SENSOR)
    except BaseException:
        eye_stop(proc)
        raise

def eye_stop(p):
    if p is not None and p.poll() is None:
        p.terminate()
        try:p.wait(12)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()

def one(test,key,g):
    from freeze9 import verify
    from trial9 import run,finish
    from formal9 import guard
    assert test in TESTS and key in KEYS and g in 'ABCD'
    p=Z/test/key/g
    with guard(p):
        seal=verify()
        if (p/'complete.json').exists():
            assert read(p/'complete.json')['seal']==seal
            return
        if (p/'executed.json').exists():
            assert read(p/'executed.json')['seal']==seal
            finish(p)
        else:
            if p.exists():
                keep=Z/'interrupted'/test/key/(g+'-'+str(time.time_ns()))
                keep.parent.mkdir(exist_ok=True,parents=True)
                p.rename(keep)
            record=next(x for x in read(RECORD)['seeds'] if x['id']==key)
            run(p,record,g,test=='disturb',False,seal)

def manual(all_sets,workers):
    from formal9 import same
    from measure9 import analyze
    from capture9 import package,blocks,index,settings,init_worker
    from concurrent.futures import ProcessPoolExecutor
    from bundle9 import release
    supervisor=ORIGINAL/'queue/supervisor.json'
    if supervisor.is_file():
        m=read(supervisor)
        if ticks(m['pid'])==m['ticks']:raise RuntimeError('original queue active')
    mutex=safe_root()
    dest=Z/'evidence'
    py=sys.executable
    tasks=[(t,k,g) for t in (TESTS if all_sets else TESTS[:1])
           for k in (KEYS if all_sets else KEYS[:1]) for g in 'CDAB']
    eye=None
    try:
        for t,k,g in tasks:
            path=Z/t/k/g
            if (path/'complete.json').is_file():
                assert read(path/'complete.json')['seal']==sha(RECORD)
                continue
            if shutil.disk_usage(Z).free<4*2**30:raise OSError('low storage before '+str(path))
            if eye is None:eye=eye_start()
            job=[py,'-Bu',str(N/'reproduce9.py'),'--episode',t,k,g]
            print('RUN',t,k,g,flush=True)
            with (Z/'logs'/(t+'-'+k+'-'+g+'.log')).open('ab') as f:
                subprocess.run(job,stdout=f,stderr=subprocess.STDOUT,check=True)
    finally:eye_stop(eye)
    dump(Z/'cameras/rig.json',settings())
    with ProcessPoolExecutor(max_workers=workers,initializer=init_worker) as pool:
        for t,k,g in tasks:
            p=Z/t/k/g
            if g=='B':same(t,k)
            target=Z/'measures'/t/k/g
            if not (target/'report.json').is_file():analyze(p,target)
            if (Z/'cameras'/t/k/g/'capture.json').is_file():continue
            parts=blocks(p)
            assert list(pool.map(package,[(p,b) for b in parts]))==[b['id'] for b in parts]
            index(p,parts)
    release(dest,partial=not all_sets)
    for script in ['film9','slow9']:
        if script=='slow9' and (Z/'media/normal/m9_00_close.json').exists():continue
        subprocess.run([py,'-Bu',str(N/(script+'.py')),'normal/m9_00','--workers',str(workers)],check=True)
    shutil.copytree(Z/'media/normal',dest/'media',dirs_exist_ok=True)
    flags=[] if all_sets else ['--partial']
    subprocess.run([py,'-B',str(N/'verify9.py'),str(dest),'--server',*flags],check=True)
    subprocess.run([py,'-B',str(N/'review9.py'),str(dest),'--out',str(Z/'review.html'),*flags],check=True)
    print('REPLAY READY',Z/'review.html')

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Do not disable validation with -O')
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--workers',type=int,default=5,choices=range(1,13))
    action=a.add_mutually_exclusive_group(required=True)
    action.add_argument('--check',action='store_true')
    action.add_argument('--first',action='store_true',help='first four, normal condition')
    action.add_argument('--all',action='store_true',help='all 160')
    action.add_argument('--episode',nargs=3,help=argparse.SUPPRESS)
    opt=a.parse_args()
    precheck()
    if opt.episode:
        assert (Z/'manual-reproduction.json').is_file()
        one(*opt.episode)
    elif not opt.check:manual(opt.all,opt.workers)
