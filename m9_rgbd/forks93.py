"""Diagnostic lifts for archived closes, never pooled with the new closed loops.
Preserve genuine failed captures. Only extend old prefixes which ended at closure.
"""
from pathlib import Path
import sys,os,time,subprocess
from collections import Counter
from tempfile import TemporaryDirectory
import numpy as np
from common9 import Z,O,R,load,read,sha,digest,dump
from queue9 import atomic,lock
from common7 import spec
from motion import Command
from lift_path import lift_commands
H9=Path(os.environ['H9'])
COUNT=12

def catalogue(split):
    out=Z/'clips'/split
    out.mkdir(parents=True,exist_ok=True)
    old=out/'catalogue.json'
    if old.exists():return read(old)
    rows=[]
    if split=='history':
        assert (Z/'freeze.json').is_file()
        for k in ['tr00','ab01','ab02','ab03','ab04','ab05']:
            for version in ['RGB','oracle']:
                p=H9/'dev/m91/again'/k/version
                rows.append(dict(scene=k,path=str(p),episode=str(p.relative_to(H9)),prefix='M9.1',grasp=2))
    else:
        assert split in ('train','validation')
        for r in read(R/'episodes.json'):
            if r['pool']==split:
                p=O/r['episode']
                rows.append(dict(scene=r['scene'],path=str(p),episode=r['episode'],prefix='M7',idx=r['idx']))
    result={}
    for r in rows:
        p=Path(r['path'])
        v=load(p/'frames.npz')
        ev=read(p/'events.json')
        for g,c in enumerate((a for a in ev if a['event']=='close'),1):
            if r.get('grasp',g)!=g:continue
            i=int(np.searchsorted(v['tick'],c['tick']))
            assert v['tick'][i]==c['tick']
            h=digest(*(v[k][i] for k in ('q','j','gap','v','tip','ids')))
            key=f'{len(result):03d}'
            if h not in result:
                result[h]=dict(**r,key=key,hash=h,tick=c['tick'],i=i,actual=c['ids'],method=c['method'],
                    extension=bool(i+COUNT>=len(v['tick'])),sources=[],frames_sha=sha(p/'frames.npz'))
                result[h]['grasp']=g
            result[h]['sources'].append(r['episode'])
    data=list(result.values())
    print(split,'unique closures',len(data),'forks',sum(x['extension'] for x in data),flush=True)
    assert len(data)=={'train':107,'validation':37,'history':12}[split]
    atomic(old,data)
    return data

def ccmd(v,i):
    return Command(v['j'][i].copy(),float(v['gap'][i]),v['tip'][i].copy(),v['goal'][i].copy())

def replay(p,v,r,b):
    end=r['tick']
    events=read(p/'events.json')
    ticks=lambda k:{x['tick'] for x in events if x['event']==k}
    closed,opened=ticks('close'),ticks('release')
    for i,t in enumerate(v['tick'][:r['i']+1]):
        if i:
            assert t==b.env.tick+5
            b.tick_step(str(v['phase'][i]),ccmd(v,i),t in closed,t-5 in opened)
        assert t==b.env.tick
        np.testing.assert_array_equal(v['q'][i],b.q,err_msg=str(t))
        np.testing.assert_array_equal(v['v'][i],b.v,err_msg=str(t))
        np.testing.assert_array_equal(v['ids'][i],b.rows[-1][8])
    assert b.env.tick==end and list(b.grip.ids)==r['actual']
    # When available, also check the complete 120 Hz position prefix.
    n=end-1440+1
    h=None
    if (p/'raw.npz').exists():
        with np.load(p/'raw.npz') as w:q=w['q'][:n]
    elif (p/'q120.zst').exists():
        from clock7 import unpack
        q=unpack(p/'q120.zst')[:n]
    else:q=None
    if q is not None:
        a=np.stack([x[-2] for x in b.rows])
        np.testing.assert_array_equal(q,a)
        h=digest(a)
    return h

def extend(out,r):
    from body9 import Body
    p=Path(r['path'])
    v=load(p/'frames.npz')
    assert sha(p/'frames.npz')==r['frames_sha'] and r['extension'] and r['i']==len(v['tick'])-1
    target=out/(r['key']+'.npz')
    proof=target.with_suffix('.json')
    rec=spec(r['scene'])
    np.random.seed(rec['seed'])
    start=time.monotonic()
    with TemporaryDirectory(dir=Z/'tmp',prefix='replay_') as d:
        b=Body(Path(d)/'segment',rec,True,False)
        h=replay(p,v,r,b)
        cmds=lift_commands(b.cfg,b.last,r['grasp'],COUNT)
        assert len(cmds)==COUNT
        phase='lift_edge' if r['grasp']==1 else 'free_fold'
        for cmd in cmds:
            b.tick_step(phase,cmd,False,False)
        b.guard.close()
        seq=b.rows[-1-5*(COUNT+2)::5]
        data={name:np.stack([x[idx] for x in seq]) for name,idx in [('tick',0),('j',2),('gap',3),('tip',4),('count',6),('ids',8),('q',10),('v',11)]}
        assert len(seq)==COUNT+3 and data['tick'][2]==r['tick']
        assert digest(*(data[k][2] for k in ('q','j','gap','v','tip','ids')))==r['hash']
        np.savez_compressed(target,**data)
        atomic(proof,dict(sha=sha(target),source=r['hash'],tick=r['tick'],prefix120=h,verified24=r['i']+1,
             lift=phase,steps=COUNT,seconds=time.monotonic()-start))
        print('EXTENDED',r['episode'],r['grasp'],r['actual'],phase,round(time.monotonic()-start,2),flush=True)

def batch(split,limit):
    out=Z/'clips'/split
    records=catalogue(split)
    errors=[]
    with lock(Z/'sim.lock'):
        for r in records:
            if not r['extension']:continue
            proof=out/(r['key']+'.json')
            if proof.exists():
                assert sha(proof.with_suffix('.npz'))==read(proof)['sha']
                continue
            cmd=[sys.executable,'-Bu',__file__,'extend',split,r['key']]
            if subprocess.call(cmd):errors.append(r['key'])
            if limit==1:break
            limit-=1
    print('BATCH',split,'errors',errors,flush=True)
    if errors:raise SystemExit(2)
if __name__=='__main__':
    if sys.argv[1]=='extend':
        split,key=sys.argv[2:]
        extend(Z/'clips'/split,catalogue(split)[int(key)])
    elif sys.argv[1]=='index':catalogue(sys.argv[2])
    else:batch(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 0)
