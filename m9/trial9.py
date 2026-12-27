"""One worker per episode. Completion follows execution, M5 scoring and archival."""
import os, argparse, time
from pathlib import Path
import numpy as np
from common9 import *
from queue9 import lock,atomic,DRAIN

def archive(p):
    from checks import check
    from clock7 import store_positions
    result=check(p,Path(os.environ['M5_LIB']))
    d=load(p/'raw.npz')
    assert (len(d['tick'])-1)%5==0
    view={k:v[::5] for k,v in d.items()}
    motion={k:v for k,v in d.items() if k not in ('q','v')}
    np.savez_compressed(p/'frames.npz',**view)
    np.savez_compressed(p/'motion.npz',**motion)
    for k,v in load(p/'frames.npz').items():np.testing.assert_array_equal(view[k],v)
    for k,v in load(p/'motion.npz').items():np.testing.assert_array_equal(motion[k],v)
    store_positions(p,d['q'])
    dump(p/'record.json',dict(first=int(view['tick'][0]),last=int(view['tick'][-1]),hz=120,
         stride=5,frames=len(view['tick']),source=sha(p/'raw.npz'),frames_sha256=sha(p/'frames.npz')))
    return result

def run(p,record,group,disturb,audit,seal=None):
    start=time.time()
    from body9 import execution
    assert not p.exists()
    execution(p,record,group,disturb,audit)
    atomic(p/'executed.json',dict(start=start,end=time.time(),seal=seal,wall_s=time.time()-start))
    return finish(p)

def finish(p):
    saved=read(p/'executed.json')
    start=time.time()
    result=archive(p)
    dur=time.time()-start
    files={a.name:sha(a) for a in sorted(p.iterdir()) if a.is_file() and a.name not in
           ('raw.npz','complete.json') and not a.name.endswith('.part')}
    done=dict(utc=utc(),seal=saved['seal'],execution_s=saved['wall_s'],post_s=dur,
              wall_s=saved['wall_s']+dur,result=result,files=files)
    atomic(p/'complete.json',done)
    # Position archive has already passed a byte-exact roundtrip. Keep the
    # original 61-tick windows' statistics and velocities at every control tick.
    (p/'raw.npz').unlink()
    print('COMPLETE',p,result['passed'],round(done['wall_s'],2),flush=True)
    return done

def dev(keys,groups,test,tag):
    from common7 import spec
    for key in keys:
        assert key in DEVELOPMENT
        for g in groups:
            assert g in ARMS
            out=Z/'dev'/tag/test/key/g
            with lock(out.parent/(g+'.lock')):
                if (out/'complete.json').exists():continue
                if time.time()>=DRAIN:return
                if (out/'executed.json').exists():finish(out)
                else:run(out,spec(key),g,test=='disturb',True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('groups')
    p.add_argument('test',choices=TESTS)
    p.add_argument('keys',nargs='+',choices=DEVELOPMENT)
    a=p.parse_args()
    assert a.tag.isalnum()
    dev(a.keys,a.groups,a.test,a.tag)
