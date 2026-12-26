"""Recorded M5 motions for the offline concurrency test only."""
from pathlib import Path
import sys
import json
import numpy as np
from assess import save
from cloth import Grip, digest
from worlds import now, Snapshot, Pool


def snapshot(folder,tick):
    with np.load(folder/'raw.npz') as d:
        ev = json.loads((folder/'events.json').read_text())
        a = [x for x in ev if x['event']=='close' and x['tick']<=tick][-1]
        i = tick-int(d['tick'][0])
        grip = Grip(d['tip'][i],float(d['gap'][i]),np.array(a['ids']),np.array(a['local_m']))
        np.testing.assert_array_equal(grip.ids,d['ids'][i])
        return Snapshot(d['q'][i],grip,d['j'][i],tick,str(d['phase'][i+1]))


def smoke(src,out,size):
    cfg = json.loads((src/'config.json').read_text())
    pool = Pool(cfg,size)
    raw = np.load(src/'raw.npz')
    tick = 2130
    obs = snapshot(src,tick)
    tips = raw['tip'][tick-1440+1:tick-1440+26]
    print('pool',len(pool.ws),pool.n,len(pool.free),pool.static_hash,flush=True)
    trials = []
    endpoints = []
    for i in range(6):
        if i in (2,4):
            other = snapshot(src, 2470 if i==2 else 4400)
            pool.start(other)
            for k,T in enumerate(raw['tip'][other.tick-1440+1:other.tick-1440+26]):
                for lane in range(size):
                    pool.drive(lane,T,.004)
                pool.run.launch(1)
            assert pool.run.result()['completed']==25
        t = now()
        pool.start(obs,audit=i in (1,4))
        t1 = now()
        for T in tips:
            for lane in range(size):
                pool.drive(lane,T,.004)
            pool.run.launch(1)
        status = pool.run.result()
        q = pool.read()
        t2 = now()
        assert not status['error'] and status['completed']==25
        if size>1:
            assert all(s['completed']==25 for s in status['worlds'])
        for z,w in zip(q,pool.ws):
            np.testing.assert_array_equal(z,q[0])
            pool.verify_static(w)
        rec = dict(sync_ms=(t1-t)*1000,roll_ms=(t2-t1)*1000,status=status,sha256=digest(q[0]))
        endpoints.append(q[0].copy())
        rec['max_difference_from_previous_m'] = float(abs(q[0]-endpoints[-2 if i else 0]).max())
        print(i,round(rec['sync_ms'],2),round(rec['roll_ms'],2),rec['sha256'][:12],float(abs(q[0]-endpoints[-2 if i else 0]).max()),flush=True)
        trials.append(rec)
    assert len(set(row['sha256'] for row in trials[1:]))==1
    save(out,dict(size=size,independent=pool.run.independent,tick=tick,static_hash=pool.static_hash,
                  cloth=pool.n,total=len(pool.free),observed_q=digest(obs.q),trials=trials))


if __name__=='__main__':
    smoke(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
