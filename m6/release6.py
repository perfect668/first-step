"""Offline zero-velocity forecasts at release. Never imported by the online policy."""
import sys
from pathlib import Path
import numpy as np
from assess import save
from cost6 import Metrics
from lock6 import read
from paired import NAMES,MODES
from worlds import Pool, Snapshot
from smoke import snapshot
from cloth import Grip
from motion import Kinematics


def diagnostic(folder,output):
    cfg = read(folder/'config.json')
    events = read(folder/'events.json')
    states = read(folder/'states.json')
    releases = [r for r in events if r['event']=='release' and r['ids']]
    if not releases:
        return []
    raw = np.load(folder/'raw.npz')
    q,tip,gap,j,ids = [raw[k] for k in ('q','tip','gap','j','ids')]
    counts = np.load(folder/'coverage.npz')['count']
    kin = Kinematics(cfg)
    pool = Pool(cfg,1)
    metrics = Metrics(cfg,pool.env.mesh,q[0])
    first = next(e['first']-1 for e in events if e['event']=='stage' and e['phase']=='to_knee')
    pool.start(snapshot(folder,first),True)
    assert pool.run.launch(1).result()['error']==0
    results = []
    points = {}
    for number,release in enumerate(releases):
        name = 'S'+str(number+1)
        tick = release['tick']
        t = tick-1440
        if t+25>=len(q):
            continue
        for offset in (-25,-5,0):
            i = t+offset
            hand = Grip(tip[i].copy(),float(gap[i]),np.asarray(release['ids']),np.asarray(release['local_m']))
            np.testing.assert_array_equal(ids[i][ids[i]>=0],hand.ids)
            obs = Snapshot(q[i].copy(),hand,j[i].copy(),tick+offset,str(raw['phase'][i+1]))
            pool.start(obs,True)
            for n in range(i+1,i+26):
                if n==t+1:
                    pool.release(0)
                cmd = kin.fk(j[n],gap[n])
                np.testing.assert_allclose(cmd.tip,tip[n],atol=1.e-9,rtol=0)
                pool.drive(0,cmd.tip,cmd.gap)
                pool.run.launch(1)
            status = pool.run.result()
            assert status['error']==0 and status['completed']==25
            pool.verify_static(pool.ws[0])
            forecast = pool.read()
            points[name+'_'+str(offset)] = forecast[0]
            predicted = int(metrics.count(forecast)[0])
            actual = int(counts[i+25])
            target = states.get(name,{}).get('target',{})
            results.append(dict(state=name,release=tick,offset=offset,start=i+1440,end=i+1465,
                                predicted=predicted,actual=actual,delta_points=predicted-actual,
                                release_count=int(counts[t]),after25=int(counts[t+25]),
                                end_count=target.get('covered'),stable=states.get(name,{}).get('stable')))
    output.mkdir(exist_ok=True,parents=True)
    save(output/'forecast.json',results)
    np.savez_compressed(output/'forecast.npz',**points)
    print(str(folder),[(r['state'],r['offset'],r['predicted'],r['actual']) for r in results],flush=True)
    return results


if __name__=='__main__':
    root = Path(sys.argv[1])
    trials = read(root/'runs.json')
    assert len(trials)==10 and all('result' in trial for trial in trials)
    for case in NAMES.values():
        for mode in MODES:
            diagnostic(root/case/mode,root/'diagnostics'/case/mode)
