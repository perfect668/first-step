"""Regression for the planning-world reset using observations from the initial collection."""
from pathlib import Path
import sys
import numpy as np
from lock6 import M,read,sha,keep
from paired import NAMES

FIXTURE = M/'reset_cases.npz'
ORDER = [7,2,5,0,3,6,1,4]


def extract(initial):
    records = []
    for case in NAMES.values():
        base = initial/case/'B'
        if not (base/'decisions.npz').is_file():
            continue
        d = dict(np.load(base/'decisions.npz'))
        raw = np.load(base/'raw.npz')['q']
        replay = np.load(initial/'diagnostics'/case/'B/reorder.npz')
        bad = np.flatnonzero(replay['source']!=replay['reordered'])
        rows = set(bad.tolist()) | {int(np.flatnonzero(d['stage']=='place')[-1])}
        for i in sorted(rows):
            assert d['ok'][i].all()
            obs = {k:d[k][i] for k in ('start','start_gap','grasp','local','start_j','tick','stage',
                                         'unbind','j','gap','tips')}
            records.append(dict(case=case,row=i,q=raw[int(d['tick'][i])-1440],
                                original_max_mm=replay['max_mm'][i].max(),
                                original_delta_mm=replay['delta_mm'][i],**obs))
    assert records
    np.savez_compressed(FIXTURE,**{k:np.stack([r[k] for r in records]) for k in records[0]})
    print('Extracted',len(records),'regression cases,',sha(FIXTURE))


def run(report,carry=False):
    from reorder6 import one,digest
    from motion import Kinematics
    from worlds import Pool,Snapshot
    from cloth import Grip
    from smoke import snapshot
    src = report.parent/'main'
    cfg = read(src/'config.json')
    class Legacy(Pool):
        # Used only for the diagnostic control. Keep the native EpisodeReset.
        def restore_plan(self):
            pass
    cls = Legacy if carry else Pool
    pools = {n:cls(cfg,n) for n in (1,4)}
    plans = {str(n):pool.initial_bounds[0].numpy().tolist() for n,pool in pools.items()}
    kin = Kinematics(cfg)
    fixture = dict(np.load(FIXTURE))
    for pool in pools.values():
        pool.start(snapshot(src,2130),True)
        assert pool.run.launch(1).result()['error']==0
    def execute(i,order):
        d = fixture
        g = Grip(d['start'][i],float(d['start_gap'][i]),d['grasp'][i],d['local'][i])
        obs = Snapshot(d['q'][i],g,d['start_j'][i],int(d['tick'][i]),str(d['stage'][i]))
        out = np.empty((10,5,1891,3),np.float32)
        for group in [order[:4],order[4:],[8],[9]]:
            out[group] = one(pools[len(group)],obs,kin,d,i,group)
        return out
    n = len(fixture['row'])
    before = [execute(i,list(range(8))) for i in range(n)]
    rows = []
    for i in reversed(range(n)):
        after = execute(i,ORDER)
        rows.append(dict(case=str(fixture['case'][i]),row=int(fixture['row'][i]),
                    tick=int(fixture['tick'][i]),before=digest(before[i]),after=digest(after),
                    max_mm=float(np.max(np.abs(before[i]-after))*1000),
                    original_max_mm=float(fixture['original_max_mm'][i]),
                    original_delta_mm=float(fixture['original_delta_mm'][i])))
        print('Check history',rows[-1]['case'],rows[-1]['tick'],'max mm',rows[-1]['max_mm'],flush=True)
    keep(report,dict(fixture_sha256=sha(FIXTURE),order=ORDER,tests=rows,
                     restore_plan=not carry,initial_plans=plans))
    if not carry:
        assert all(r['before']==r['after'] and r['max_mm']==0 for r in rows)


if __name__=='__main__':
    if sys.argv[1]=='--extract':
        extract(Path(sys.argv[2]))
    else:
        run(Path(sys.argv[1]),'--legacy' in sys.argv)
