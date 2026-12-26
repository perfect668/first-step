"""Post-hoc cross-batch replay of the saved FK commands. No new controller actions."""
from pathlib import Path
import sys
import hashlib
import numpy as np
from cloth import Grip
from motion import Command,Kinematics
from lock6 import read,keep
from paired import NAMES
from worlds import Snapshot,Pool
from cost6 import contributions,combine,local_strain,incident,Metrics


def one(pool,obs,kin,d,row,members):
    pool.start(obs)
    prev = [Command(obs.j,obs.grip.width,obs.grip.T,obs.grip.T)]*len(members)
    out = np.full((len(members),5,1891,3),np.nan,np.float32)
    for h in range(5):
        series = {}
        for lane,i in enumerate(members):
            if 'ok' in d and not d['ok'][row,i,h]:
                continue
            if d['unbind'][row,i,h]:
                pool.release(lane)
            cmd = kin.fk(d['j'][row,i,h],d['gap'][row,i,h])
            np.testing.assert_array_equal(cmd.tip,d['tips'][row,i,h])
            series[lane] = list(kin.ticks(prev[lane],cmd))
            prev[lane] = cmd
        if not series:
            break
        steps = 1 if len(series)==len(members) else [int(l in series) for l in range(len(members))]
        for t in range(5):
            for lane,seq in series.items():
                pool.drive(lane,seq[t].tip,seq[t].gap)
            pool.run.launch(steps)
            if h==0 and members==[9]:
                pool.read()
        status = pool.run.result()
        xyz = pool.read()
        for lane in series:
            current = status.get('worlds',[status])[lane]
            assert current['error']==0 and current['completed']==5*(h+1)
            out[lane,h] = xyz[lane]
    return out


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def check(src,dest):
    if not (src/'decisions.npz').is_file():
        return
    dest.mkdir(parents=True,exist_ok=True)
    cfg = read(src/'config.json')
    d = dict(np.load(src/'decisions.npz'))
    raw = np.load(src/'raw.npz')['q']
    original = np.load(src/'predicted_q.npy',mmap_mode='r')
    model = read(src/'planner.json')
    params = model['params']
    n,k = d['weight'].shape
    assert k==8 and not (d['ok'][:,:,1:] & ~d['ok'][:,:,:-1]).any()
    pools = {size:Pool(cfg,size) for size in (1,4)}
    kin = Kinematics(cfg)
    def state(i):
        grip = Grip(d['start'][i],float(d['start_gap'][i]),d['grasp'][i],d['local'][i])
        t = int(d['tick'][i])
        return Snapshot(raw[t-1440],grip,d['start_j'][i],t,d['stage'][i])
    for pool in pools.values():
        pool.start(state(0),True)
        assert pool.run.launch(1).result()['error']==0
    order = [7,2,5,0,3,6,1,4]
    groups = [order[:4],order[4:],[8],[9]]
    rows = []
    mesh = pools[1].env.mesh
    scoring = Metrics(cfg,mesh,raw[0])
    checker = None
    for t in range(n):
        obs = state(t)
        q = np.empty_like(original[t])
        for group in groups:
            q[group] = one(pools[len(group)],obs,kin,d,t,group)
        mask = d['ok'][t]
        np.testing.assert_array_equal(np.isfinite(q).all(axis=(2,3)), mask)
        peak = np.where(mask,np.abs(q-original[t]).max(axis=(2,3))*1000,0)
        record = dict(tick=obs.tick,source=digest(original[t]),reordered=digest(q),max_mm=peak)
        # Repeat projection, local stretch, endpoint CAD and weight evaluation from scratch.
        r = {key:d[key][t].copy() for key in ('error','covered','lost','applied','drift','ok','peak')}
        if mask.any():
            from audit import Checker,forward
            import os
            if checker is None:
                checker = Checker(Path(os.environ['M5_LIB'])/'intersect.so',cfg,kin)
            flat = q[mask]
            tr = forward(kin,d['j'][t][mask],d['gap'][t][mask])
            hits = np.zeros_like(mask)
            hits[mask] = (checker.audit(tr,flat,mesh['faces'])>=0).any(-1)
            complete = mask[:k].all(-1)
            r['error'][:k] = np.where(hits[:k].any(1),5,np.where(complete,0,r['error'][:k]))
            r['covered'][mask] = scoring.count(flat)
            r['lost'][mask] = scoring.lost(flat)
            r['peak'][mask] = local_strain(flat,incident(mesh,obs.grip.ids)).max(1)
        _,cost = contributions(r,params,scoring.denom,d['stage'][t] in ('to_knee','turn','place'))
        w,mix,reason = combine(cost[:k],r['applied'][:k],params)
        if not peak.any():
            for name in ('covered','lost','peak'):
                np.testing.assert_array_equal(r[name],d[name][t])
            np.testing.assert_array_equal(r['error'][:k],d['error'][t,:k])
            np.testing.assert_array_equal(cost[:k],d['cost'][t,:k])
            np.testing.assert_array_equal(w,d['weight'][t])
        record.update(cost=cost[:k],weight=w,mix=mix[0],valid=r['error'][:k]==0,
                      weight_max_change=float(np.max(abs(w-d['weight'][t]))),
                      delta_mm=float(np.linalg.norm(mix[0]-d['weighted'][t,0])*1000))
        rows.append(record)
        if t%25==0 or t==n-1:
            print(src.parent.name,'replay',t+1,n,'mismatched',sum(x['source']!=x['reordered'] for x in rows),
                  'max mm',max(float(x['max_mm'].max()) for x in rows),flush=True)
    if checker is not None:
        checker.close()
    arr = {key:np.stack([r[key] for r in rows]) for key in rows[0]}
    np.savez_compressed(dest/'reorder.npz',**arr)
    keep(dest/'reorder.json',dict(order=order,rounds=n,warm_tick=int(d['tick'][0]),
         identical=int(np.count_nonzero(arr['source']==arr['reordered'])),max_mm=float(arr['max_mm'].max()),
         changed_validity=int(np.count_nonzero(arr['valid']!=(d['error'][:,:k]==0))),
         weight_max_change=float(arr['weight_max_change'].max()),change_peak_mm=float(arr['delta_mm'].max())))


if __name__=='__main__':
    root = Path(sys.argv[1])
    assert all('result' in x for x in read(root/'runs.json')) and len(read(root/'runs.json'))==10
    for case in NAMES.values():
        if len(sys.argv)>2 and case not in sys.argv[2:]:
            continue
        check(root/case/'B',root/'diagnostics'/case/'B')
