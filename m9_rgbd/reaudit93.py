"""Re-evaluate complete recordings in private temporary folders, never in place.

The online M5 check already used all raw velocities. The archive stores raw
positions at 120 Hz, velocities at 24 Hz and the M5 window statistics at 120 Hz.
Reconstruct those tests from the stored sufficient statistics, without filling
in missing velocities. Re-run the unmodified remaining checks on stored states.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from contextlib import redirect_stdout
import argparse,io,os,shutil,time
import numpy as np
from common9 import Z,read,dump,load,sha,table,digest
from queue9 import atomic,lock
import checks
from simulation import stable
from clock7 import unpack
from optics7 import cameras,settings
from rig93 import CHANNELS
from evaluate93 import GROUPS
from features7 import observe,Policy
from common9 import POLICY

def windows(out,d,c,states):
    w=load(out/'windows.npz')
    init=load(out/'settling0.npz')
    recorded=load(out/'frames.npz')
    for name,rec in states.items():
        t=rec['tick']
        n=c['settling']['window']
        ticks=w[name+'_tick']
        np.testing.assert_array_equal(ticks,np.arange(t-n,t+1))
        if t==1440:
            q,v=init['q'],init['v']
            np.testing.assert_array_equal(q[-1],recorded['q'][0])
            np.testing.assert_array_equal(v[-1],recorded['v'][0])
            sub=np.arange(n+1)
        else:
            assert name in ('S1','S2') and rec['wait_ticks']==1440
            ix=ticks-1440
            q=d['q'][ix]
            assert not d['count'][ix].any() and (d['phase'][ix[1:]]=='settle_'+name).all()
            sub=np.flatnonzero(ix%5==0)
            v=recorded['v'][ix[sub]//5]
        spans=np.linalg.norm(np.ptp(q,axis=0),axis=1)*1000
        np.testing.assert_array_equal(spans,w[name+'_extent'])
        s=np.linalg.norm(v,axis=-1)*1000
        np.testing.assert_allclose(np.mean(s**2,axis=1,dtype=np.float64),w[name+'_v2'][sub],rtol=1e-7,atol=1e-7)
        np.testing.assert_allclose(s.max(1),w[name+'_vmax'][sub],rtol=1e-7,atol=1e-7)
        calc=dict(rms_mm_s=np.sqrt(w[name+'_v2'].mean()),max_mm_s=w[name+'_vmax'].max(),
            rms_extent_mm=np.sqrt(np.mean(spans**2)),max_extent_mm=spans.max())
        for k,x in calc.items():np.testing.assert_allclose(rec['window'][k],x,rtol=1e-6,atol=5e-5)
        assert bool(stable(calc,c))==rec['stable']

def kinematics_and_actions(p):
    a=load(p/'estimate.npz')
    c=cameras(settings(),read(p/'config.json'),a['j'],a['gap'])
    camera=read(p/'camera.json')
    log=read(p/'acquire.json')['render']
    assert len(log)==len(a['tick'])
    worst=[]
    for key in CHANNELS:
        T=np.asarray([r['T'][key] for r in log])
        np.testing.assert_array_equal(c[key+'_K'],camera['native'][key])
        diff=float(np.max(abs(T-c[key+'_T_bed_optical'])))
        assert diff<2.e-12
        worst.append(diff)
    timings=read(p/'timing.json')
    if not timings:
        assert not (p/'network.npz').exists()
        return len(log),0,max(worst)
    net=load(p/'network.npz')
    policy=Policy(POLICY)
    assert len(net['tick'])==len(timings)
    for k,t in enumerate(net['tick']):
        j=int(a['tick'].searchsorted(t))
        assert a['tick'][j]==t==timings[k]['tick']
        u=a['used'][j]
        assert digest(u)==net['observation'][k]
        q=observe(u,a['tip'][j],float(a['gap'][j]),str(net['phase'][k]),int(net['cursor'][k]),net['anchor'][k])
        np.testing.assert_array_equal(q,net['obs'][k])
        predicted=policy(q)
        np.testing.assert_array_equal(predicted,net['action'][k])
        if np.isfinite(net['issued'][k]).all():np.testing.assert_array_equal(predicted,net['issued'][k])
        else:assert 'error' in timings[k]
    return len(log),len(timings),max(worst)

def one(p):
    out=p.parents[2]/'reaudit'/p.parent.name/(p.name+'.json')
    if p.parent.name=='tr00':out=Z/'dev/gpilot/audit'/(p.name+'_recheck.json')
    # For formal runs p.parents[2] is Z.
    assert out.is_relative_to(Z)
    start=time.monotonic()
    with lock(out.with_suffix('.lock')):
        if out.exists():
            r=read(out)
            assert r['input']==sha(p/'complete.json') and r['source']==sha(__file__)
            return r
        n,actions,delta=kinematics_and_actions(p)
        mot=load(p/'motion.npz')
        q=unpack(p/'q120.zst')
        np.testing.assert_array_equal(q[::5],load(p/'frames.npz')['q'])
        with TemporaryDirectory(dir=Z/'tmp',prefix='audit_') as dir_:
            x=Path(dir_)/p.name
            x.mkdir()
            for f in ('config.json','events.json','mesh.npz','states.json','windows.npz','settling0.npz','frames.npz'):
                shutil.copyfile(p/f,x/f)
            np.savez(x/'raw.npz',q=q,**mot)
            with patch.object(checks,'windows',windows), redirect_stdout(io.StringIO()):
                result=checks.check(x,Path(os.environ['M5_LIB']))
            original=read(p/'complete.json')['result']
            assert result==original
            for f in ('scores.json','support.json','strain.json','audit.json','result.json'):
                assert read(p/f)==read(x/f),f
            for f in ('intersections.npz','coverage.npz','support_checks.npz','strain.npz','masks.npz'):
                stored,recreated=load(p/f),load(x/f)
                assert stored.keys()==recreated.keys()
                for tag in stored:np.testing.assert_array_equal(stored[tag],recreated[tag],err_msg=f+' '+tag)
        r=dict(key=p.parent.name,group=p.name,frames120=len(q),observations=n,actions=actions,
            pose_max=delta,source=sha(__file__),input=sha(p/'complete.json'),seconds=time.monotonic()-start,
            matched=True,passed=original['passed'])
        atomic(out,r)
        return r
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--dev',action='store_true')
    a.add_argument('--ready',action='store_true')
    a.add_argument('-j',type=int,default=2)
    v=a.parse_args()
    paths=([Z/'dev/gpilot/tr00'/g for g in GROUPS] if v.dev else
        [Z/'formal'/s['id']/g for s in read(Z/'placements.json')['rows'] for g in GROUPS])
    if v.ready:paths=[p for p in paths if (p/'complete.json').exists()]
    results=[]
    with ProcessPoolExecutor(v.j) as pool:
        for r in pool.map(one,paths):
            results.append(r)
            print('CHECKED',r['key'],r['group'],r['frames120'],r['actions'],round(r['seconds'],2),flush=True)
    if not v.dev and not v.ready:
        assert len(results)==80
        table(Z/'summary/reaudit.csv',results)
