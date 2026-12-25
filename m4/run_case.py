"""One clean process for each release, reset or GPU benchmark."""
import argparse
import time
from pathlib import Path
import numpy as np
from enjade.common import runtime as gpu
from simulation import initialize,reset,config,stability,stable
from geometry import load_scene
from assess import target,save,write,Region
from cloth import flags


def release(dst,job):
    on=job!="off"
    scene=reset(record=True,with_manikin=on)
    c,b=scene.cfg,scene.cfg['blanket']
    q,v=scene.history
    print(job,scene.tick,scene.check,flush=True)
    assert np.isfinite(q).all() and np.isfinite(v).all()
    m=scene.mesh
    s=q[-1]
    bed,body,_=load_scene(c)
    reg=target(c,body)
    stats=dict(tick=scene.tick,seconds=scene.tick/b["hz"],passing=scene.passed,**scene.check)
    w=c["settling"]["window"]
    records=[]
    for t in range(w,len(q)):
        p=stability(q[t-w:t+1],v[t-w:t+1])
        records.append(dict(tick=t,**p,passing=stable(p,c)))
    write(dst/(job+"_windows.csv"),records)
    stats['range_m']=[s.min(0),s.max(0)]
    stats['free_nodes']=int((flags(scene.world).numpy()[:scene.n]&1).sum())
    assert stats['free_nodes']==len(s)
    stats['distal_under_pad_top_mm']=float((c['bed']['top']-s[m['foot'],2].min())*1000)
    stats['near_under_pad_top_mm']=float((c['bed']['top']-s[m['near'],2].min())*1000)
    stats['start_clearance_m']=float(q[0,:,2].min()-max(v[:,2].max() for v in [*bed.values(),*body.values()]))
    if on:
        stats['target']=reg.result(s,m['faces'])
        stats["cranial_and_neck"]=Region(c,body['2']).result(s,m['faces'])
        stats["head"]=Region(c,body['2'],(body["2"][:,0].min(),c['face_end_x'])).result(s,m['faces'])
        stats["neck"]=Region(c,body['2'],(c['face_end_x'],body["2"][:,0].max())).result(s,m['faces'])
        central=s[m["head"]][np.abs(s[m['head'],1])<.066]
        stats["head_edge_central_xyz"]=central
        stats["end_x_m"]=s[m['foot'],0].max()
        stats["face_gap_x_m"]=float(q[:,:,0].min()-c["face_end_x"])
        stats['areas']={k:Region(c,body[k]).result(s,m['faces']) for k in ('1','10','11','12')}
        stats["grid_extent_m"]=np.ptp(m['rest'],axis=0)
        stats["initial_face_gap_x_m"]=float(m['rest'][:,0].min()-c["face_end_x"])
        stats['initial_seed']=c["seed"]
        np.savez(dst/'mesh.npz',**m)
        np.savez(dst/'S0.npz',**m,q=s,v=v[-1],tick=scene.tick,seed=c['seed'],
                 config=(dst/'config.json').read_text())
        np.savez_compressed(dst/'projection.npz',xy=reg.xy,z=reg.z,covered=reg.check(s,m['faces']))
        np.savez(dst/'support.npz',**bed,**body)
        write(dst/"material_edges.csv",[dict(index=i,**{k:int(m[k][i]) if i<len(m[k]) else ""
             for k in ("head","foot","near","far")}) for i in range(len(m["near"]))])
    np.savez(dst/(job+".npz"),q=q,v=v)
    save(dst/(job+".json"),stats)


def repeat(dst,job):
    scene=reset()
    with np.load(dst/"S0.npz") as data:
        s=data["q"]
        v0=data["v"]
    m,c=scene.mesh,scene.cfg
    near=m['near']
    reg=target(c,load_scene(c)[1])
    hz=c['blanket']['hz']
    q,v=scene.observe()
    qs=[q]
    vs=[v]
    summary=dict(trial=job,steps=hz,seconds=1.0,rebuild_steps=scene.tick,
        start_mm=float(1000*np.linalg.norm(q-s,axis=1).max()),
        start_velocity_error_mm_s=float(1000*np.linalg.norm(v-v0,axis=1).max()),
        start_coverage=reg.result(q,m['faces'])["fraction"])
    for i in range(hz):
        scene.advance()
        a,u=scene.observe()
        qs.append(a)
        vs.append(u)
    qs,vs=map(np.stack,(qs,vs))
    disp=np.linalg.norm(qs[:,near]-q[near],axis=2)*1000
    summary.update(end_coverage=reg.result(qs[-1],m["faces"])["fraction"],
        near_end_rms_mm=np.sqrt(np.mean(disp[-1]**2)),near_end_max_mm=disp[-1].max(),
        near_peak_mm=disp.max(),end_rms_mm_s=np.sqrt(np.mean(np.sum(vs[-1]**2,axis=1)))*1000,
        end_peak_mm_s=1000*np.linalg.norm(vs[-1],axis=1).max(),**stability(qs,vs))
    np.savez(dst/(job+".npz"),q=qs,v=vs)
    save(dst/(job+".json"),summary)
    print(job,summary)


def speed(dst,job):
    n=int(job[-1])
    e=initialize(batch=n)
    gpu.synchronize()
    # Warm the graph, including contact, to a fixed tick. Disjoint windows follow.
    e.advance(240)
    gpu.synchronize()
    rows=[]
    for j in range(25):
        for k in (1,25):
            gpu.synchronize()
            start=time.perf_counter()
            state=e.advance(k)
            gpu.synchronize()
            elapsed=(time.perf_counter()-start)*1000
            rows.append(dict(batch=n,repetition=j,steps=k,ms=elapsed,through_tick=e.tick))
    live=np.stack([w.positions()[:e.n] for w in e.sim.worlds])
    assert np.isfinite(live).all() and len(live)==n
    save(dst/(job+".json"),dict(batch=n,warm_steps=240,mode=e.sim.batch_execution,
         independent=e.run.independent,state=state,max_spread_m=float(np.max(np.ptp(live,axis=0)))))
    write(dst/(job+".csv"),rows)
    print(job,e.tick, [np.median([r['ms'] for r in rows if r['steps']==k]) for k in (1,25)])


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("dir",type=Path)
    ap.add_argument("job")
    a=ap.parse_args()
    work=speed if a.job.startswith("speed") else (repeat if a.job.startswith("reset") else release)
    work(a.dir,a.job)
