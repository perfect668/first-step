"""Offline audit (Python+NumPy); --raw also checks full trajectories and assets."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

here=Path(__file__).resolve().parent


def close(a,b,atol=1e-6):
    np.testing.assert_allclose(a,b,rtol=1e-6,atol=atol)


def load(p):
    return json.loads(p.read_text(encoding='utf-8'))


def rows(p):
    with p.open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda:f.read(2**20),b""):
            h.update(data)
    return h.hexdigest()


def verify(p,raw=None):
    c=load(p/"config.json")
    for n,h in load(p/"inputs.json").items():
        assert digest(here.parent/n)==h,n
    assert c==load(here/"config.json")
    b=c['blanket']
    n=np.prod(b["count"])
    s=np.load(p/"S0.npz",allow_pickle=False)
    assert json.loads(str(s["config"]))==c
    assert s["seed"]==c["seed"] and len(s["pinned"])==0
    assert s["tick"]==c["settling"]["timeout"]==1440
    assert len(s["q"])==n==1891 and s["faces"].shape==(3600,3)
    close(np.ptp(s['rest'],axis=0),[1.8,.9,0])
    close(s["rest"].mean(axis=0,dtype=float),b["center"])
    assert np.isfinite(s['q']).all() and np.isfinite(s['v']).all()
    assert np.array_equal(s['near'],np.arange(0,n,b['count'][1]))
    on=load(p/'on.json')
    assert on['passing'] and on['free_nodes']==n and on['start_clearance_m']>0
    assert on["face_gap_x_m"]>0 and on["head"]["covered"]==0
    close((c["bed"]["top"]-s["q"][s["foot"],2].min())*1000,on["distal_under_pad_top_mm"],.0001)
    old=load(p/'legacy/legacy.json')
    assert old["steps"]>=1 and old["final_z_m"]<old["initial_z_m"]
    probes=load(p/'probe.json')
    assert probes[0]["z_min"]>0 and probes[1]["z_max"]<-.15
    # Rasterize by the saved material triangles at each stored vertical test ray.
    xyz=np.load(p/"projection.npz")
    uv=xyz["xy"]
    low,high=uv.min(0),uv.max(0)
    hit=np.zeros(len(uv),bool)
    for a,d,e in s["q"][s['faces']].astype(float):
        tri=np.array([a[:2],d[:2],e[:2]])
        if (tri.max(0)<low).any() or (tri.min(0)>high).any():
            continue
        u,v=d-a,e-a
        m=np.array([u[:2],v[:2]])
        if abs(np.linalg.det(m))<1.e-12:
            continue
        w=(uv-a[:2])@np.linalg.inv(m)
        hit|=(w.min(1)>=-1e-9)&(w.sum(1)<=1+1e-9)&(a[2]+w@np.array([u[2],v[2]])>=xyz['z'])
    assert np.array_equal(hit,xyz['covered']) and int(hit.sum())==on['target']['covered']
    close(hit.mean(),on["target"]["fraction"])
    reach=load(p/'reach.json')
    lim=np.array(reach['limits_rad'])
    assert len(reach["valid"])>0 and min(reach['park'].values())>0
    for r in reach['valid']:
        idx=r['vertex']
        assert idx in s["near"]
        close(r["xyz"],s['q'][idx])
        T=np.array(r['target'])
        close(T[:3,3],s['q'][idx]+[0,0,c['h1']['pregrasp_above']])
        close(T,r["fk"])
        assert np.all((lim[:,0]<r["q"])&(r["q"]<lim[:,1]))
        assert min(r[k+'_mm'] for k in ("rail","pad","bed_cad","body","cloth"))>2
    for name in ("on","off"):
        states=rows(p/(name+"_windows.csv"))
        assert len(states)==1440-c['settling']['window']+1
        end=load(p/(name+'.json'))
        for k in ['rms_mm_s','max_extent_mm','rms_extent_mm']:
            close(float(states[-1][k]),end[k])
    contact=rows(p/'contact.csv')
    assert len(contact)==1441
    for k,r in load(p/'contact.json').items():
        assert sum(int(x[k+'_inside'])>0 for x in contact)==r["inside_frames"]
        assert sum(int(x[k+'_within2'])>0 for x in contact)==r["thickness_frames"]
        if r["min_plane_gap_mm"] is not None:
            close(min(float(x[k+"_min_mm"]) for x in contact),r["min_plane_gap_mm"])
    resets=rows(p/"resets.csv")
    assert len(resets)==3
    for r in resets:
        assert int(r["steps"])>=b["hz"] and float(r["start_mm"])<.1
        close(float(r["start_coverage"]),hit.mean())
    for r in rows(p/"timing.csv"):
        worlds=int(r['worlds'])
        j='speed'+str(worlds)
        info=load(p/(j+'.json'))
        if worlds>1:
            assert info["independent"] and len(info["state"]["worlds"])==worlds
            assert all(a["completed"]==890 and a["error"]==0 for a in info["state"]["worlds"])
        ts=[float(k['ms']) for k in rows(p/(j+'.csv')) if k["steps"]==r["steps"]]
        assert len(ts)==25 and min(ts)>0
        close(np.percentile(ts,[50,95]),[float(r['median_ms']),float(r['p95_ms'])])
    for key in ("support","settle"):
        v=load(p/"media"/(key+".json"))
        ticks=[t for t in v['ticks'] if t is not None]
        assert min(ticks)==0 and max(ticks)==1440 and np.min(np.diff(ticks))>=0
        assert len(v['ticks'])==int(v['nb_frames']) and v["codec_name"]=="h264"
    if raw is not None:
        for line in (p/"raw.sha256").read_text().splitlines():
            h,n=line.split("  ")
            assert digest(raw/n)==h,n
        for n,h in load(p/"assets.json").items():
            assert digest(Path(c['care_root'])/n)==h,n
        from assess import target,roof
        from simulation import stability
        support=np.load(raw/"support.npz")
        reg=target(c,support)
        close(reg.xy,uv)
        close(reg.z,xyz["z"])
        for name in ('on','off'):
            z=np.load(raw/(name+'.npz'))
            q,v=z['q'],z['v']
            assert np.isfinite(q).all() and np.isfinite(v).all()
            close(q[0],s['rest'])
            if name=='on':
                close(q[-1],s["q"])
                close(v[-1],s["v"])
            w=c['settling']['window']+1
            for k,val in stability(q[-w:],v[-w:]).items():
                close(val,load(p/(name+'.json'))[k])
            for row in rows(p/"heights.csv"):
                u=roof(q[-1],s['faces'],np.array([[float(row["x"]),float(row["y"])]]))
                close(float(row[name+'_z_m']),u[0])
        for r in resets:
            f=np.load(raw/(r["trial"]+".npz"))
            q,v=f['q'],f['v']
            assert len(q)==121
            close(np.linalg.norm(q[0]-s['q'],axis=1).max()*1000,float(r['start_mm']))
            close(np.linalg.norm(v[0]-s['v'],axis=1).max()*1000,float(r['start_velocity_error_mm_s']))
            close(1000*np.linalg.norm(q[:,s['near']]-q[0,s['near']],axis=2).max(),float(r['near_peak_mm']))
            close(reg.check(q[-1],s['faces']).mean(),float(r["end_coverage"]))
            close(np.sqrt(np.mean(np.sum(v[-1]**2,axis=1)))*1000,float(r['end_rms_mm_s']))
    print("Verified",len(hit),"rays,",len(reach["valid"]),"pregrasp positions, 3 resets, 2 videos. Raw",raw is not None)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("evidence",nargs="?",type=Path,default=here/"evidence")
    ap.add_argument("--raw",type=Path)
    args=ap.parse_args()
    verify(args.evidence,args.raw)
