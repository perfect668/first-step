"""Recompute acceptance on the light bundle. Add --raw on the server for dense arrays."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from score import measure, pairs, self_test, motion_window, settled

BASE=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def rows(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def require(test, msg):
    if not test:
        raise ValueError(msg)


def close(x,y,atol=1.e-8):
    np.testing.assert_allclose(x,y,rtol=0,atol=atol)


def column(table,*fields):
    return np.asarray([[float(row[k]) for k in fields] for row in table])


def full_check(case, raw, data, report, cfg, scene, ids, mirror, pair):
    q,v,T=raw["q"],raw["v"],raw["T"]
    n=len(data)
    require(q.shape==v.shape==(n,484,3) and np.isfinite(q).all() and np.isfinite(v).all(), "cloth")
    require(raw["phase"].tolist()==[r["phase"] for r in data],"phase")
    close(raw["joint"],column(data,*[f"q{i}" for i in range(1,8)]))
    close(T[:,:3,3],column(data,"tip_x_m","tip_y_m","tip_z_m"))
    close(T[:,:3,:3],column(data,*[f"r{i}{j}" for i,j in np.ndindex(3,3)]).reshape(-1,3,3))
    close(raw["gap_m"], column(data,"gap_m")[:,0])
    for i,k in [(0,"A"),(483,"B")]:
        close(q[:,i],column(data,*[f"{k}_{j}_m" for j in "xyz"]),1.e-7)
    expected=measure(q,pair)
    close(np.stack(expected,axis=1),column(data,"corner_cm","cloth_cm2"))
    ev=report["events"]
    first,last=ev["grasp"]["tick"],ev["pre_release"]["tick"]
    mask=np.zeros(raw["bound"].shape,dtype=bool)
    mask[first:last+1,ids]=True
    np.testing.assert_array_equal(mask,raw["bound"])
    local=(q[first]-T[first,:3,3])@T[first,:3,:3]
    box=np.array(scene["box_half_extent_m"])
    actual=np.flatnonzero((np.abs(local)<=box).all(1))
    np.testing.assert_array_equal(actual,ids)
    close(local[ids],ev["grasp"]["local_m"])
    grip=T[first:last+1]
    target=local[ids]@grip[:,:3,:3].transpose(0,2,1)+grip[:,None,:3,3]
    close(q[first:last+1,ids],target,1.e-6)
    s=cfg["settle"]
    for row in rows(case/"windows.csv"):
        tick=int(row["tick"])
        sl=slice(tick-scene["substeps"]*s["window_controls"],tick+1)
        stats=motion_window(q[sl],v[sl])
        for key,num in stats.items():
            close(num,float(row[key]))
    return q[-1]


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("folder",nargs="?",type=Path,default=BASE/"evidence")
    ap.add_argument("--raw",action="store_true")
    args=ap.parse_args()
    root=args.folder
    cfg,scene,lim=[read(root/f"{n}.json") for n in ["config","scene","limits"]]
    for entry in (root/"inputs.sha256").read_text().splitlines():
        digest,name=entry.split()
        p=BASE/name
        if name.startswith("../m1") and not p.exists() and not args.raw:
            continue
        require(sha256(p.read_bytes()).hexdigest()==digest,name)
    for n in ("config","scene"):
        original=(BASE if n=="config" else BASE.parent/"m1")/(n+".json")
        if original.exists():
            require(read(original)==read(root/(n+".json")),n)
    hz,sub=scene["physics_hz"],scene["substeps"]
    require((hz,sub)==(120,5) and scene["n"]==22 and cfg["corner_limit_cm"]==2,"task constants")
    j,i=np.indices((22,22))
    rest=np.stack((.24+i*.3/21,-.39+j*.3/21,.001+0*i),axis=-1).reshape(-1,3).astype("f")
    mirror=((21-i)*22+(21-j)).ravel()
    pair=pairs(mirror)
    test=self_test(rest,mirror)
    recorded=read(root/"score_test.json")
    for field in ("flat","ideal"):
        close(test[field],recorded[field])
    require(recorded["passed"] and recorded["pairs"]==231 and recorded["crease"]==22,"fixture")
    if args.raw:
        mesh=np.load(root/"mesh.npz")
        close(mesh["rest"],rest)
        np.testing.assert_array_equal(mesh["mirror"],mirror)
        require(mesh["faces"].shape==(882,3),"triangles")
    cases=rows(root/"results.csv")
    require([r["case"] for r in cases]==[c[0] for c in cfg["cases"]] and len(cases)==5,"five cases")
    pairs_csv=rows(root/"pairs.csv") if (root/"pairs.csv").exists() else []
    replay=read(root/"recheck.json")
    require([x["case"] for x in replay]==[r["case"] for r in cases],"recheck order")
    count=0
    for (name,dx,angle),summary,rerun in zip(cfg["cases"],cases,replay,strict=True):
        case=root/name
        rep=read(case/"result.json")
        require(rep["success"]==(summary["success"]=="True") and
                (rep["case"],rep["shift_x_m"],rep["angle_deg"])==(name,dx,angle),"result")
        ev=rep["events"]
        if "settled" not in ev:
            require(not rep["success"] and rep["failure"] and rep["final_cm"] is None
                    and not summary["final_cm"],"failure without score")
            print(name,"recorded failure",rep["failure"])
            continue
        data=rows(case/"physics.csv")
        commands=rows(case/"actions.csv")
        require(len(commands)==rep["controls"]==int(summary["controls"]) and
                len(data)==rep["ticks"]+1==sub*len(commands)+1,"clock")
        require(data[::sub]==rows(case/"states.csv"),"control readback")
        require(rep["status"]["error"]==0 and rep["status"]["completed"]==len(data)-1,"solver")
        close(column(data,"tick")[:,0],np.arange(len(data)))
        close(column(data,"time_s")[:,0],np.arange(len(data))/hz)
        joints=column(data,*[f"q{i}" for i in range(1,8)])
        require((joints>=lim["lower"]).all() and (joints<=lim["upper"]).all(),"joint limits")
        rate=abs(np.diff(joints,axis=0))*hz/lim["speed"]
        require(rate.max()<=1 and rep["max_fk_error"]<=1.e-7 and rep["max_pin_error_mm"]<.01,"arm")
        close(rate.max(),rep["max_speed_ratio"])
        gap=column(data,"gap_m")[:,0]
        require(abs(np.diff(gap)).max()*hz/2<=lim["slider_speed"],"jaw speed")
        close(gap[[0,-1]],scene["jaw_open_m"])
        tip=column(data,"tip_x_m","tip_y_m","tip_z_m")
        close(np.diff(tip[::sub],axis=0),column(commands,"dx","dy","dz"),2.e-8)
        close(gap[sub::sub],column(commands,"gap_m")[:,0])
        yaw=np.unwrap(column(data,"yaw_rad")[:,0])
        close(np.diff(yaw[::sub]),column(commands,"dyaw")[:,0],2.e-8)
        a=column(data,"A_x_m","A_y_m","A_z_m")
        b=column(data,"B_x_m","B_y_m","B_z_m")
        th=np.deg2rad(angle)
        r=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]])
        init=(rest[[0,-1],:2]-[.39,-.24])@r.T+[.39+dx,-.24]
        close(np.stack([a[0,:2],b[0,:2]]),init,1.e-7)
        close(np.linalg.norm(a[:,:2]-b[:,:2],axis=1)*100,column(data,"corner_cm")[:,0],1.e-5)
        ids=ev["grasp"]["ids"]
        require(0 in ids and 483 not in ids and ids==rep["captured"] and rep["kept"],"grasp")
        close(np.array(ev["grasp"]["local_m"])[0],[-.3/21,0,0],1.e-6)
        first,last=ev["grasp"]["tick"],ev["pre_release"]["tick"]
        require(0<first<last<ev["post_release"]["tick"]==last+1 and
                last+1<ev["fully_open"]["tick"]<ev["withdrawn"]["tick"]<len(data)-1,"events")
        close(gap[first:last+1],scene["jaw_closed_m"])
        bound=np.zeros(len(data))
        bound[first:last+1]=len(ids)
        close(column(data,"count")[:,0],bound)
        require([x["event"] for x in commands if x["event"]]==["bind","release"],"commands")
        for key in ("pre_release","post_release","fully_open","withdrawn","settled"):
            e=ev[key]
            t=e["tick"]
            close([e["A_m"],e["B_m"]],[a[t],b[t]],1.e-7)
            close(e["corner_cm"],float(data[t]["corner_cm"]))
            close(e["cloth_cm2"],float(data[t]["cloth_cm2"]))
        windows=rows(case/"windows.csv")
        s=cfg["settle"]
        for k,win in enumerate(windows,s["window_controls"]):
            require(int(win["tick"])==ev["withdrawn"]["tick"]+k*sub,"wait clock")
            ok=k>=s["min_wait_controls"] and settled({v:float(win[v]) for v in s["limits"]},s["limits"])
            require(ok==(win["passed"]=="True") and ok==(win is windows[-1]),"first stable window")
        require(int(windows[-1]["tick"])==rep["ticks"] and len(commands)<=cfg["episode_cap_controls"]
            and int(windows[-1]["wait_controls"])<=s["max_wait_controls"],"timeout")
        cloud=np.zeros((484,3))
        p=[x for x in pairs_csv if x["case"]==name]
        np.testing.assert_array_equal(column(p,"vertex","mirror"),np.stack(pair,axis=1))
        for label,ix in zip(["moving","receiving"],pair):
            cloud[ix]=column(p,*[f"{label}_{axis}_mm" for axis in "xyz"])*.001
        value=measure(cloud,pair)
        close(value,[rep["final_cm"],rep["cloth_cm2"]])
        close(value,[float(summary["final_cm"]),float(summary["cloth_cm2"])])
        close(float(summary["pre_cm"]),ev["pre_release"]["corner_cm"])
        require(rep["success"]==(rep["final_cm"]<=cfg["corner_limit_cm"]),"acceptance")
        if args.raw:
            with np.load(case/"trajectory.npz") as z:
                final=full_check(case,z,data,rep,cfg,scene,ids,mirror,pair)
                close(final[np.r_[*pair]],cloud[np.r_[*pair]])
        require(rerun["exact"] and rerun["compared_frames"]==len(data),"forward replay")
        passive=rows(case/"passive.csv")
        require(len(passive)==241,"passive check length")
        close(float(passive[0]["corner_cm"]),rep["final_cm"])
        close(max(float(x["corner_cm"]) for x in passive),rerun["max_corner_cm"])
        if (case/"movie.json").exists():
            m=read(case/"movie.json")
            require(m["ticks"]==list(range(0,len(data),sub)) and
                int(m["output"]["nb_frames"])==len(m["ticks"])+m["opening_extra"]+m["closing_extra"],"movie")
        count+=int(rep["success"])
        print(name,len(data),"frames",np.round(value,6).tolist(),"verified")
    print(f"Audit passed. Task successes {count}/{len(cases)}. Raw arrays included: {args.raw}")


if __name__=="__main__":
    main()
