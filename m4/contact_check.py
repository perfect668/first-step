"""Check the actual geometry independently, without feeding anything back to EnJade."""
import ctypes as ct
from pathlib import Path
import subprocess,sys,tempfile,json
import numpy as np
from scipy.spatial import ConvexHull
from assess import write,save,roof,envelope


def measure(out,fun):
    c=json.loads((out/"config.json").read_text())
    b=c['blanket']
    q=np.ascontiguousarray(np.load(out/'on.npz')['q'],np.float32)
    y=np.load(out/'off.npz')['q']
    assert np.array_equal(q[0],y[0])
    raw=np.load(out/'support.npz')
    f=np.ascontiguousarray(np.load(out/'mesh.npz')['faces'],np.int32)
    static={}
    parts={}
    for name in raw:
        p=raw[name]
        eq=np.ascontiguousarray(ConvexHull(p).equations,np.float64)
        bounds=np.ascontiguousarray([p.min(0),p.max(0)],np.float64)
        vals=np.empty((len(q),4),np.float64)
        fun(len(q),q.shape[1],len(f),len(eq),*[a.ctypes.data for a in (q,f,eq,bounds,vals)])
        key="body" if name.isdigit() else ("rail" if "armrest" in name else name)
        parts.setdefault(key,[]).append(name)
        static[name]=vals
    np.savez_compressed(out/'depth_by_part.npz',**static)
    report={}
    rows=[dict(tick=i) for i in range(len(q))]
    for k,names in parts.items():
        st=np.stack([static[n] for n in names],axis=1)
        chosen=st[:,:,0].argmin(axis=1)
        gap=st[np.arange(len(q)),chosen,0]
        j=int(gap.argmin())
        row=st[j,chosen[j]]
        for t,r in enumerate(rows):
            r.update({k+"_min_mm":round(float(gap[t]),6),k+"_part":names[chosen[t]] if gap[t]<3.2 else "",
                      k+"_inside":int(st[t,:,2].sum()),k+"_within2":int(st[t,:,3].sum())})
        report[k]=dict(min_plane_gap_mm=gap[j] if gap[j]<3.2 else None,
           deepest_mid_surface_mm=max(0,-gap[j]),max_2mm_proxy_overlap_mm=max(0,2-gap[j]),
           inside_frames=int((st[:,:,2].sum(1)>0).sum()),thickness_frames=int((st[:,:,3].sum(1)>0).sum()),
           closest_tick=j if gap[j]<3.2 else None,part=names[chosen[j]] if gap[j]<3.2 else None,
           face=int(row[1]),end_gap_mm=gap[-1] if gap[-1]<3.2 else None)
    save(out/"contact.json",report)
    write(out/"contact.csv",rows)
    readings=[]
    for name,x,pos in [("knee",.245,-.106),("calf",.416,-.106)]:
        point=np.array([[x,pos]])
        z=max(d[0] for n in parts["body"] if np.isfinite((d:=envelope(raw[n],point))[0]))
        z1,z0=[roof(a[-1],f,point)[0] for a in (q,y)]
        readings.append(dict(location=name,x=x,y=pos,body_z_m=z,on_z_m=z1,off_z_m=z0,
                delta_mm=1000*(z1-z0),on_above_mm=1000*(z1-z)))
    write(out/"heights.csv",readings)
    print(report,readings,flush=True)


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as d:
        lib=Path(d)/"depth.so"
        subprocess.run(["g++","-shared","-std=c++17","-O3","-fPIC","-fopenmp",str(Path(__file__).with_name("depth.cc")),"-o",lib],check=True)
        fun=ct.CDLL(str(lib)).depth
        fun.argtypes=[ct.c_int]*4+[ct.c_void_p]*5
        fun.restype=None
        measure(Path(sys.argv[1]),fun)
