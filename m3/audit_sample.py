"""Independent arithmetic check of the supplied per-candidate records. Uses only NumPy."""
import argparse
import json
from pathlib import Path
import numpy as np


def check(path,cfg,cap):
    with np.load(path,allow_pickle=False) as d:
        assert d["delta"].shape==(32,5,3)
        u=d["nominal"]+d["noise"]
        assert not np.any(d["noise"][:,~d["mask"]])
        u/=np.maximum(1.,np.linalg.norm(u,axis=2,keepdims=True)/cap)
        np.testing.assert_allclose(u,d["delta"],atol=1.e-12)
        org=d["source_tip"] if "source_tip" in d else d["pose"]
        pos=org[:3,3]+np.cumsum(u,axis=1)
        parts=np.zeros((32,5,6))
        ab=d["ab"]
        expected_z=org[2,3]+np.cumsum(d["nominal"][:,2])
        for i in range(32):
            for j in range(5):
                a,b=ab[i,j]
                x=pos[i,j]
                parts[i,j,0]=np.hypot(a[0]-b[0],a[1]-b[1])
                parts[i,j,1]=50*max(0.,.005-x[2])**2
                for p,lo,hi in zip(x,cfg["workspace_min_m"],cfg["workspace_max_m"]):
                    parts[i,j,2]+=20*max(0.,lo+.02-p,p-hi+.02)**2
                parts[i,j,3]=10*sum(v**2 for v in u[i,j])
                parts[i,j,4]=2*(x[2]-expected_z[j])**2
            parts[i,4,5]=parts[i,4,0]
        np.testing.assert_allclose(parts,d["terms"],rtol=0,atol=1.e-10)
        total=parts.sum((1,2))
        assert np.isfinite(total).all()
        weight=np.exp((total.min()-total)/.08)
        weight/=weight.sum()
        first=sum(w*x[0] for w,x in zip(weight,u))
        np.testing.assert_allclose(weight,d["weight"],atol=1.e-12)
        np.testing.assert_allclose(first,d["mixed"][0],atol=1.e-12)
        np.testing.assert_allclose(first,d["sent"],atol=1.e-12)
        return f"{path.parent.parent.parent.name}/{path.name} 32 candidates OK, first action (mm) {np.round(first*1000,6)}"


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",nargs="?",type=Path,default=Path(__file__).parent/"evidence")
    root=parser.parse_args().root
    cfg=json.loads((root/"config.json").read_text())
    for f in [root/"tests/sample.npz",*sorted(root.glob("*/standard/mppi/step*.npz"))]:
        print(check(f,cfg,.016))
