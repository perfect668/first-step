"""Read-only CAD mesh adapters. GLB Y-up to XYY Z-up. All rigid poses are in metres."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation
from h1 import H1,tf,origin,vec
from replay import paint


def glb(path):
    raw=path.read_bytes()
    def n(i):
        return int.from_bytes(raw[i:i+4],"little")
    assert raw[:4]==b"glTF" and n(4)==2 and n(8)==len(raw)
    g=json.loads(raw[20:20+n(12)])
    assert len(g["nodes"])==1 and not set(g["nodes"][0]).intersection({"matrix","rotation","translation","scale"})
    def acc(i):
        a=g["accessors"][i]
        v=g["bufferViews"][a["bufferView"]]
        assert "byteStride" not in v
        k=28+n(12)+v.get("byteOffset",0)+a.get("byteOffset",0)
        kind={5126:"<f4",5123:"<u2",5125:"<u4"}[a["componentType"]]
        if a["type"]=="SCALAR":
            return np.frombuffer(raw,kind,a["count"],k).astype(np.int32).reshape(-1,3)
        p=np.frombuffer(raw,kind,a["count"]*3,k).reshape(-1,3)
        return p[:,[0,2,1]]*[1,-1,1]
    for m in g["meshes"]:
        for p in m["primitives"]:
            mat=g["materials"][p["material"]]
            yield mat.get("name",""),np.array(mat["pbrMetallicRoughness"]["baseColorFactor"][:3]),acc(p["attributes"]["POSITION"]),acc(p["indices"])


def bed_meshes(cfg,info):
    parent=Path(cfg["care_root"])/"assets/appearance/xyy"
    for k,p in info["poses"].items():
        for tag,rgb,v,f in glb(parent/(k+".glb")):
            yield k,tag,np.clip(rgb,0,1)**(1/2.2)*255,v+p,f


def robot(cfg):
    h=cfg["h1"]
    r=H1(Path(cfg["care_root"])/"assets/h1",h["base"][2],h['extension'])
    r.root=tf(h['base'],Rotation.from_euler('z',h['yaw_deg'],degrees=True).as_matrix())
    r.home.update(dict(zip([j.replace("07R","07L") for j in r.arm],h["left_park"])))
    r.base=r.poses(r.initial,h['opening'])["AR5-5_07R_base"]
    return r


def visuals(r):
    for link in r.tree.findall("link"):
        key=link.get("name")
        for visual in link.findall("visual"):
            m=visual.find("geometry/mesh")
            f=m.get("filename")
            raw=np.fromfile(r.asset/f,dtype="(3,)f4,(3,3)f4,u2",offset=84)
            tri=raw["f1"].reshape(-1,3)*vec(m,"scale","1 1 1")
            T=origin(visual)
            yield key,tri@T[:3,:3].T+T[:3,3],paint(key,f)
