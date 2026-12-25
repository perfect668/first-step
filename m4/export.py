"""Light audit export. Original CAD and long sequences stay on the server."""
from pathlib import Path
import hashlib
import json
import shutil,sys
import numpy as np
from assess import save
from render import Room,View

here=Path(__file__).resolve().parent
root=Path(sys.argv[1]).resolve()
out=root/"review"
out.mkdir(exist_ok=True)
cfg=json.loads((root/"config.json").read_text())
assert (here/"config.json").read_bytes()==(root/"config.json").read_bytes()
for name in ["legacy","media"]:
    shutil.copytree(root/name,out/name,dirs_exist_ok=True)
for name in ("config.json","environment.txt","S0.npz","projection.npz","poses.json",
             "on.json","off.json","memory.csv","heights.csv","material_edges.csv","contact.csv",
             "contact.json","on_windows.csv","off_windows.csv","resets.csv","reach.json","reach.csv",
             "timing.csv","section.csv","probe.json","speed1.csv","speed1.json","speed4.csv","speed4.json",
             "reset1.json","reset2.json","reset3.json","suite.log"):
    shutil.copyfile(root/name,out/name)
cad=Path(cfg["care_root"])
care_inputs=[cad/f for f in ["mj41/model.py","mj41/fixtures.json","mj41/requirements.txt",
        "carespace/xyy_spec.py","carespace/sensors.py","assets/h1/controller07.urdf","assets/h1/reference.json",
        "assets/vision/mount.json"]]
for folder,pattern in [("assets/h1/mesh","*"),("assets/appearance/xyy","*.glb"),("mj41/manikin","*")]:
    care_inputs.extend(p for p in sorted((cad/folder).rglob(pattern)) if p.is_file())


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


src=[p for p in sorted(here.iterdir()) if p.suffix in (".json",".sh",".cc",".py")]
src.extend(here.parent/f for f in ["m1/cloth.py","m1/h1.py","m1/replay.py","m0/env.sh","m0/info.sh"])
save(out/"inputs.json",{p.relative_to(here.parent).as_posix():digest(p) for p in src})
save(out/"assets.json",{p.relative_to(cad).as_posix():digest(p) for p in care_inputs})
raw=sorted(p for p in root.iterdir() if p.suffix==".npz" or p.name.endswith("_nvml.csv"))
(out/"raw.sha256").write_text("".join(f"{digest(p)}  {p.name}\n" for p in raw))
scene=Room(root)
view=View(scene,(1100,900),"overview",arm=True)
view.render(np.load(root/"S0.npz")['q']).save(out/"media/overview.png")
print("Exported",len(src),"source inputs,",len(care_inputs),"asset hashes;",len(raw),"large records")
