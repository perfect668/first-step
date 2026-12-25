"""Read-only smoke run, using CareSpace's own Python environment and MJCF builder."""
from pathlib import Path
import hashlib
import sys
import json
import os
os.environ.setdefault("MUJOCO_GL","egl")
import numpy as np
import mujoco as mj
from PIL import Image

care=Path.cwd()
sys.path.insert(0,str(care))
from mj41 import model as old
from carespace.xyy_spec import ORIGIN


def main(dst):
    dst.mkdir(parents=True,exist_ok=True)
    xml=old.build()
    m=mj.MjModel.from_xml_string(xml)
    d=mj.MjData(m)
    mj.mj_forward(m,d)
    assert m.nflexvert==465
    z0=d.flexvert_xpos[:,2].mean()
    for i in range(32):
        mj.mj_step(m,d)
    mj.mj_forward(m,d)
    z1=d.flexvert_xpos[:,2].mean()
    assert z0>z1 and np.isfinite(d.qpos).all()
    data=dict(mujoco=mj.__version__,xml_sha256=hashlib.sha256(xml.encode()).hexdigest(),
              vertices=m.nflexvert,bodies=m.nbody,geom=m.ngeom,timestep_s=m.opt.timestep,
              initial_z_m=z0,final_z_m=z1,time_s=d.time,steps=32,contact_count=d.ncon,
              bed_origin=old.BED.tolist(),dimensions=old.DIMENSIONS,mass_kg=old.MASS,
              camera_xyz=m.cam_pos[0].tolist(),camera_quat=m.cam_quat[0].tolist(),
              fovy=m.cam_fovy[0],backend=os.environ["MUJOCO_GL"])
    try:
        with mj.Renderer(m,height=480,width=640) as r:
            r.update_scene(d,camera="bed_cam")
            Image.fromarray(r.render()).save(dst/"legacy.png")
        data["image"]=True
    except Exception as e:
        data["image"]=False
        data["render_error"]=repr(e)
    print(json.dumps(data))
    (dst/"legacy.json").write_text(json.dumps(data,indent=2)+"\n")
    # Only IDs and poses are exported. The original fixture geometry stays in CareSpace.
    (dst/"origins.json").write_text(json.dumps(ORIGIN,indent=2)+"\n")


if __name__=="__main__":
    main(Path(sys.argv[1]).resolve())
