"""Static, open-gripper reach test. No action is applied to the blanket."""
import sys,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from h1 import tf
from geometry import load_scene
from assets import robot,visuals,bed_meshes
from assess import write,save


def bounds(x):
    p=x.reshape(-1,3)
    return np.stack((p.min(0),p.max(0)))


def separation(a,b):
    # A positive distance between enclosing boxes is a conservative lower bound.
    lo,hi=np.array(a).transpose(1,0,2)
    other,top=np.array(b).transpose(1,0,2)
    diff=np.maximum(lo[:,None]-top,other-hi[:,None])
    return float(np.linalg.norm(np.maximum(0.,diff),axis=2).min()*1000)


def evaluate(dst):
    c=json.loads((dst/'config.json').read_text())
    h=c['h1']
    r=robot(c)
    bed,man,info=load_scene(c)
    with np.load(dst/'S0.npz') as state:
        q,near,faces=state['q'],state['near'],state['faces']
    candidates=near[(q[near,0]>=c['target']['from_x'])&(q[near,0]<=c['target']['to_x'])]
    targets=candidates[np.rint(np.linspace(0,len(candidates)-1,7)).astype(int)]
    meshes=[(name,v) for name,v,_ in visuals(r)]
    fixed=[bounds(v) for key,_,_,v,f in bed_meshes(c,info) if not key.endswith('armrest')]
    groups=dict(rail=[bounds(v) for k,v in bed.items() if k.endswith(tuple('0123456789'))],
        pad=[bounds(bed['pad']),bounds(bed['pillow'])],body=[bounds(v) for v in man.values()],
        bed_cad=fixed,cloth=np.stack([q[faces].min(1),q[faces].max(1)],axis=1))
    def robot_boxes(arm):
        poses=r.poses(arm,h['opening'])
        return np.array([bounds(v@poses[k][:3,:3].T+poses[k][:3,3]) for k,v in meshes])
    def clearance(links):
        return {name+'_mm':separation(links,obstacles) for name,obstacles in groups.items()}
    parked=robot_boxes(np.array(h['park']))
    parked_clear=clearance(parked)
    track=np.load(dst/"on.npz")["q"]
    parked_clear["swept_cloth_mm"]=separation(parked,[bounds(track)])
    rows=[]
    valid=[]
    for idx in targets:
        aim=q[idx]+[0.,0.,h['pregrasp_above']]
        R=r.root[:3,:3]@np.diag([1.,-1.,-1.])
        goal=tf(aim,R)
        row=dict(vertex=int(idx),x=q[idx,0],y=q[idx,1],z=q[idx,2],pre_z=aim[2],
                 reached=False,status="IK",margin_rad="",xyz_mm="",angle_rad="",
                 **{k:'' for k in parked_clear if k!='swept_cloth_mm'})
        rows.append(row)
        try:
            arm,_=r.solve(goal,np.array([-.75,-1.7,.88,2.26,.29,.45,-.43]))
        except ValueError:
            continue
        tree=r.poses(arm,h['opening'])
        actual=tree[r.flange]@r.tool
        err=float(np.linalg.norm(actual[:3,3]-aim)*1000)
        rot=float(Rotation.from_matrix(actual[:3,:3]@R.T).magnitude())
        gap=float(np.min(np.minimum(r.hi-arm,arm-r.lo)))
        clear=clearance(robot_boxes(arm))
        success=min(clear.values())>2 and err<.01 and rot<1e-5 and gap>0
        row.update(reached=success,status="pass" if success else "check_clearance",
                   margin_rad=gap,xyz_mm=err,angle_rad=rot,**clear)
        if success:
            valid.append(dict(vertex=int(idx),xyz=q[idx],target=goal,q=arm,fk=actual,**row_without_id(row)))
    print("park",parked_clear,flush=True)
    for row in rows:
        print(row["vertex"],row["status"],row["margin_rad"],row["cloth_mm"],flush=True)
    write(dst/"reach.csv",rows)
    assert valid and min(parked_clear.values())>0,rows
    best=min(valid,key=lambda a:abs(a['x']-.416))
    save(dst/"reach.json",dict(preferred=best,valid=valid,park=parked_clear,
         order=r.arm,limits_rad=np.c_[r.lo,r.hi],base_link=r.root,right_base=r.base,
         tool=r.tool,gap_m=h['opening'],reference_error_m=r.ref_error))


def row_without_id(row):
    return {k:v for k,v in row.items() if k!='vertex'}


if __name__=="__main__":
    evaluate(Path(sys.argv[1]))
