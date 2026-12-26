"""All-tick full URDF forward kinematics and mesh intersection audit."""
import ctypes as ct
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation as R
from simulation import hull
from geometry import load_scene
from assets import visuals, bed_meshes
from motion import Kinematics, HZ, STRIDE, OPEN
from assess import save


def forward(kin, j, gap):
    """Independent from incremental arm IK. Includes base, left arm and AGX prismatic joints."""
    r = kin.r
    values = {**r.home,**dict(zip(kin.names,j.T,strict=True)),
              'R_gripper_joint1':gap/2,'R_gripper_joint2':gap/2}
    t = {'base_link':np.tile(r.root,(len(j),1,1))}
    def lookup(link):
        if link not in t:
            parent,key,kind,local,axis = r.joints[link]
            a = lookup(parent) @ local
            value = np.broadcast_to(values.get(key,0.),len(j))
            if kind=='prismatic':
                a[:,:3,3] += (a[:,:3,:3]@axis)*value[:,None]
            elif kind in ('revolute','continuous'):
                a[:,:3,:3] = a[:,:3,:3]@R.from_rotvec(value[:,None]*axis).as_matrix()
            elif kind!='fixed':
                raise ValueError(kind)
            t[link] = a
        return t[link]
    for link in r.joints:
        lookup(link)
    return t


def groups(kin):
    rigid = {'base_link':'chassis'}
    prev = {}
    def find(link):
        if link not in rigid:
            parent,key,kind,_,_ = kin.r.joints[link]
            parent_group = find(parent)
            if key in kin.names or key in ('R_gripper_joint1','R_gripper_joint2'):
                rigid[link] = key
                prev[key] = (parent,parent_group)
            else:
                rigid[link] = parent_group
        return rigid[link]
    for key in kin.r.joints:
        find(key)
    return rigid,prev


def adjacent(r,i,j):
    # Collapse intermediate fixed frames with no CAD, e.g. TCP.
    a = j
    while a in r.joints:
        a,_,kind,_,_ = r.joints[a]
        if a==i:
            return True
        if kind!='fixed' or r.tree.find(".//link[@name='"+a+"']/visual") is not None:
            return False
    return False


def meshes(c,kin,hand_only=False):
    rigid,_ = groups(kin)
    parts = {}
    for key,v,_ in visuals(kin.r):
        if hand_only and not (key.startswith('R_') or key=='AR5-5_07R_link7'):
            continue
        parts.setdefault(key,[]).append(v.reshape(-1,3,3))
    robot = list(parts)
    bed,dummy,info = load_scene(c)
    for k,v in {**bed,**dummy}.items():
        p,f = hull(v)
        key = 'manikin' if k.isdigit() else ('rail' if 'armrest' in k else k)
        parts.setdefault(key,[]).append(p[f])
    if not hand_only:
        for name,_,_,v,f in bed_meshes(c,info):
            parts.setdefault('bed_cad',[]).append(v[f])
    names = list(parts)+['shell']
    pairs = []
    for a,i in enumerate(robot):
        for b in range(a+1,len(names)):
            j = names[b]
            if j in rigid and (rigid[i]==rigid[j] or adjacent(kin.r,i,j) or adjacent(kin.r,j,i)):
                continue
            pairs.append((a,b))
    return robot,names,pairs,[np.concatenate(v) for v in parts.values()]


class Checker:
    def __init__(self,lib,c,kin,hand_only=False):
        self.dll = dll = ct.CDLL(str(Path(lib).resolve()))
        self.links,self.names,self.pairs,data = meshes(c,kin,hand_only)
        dll.make.argtypes = [ct.c_int,ct.c_void_p]
        dll.make.restype = ct.c_void_p
        dll.audit.argtypes = [ct.c_int]*6+[ct.c_void_p]*6
        dll.audit.restype = None
        dll.dispose.argtypes = [ct.c_void_p]
        dll.dispose.restype = None
        self.trees = np.array([dll.make(len(a),np.ascontiguousarray(a,'d').ctypes.data_as(ct.c_void_p))
                               for a in data],dtype=np.uintp)

    def close(self):
        for t in self.trees:
            self.dll.dispose(int(t))

    def audit(self,poses,q,f):
        m = np.ascontiguousarray(np.stack([poses[k] for k in self.links],axis=1),'d')
        p = np.ascontiguousarray(self.pairs,np.int32)
        q,f = np.ascontiguousarray(q,'f'),np.ascontiguousarray(f,np.int32)
        results = np.zeros((len(q),len(p)),np.int32)
        assert m.shape==(len(q),len(self.links),4,4) and f.max()<q.shape[1]
        self.dll.audit(len(q),len(self.links),len(self.trees)-len(self.links),len(p),
              q.shape[1],len(f),*[a.ctypes.data for a in (self.trees,m,p,q,f,results)])
        return results


def inspect(out,lib,checker=None):
    c = json.loads((out/'config.json').read_text())
    kin = Kinematics(c)
    d = np.load(out/'raw.npz')
    tick,j,gap,tip,goal,phase = [d[k] for k in ('tick','j','gap','tip','goal','phase')]
    f = np.load(out/'mesh.npz')['faces']
    assert (np.diff(tick)==1).all() and np.array_equal(j[0],kin.park) and gap[0]==OPEN
    poses = forward(kin,j,gap)
    tcp = poses[kin.r.flange]@kin.r.tool
    assert np.max(abs(tcp-tip))<1e-9
    margin = np.minimum(j-kin.lo,kin.hi-j).min(axis=0)
    speeds = abs(np.diff(j,axis=0)).max(axis=0,initial=0)*HZ
    slider_speed = float(abs(np.diff(gap)).max(initial=0)*HZ/2)
    residual = np.linalg.norm((tcp-goal)[:,:3,3],axis=1)
    rotation = R.from_matrix(tcp[:,:3,:3]@goal[:,:3,:3].transpose(0,2,1)).magnitude()
    assert np.min(margin)>=0 and np.all(speeds<=kin.speed+1e-9)
    assert slider_speed<=kin.slider[:,2].min()
    assert gap.min()/2>=kin.slider[:,0].max() and gap.max()/2<=kin.slider[:,1].min()
    assert residual.max()<1e-7 and rotation.max()<1e-7
    obj = checker or Checker(lib,c,kin)
    hit = obj.audit(poses,d['q'],f)
    pairs = np.array(obj.names)[np.array(obj.pairs)]
    bad = []
    for i,(a,b) in enumerate(pairs):
        ts = np.where(hit[:,i]>=0)[0]
        if not len(ts):
            continue
        row = dict(links=[str(a),str(b)],ticks=len(ts),start=int(tick[ts[0]]),end=int(tick[ts[-1]]),
                   phases={str(p):int(np.sum(phase[ts]==p)) for p in np.unique(phase[ts])})
        print(out.name,*row.values(),flush=True)
        bad.append(row)
    if checker is None:
        obj.close()
    np.savez_compressed(out/'intersections.npz',tick=tick,pairs=pairs,first_face=hit)
    info = dict(first=tick[0],last=tick[-1],frames=len(tick),joints=kin.names,margin_rad=margin,
                peak_rad_s=speeds,limits_rad_s=kin.speed,ratio_max=max(speeds/kin.speed),
                slider_m_s=slider_speed,max_full_fk_mismatch=float(abs(tcp-tip).max()),
                command_xyz_m=residual.max(),command_angle_rad=rotation.max(),
                tracked_pin_error_m=d['pin_error'].max(),pairs=len(pairs),hits=bad)
    save(out/'audit.json',info)
    print(out.name,'pairs',len(pairs),'max speed fraction',round(info['ratio_max'],4),flush=True)
    return info


if __name__=='__main__':
    cfg = json.loads((Path(sys.argv[2])/'config.json').read_text())
    check = Checker(sys.argv[1],cfg,Kinematics(cfg))
    for folder in sys.argv[2:]:
        inspect(Path(folder),sys.argv[1],check)
    check.close()
