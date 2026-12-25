"""World geometry for the fixed XYY chassis and posed CareSpace manikin."""
from pathlib import Path
import runpy
import json
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.interpolate import PchipInterpolator
from simulation import box


def axes(v,up):
    a=v/np.linalg.norm(v)
    b=np.cross(a,up)
    b/=np.linalg.norm(b)
    return np.column_stack((a,b,np.cross(a,b)))


def transform(idx,pose,p):
    s=-1 if idx%2 else 1
    def signed(key):
        return np.array(pose[key])*[1,s,1]
    if idx in range(3,9):
        # Original arm landmarks, in the XYY chassis frame (import_manikin.posed).
        old=np.array([[-.666,.179,.666],[-.394,.226,.607],[-.426,.086,.771],[-.535,.065,.787]])*[1,s,1]
        i=(idx-3)//2
        n0,n1=[signed(k) for k in ['shoulder','elbow','wrist','palm'][i:i+2]]
        d=old[i+1]-old[i]
        guide=[0,0,1] if i==2 else [0,1,0]
        roll=-s*pose["hand_roll_deg"] if i==2 else 0.
        rot=axes(n1-n0,guide)@Rotation.from_euler('x',roll,degrees=True).as_matrix()
        local=(p-old[i])@axes(d,guide)
        local[:,0]*=np.linalg.norm(n1-n0)/np.linalg.norm(d)
        return local@rot.T+n0
    if idx in (13,14):
        s=1 if idx==13 else -1
        pivot=np.array([.611,.096*s,.603])
        r=Rotation.from_euler("xy",[-s*pose['toe_out_deg'],pose['toe_forward_deg']],degrees=True)
        return r.apply(p-pivot)+pivot
    return p.copy()


def shirt(x):
    # Lengthwise sections (x, half width, centre z, half depth) fitted over the torso.
    return PchipInterpolator([-.786,-.765,-.708,-.61,-.448,-.313,-.23,-.163],
       [[.083,.665,.061],[.157,.665,.086],[.201,.667,.113],[.178,.669,.117],
        [.16,.656,.113],[.156,.654,.108],[.173,.652,.112],[.185,.65,.109]])(x).T


def sections(cfg,s,t):
    # Two joint-spanning sleeves. Palm and fingers remain uncovered.
    a=np.array([cfg['pose'][name] for name in ('shoulder','elbow','wrist')])
    p=np.vstack([a[0]-[.075,0,0],a[0],a[1],a[2]-[.014,0,0]])
    d=np.array([[.028,.045],[.068,.082],[.056,.061],[.041,.042]])
    return PchipInterpolator([0,.12,.59,1],np.c_[p,d])(t).T*np.array([1,s,1,1,1])[:,None]


def wrap(points,extra):
    # Convex structural surrogate fitted by directional support, same approach as the CAD importer.
    # The garment triangles never enter the dynamic shell. Report any error against their vertices.
    d=np.arange(360)
    z=1-2*(d+.5)/len(d)
    r=np.sqrt(1-z*z)
    a=np.pi*(3-np.sqrt(5))*d
    u=np.vstack([np.c_[r*np.cos(a),r*np.sin(a),z],np.eye(3),-np.eye(3)])
    p=points[(points@u.T).argmax(axis=0)]+extra*u
    return p


def load_scene(cfg):
    root=Path(cfg['care_root'])
    origin=runpy.run_path(str(root/'carespace/xyy_spec.py'))['ORIGIN']
    b=cfg['bed']
    def pos(k):
        return np.array(origin[k])+[0,0,0 if k in ('bed_base','bed_casters','left_wheel','right_wheel','anti_tip')
                                      else b['lift']-(b['rail_lower'] if k.endswith('armrest') else 0)]
    poses={k:pos(k) for k in origin if k!='front_handle'}
    fixtures=json.loads((root/'mj41/fixtures.json').read_text())
    block=b['mattress_size']
    bed={'pad':box([b['center_x'],0,b['top']-block[2]/2],block),
         'pillow':box([b['pillow_x'],0,b['top']+b['pillow_size'][2]/2],b['pillow_size'])}
    # Closed convex tessellation of each original rail capsule including the return bends.
    for k in ('right_armrest','left_armrest'):
        for j,d in enumerate(fixtures[k]['shapes']):
            center=poses[k]+d['p']
            if d['kind']=='box':
                points=box(center,2*np.array(d['half_size']))
            else:
                pitch=d.get('pitch',0.)
                assert d['axis'] in ('x','z')
                u=np.array([np.cos(pitch),0,-np.sin(pitch)]) if d['axis']=='x' else np.array([0,0,1])
                frame=axes(u,[0,1,0])
                a=np.linspace(0,2*np.pi,10,endpoint=False)
                h,r=d['half_length'],d['radius']+.005
                # Offset the upper rail as in mj41.model.padded, retaining the factory CAD location.
                if d['p'][2]>.05:
                    center=center+[0,.0075 if k=='right_armrest' else -.0075,.012 if d['p'][0]>0 else .003]
                caps=[]
                for sign in (-1,1):
                    for t in (0,np.pi/4):
                        caps.append(np.c_[a*0+sign*(h+r*np.sin(t)),r*np.cos(t)*np.cos(a),r*np.cos(t)*np.sin(a)])
                    caps.append(np.array([[sign*(h+r),0,0]]))
                points=center+np.vstack(caps)@frame.T
            bed[k+str(j)]=points
    groups=json.loads((root/'mj41/manikin/contact.json').read_text())
    raw={d['id']:np.array(d['vertices'])+origin[g['parent']] for g in groups.values() for d in g['parts']}
    dz=np.array([0,0,b['manikin_dz']])
    body={}
    offsets={}
    for idx,p in raw.items():
        x=transform(idx,cfg["pose"],p)+dz
        delta=0.
        if idx in (7,8,13,14):
            delta=b['top']-x[:,2].min()
        offsets[idx]=dz+[0,0,delta]
        body[str(idx)]=x+[0,0,delta]
    from wardrobe import tailor
    cloth={}
    for i,v in tailor(cfg):
        cloth.setdefault(i,[]).append(v)
    for i,parts in cloth.items():
        p=np.vstack([body[str(i)],*parts])
        body[str(i)]=wrap(p,.0035)
        if i in (7,8):
            body[str(i)][:,2]=np.maximum(body[str(i)][:,2],b['top'])
    assert len(body)==15
    return bed,body,dict(origin=origin,poses=poses,groups=groups,offsets=offsets,raw=raw)
