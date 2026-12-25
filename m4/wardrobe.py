"""Fitted, check-patterned hospital sleepwear and rigid CAD limbs, in the same pose as contact."""
from pathlib import Path
import numpy as np
from geometry import sections,shirt,transform
from assets import glb

PI=np.pi
SKIN=[234,176,137]
TRIM=[247,245,239]


def connect(n,m):
    i=np.arange(n*m).reshape(n,m)[:-1,:-1].ravel()
    return np.vstack([np.c_[i,i+m,i+1],np.c_[i+1,i+m,i+m+1]])


def normals(v,f):
    a,b,c=v[f].transpose(1,0,2)
    n=np.cross(b-a,c-a)
    sums=np.array([sum(np.bincount(f[:,j],u,minlength=len(v)) for j in range(3)) for u in n.T]).T
    return sums/np.maximum(np.linalg.norm(sums,axis=1,keepdims=True),1.e-14)


def mesh(p,f,col,mode=0,uv=None,smooth=True):
    p=p.reshape(-1,3)
    n=normals(p,f) if smooth else p*0
    uv=np.zeros((len(p),2)) if uv is None else uv.reshape(-1,2)
    return np.ascontiguousarray(np.c_[p,n,uv,np.broadcast_to(col,(len(p),3)),np.full(len(p),mode)],dtype='f'),np.ascontiguousarray(f,dtype=np.int32)


def surface(p,col,mode=0,uv=None):
    return mesh(p,connect(*p.shape[:2]),col,mode,uv)


def bead(p,size,col):
    a,b=np.meshgrid(np.linspace(-PI/2,PI/2,16),np.linspace(0,PI*2,24),indexing='ij')
    return surface(np.stack([np.cos(a)*np.cos(b),np.cos(a)*np.sin(b),np.sin(a)],axis=2)*size+p,col)


def cord(path,r,col):
    step=np.gradient(path,axis=0)
    step/=np.maximum(np.linalg.norm(step,axis=1)[:,None],1e-10)
    n=np.cross(step,[0,0,1])
    n/=np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-10)
    b=np.cross(step,n)
    a=np.linspace(0,PI*2,10)
    return surface(path[:,None,:]+r*(np.cos(a)[:,None]*n[:,None,:]+np.sin(a)[:,None]*b[:,None,:]),col)


def clothes(cfg):
    dz=cfg["bed"]["manikin_dz"]
    check=cfg["gown"]["check_m"]
    x,a=np.meshgrid(np.linspace(-.786,-.163,150),np.linspace(-PI,PI,101),indexing='ij')
    def cloth_point(x,a):
        w,z,h=shirt(x.ravel()).reshape((3,)+x.shape)
        wr=.0026*np.sin(10*a-18*x+.8*np.sin(29*x))+.0016*np.sin(20*a+11*x)+.0018*np.sin(56*x+7*a)
        y=(w+wr)*np.sin(a)
        high=z+dz+(h+wr)*np.cos(a)
        return np.stack((x,y,high),axis=-1)
    def patch(x,y,d):
        w=shirt(x.ravel())[0].reshape(x.shape)
        p=cloth_point(x,np.arcsin(y/w))
        p[...,2]+=d
        return p
    # Continuous panel with curved fabric coordinates, a sewn hem and a central placket.
    body=cloth_point(x,a)
    uv=np.stack([x+.0018*np.cos(9*a+21*x),.151*a+.0028*np.sin(23*x+2*a)],axis=2)/check
    yield surface(body,TRIM,1,uv)
    for i in (0,-1):
        yield cord(body[i],.0022,TRIM)
    for s in (-1,1):
        t=np.linspace(0,1,110)
        xx,cy,cz,w,h=sections(cfg,s,t)
        a=np.linspace(-PI,PI,65)[None,:]
        r=.0028*np.sin(55*t[:,None]+3*np.sin(a))+.0022*np.cos(7*a-16*t[:,None])
        r[t>.905]=0
        sleeve=np.stack([xx[:,None]+0*a,cy[:,None]+(w[:,None]+r)*np.sin(a),
                         dz+cz[:,None]+(h[:,None]+r)*np.cos(a)],axis=2)
        tex=np.stack([xx[:,None]+.002*np.sin(6*a),.056*a+.001*np.cos(35*t[:,None])],axis=2)/check
        yield surface(sleeve,TRIM,1,tex)
        for j in (0,-1,-10):
            yield cord(sleeve[j],.0018,TRIM)
    x,y=np.meshgrid(np.linspace(-.73,-.163,120),np.linspace(-.016,.017,10),indexing="ij")
    panel=patch(x,y,.0028)
    yield surface(panel,TRIM,1,np.stack([x,.15*y/.17],axis=-1)/check)
    for j in (0,-1):
        yield cord(panel[:,j],.0017,TRIM)
    for u in np.linspace(-.657,-.215,5):
        p=patch(np.array([u]),np.zeros(1),.0065)[0]
        yield bead(p,[.010,.010,.0023],[249,247,241])
        for side in (-1,1):
            yield bead(p+[0,.002*side,.0024],[.0009,.0009,.0003],[83,91,94])
    x,y=np.meshgrid(np.linspace(-.599,-.493,38),np.linspace(.042,.127,22),indexing="ij")
    pocket=patch(x,y,.0025)
    yield surface(pocket,TRIM,1,np.stack([x+.016,y+.025],axis=-1)/check)
    for path in (pocket[0],pocket[-1],pocket[:,0],pocket[:,-1]):
        yield cord(path,.00145,TRIM)
    for s in (-1,1):
        u,v=np.meshgrid(np.linspace(0,1,35),np.linspace(0,1,18),indexing='ij')
        x=-.773+.103*u+.023*v*(1-u)
        y=s*(.06*(1-u)+.005+.059*v*(1-.2*u))
        lapel=patch(x,y,.005+.005*v+.003*np.sin(PI*u))
        yield surface(lapel,TRIM,1,np.stack([x+y*.25,y-x*.25],axis=-1)/check)
        for path in (lapel[:,0],lapel[:,-1],lapel[-1]):
            yield cord(path,.002,TRIM)


def hand_parts(cfg,s):
    """One relaxed palm, four tapered fingers and an opposed thumb, palm side down."""
    from scipy.interpolate import PchipInterpolator
    base=np.array(cfg["pose"]["wrist"])*[1,s,1]+[0,0,cfg["bed"]["manikin_dz"]]
    def part(stations):
        a=np.linspace(0,2*PI,21)[None,:]
        data=np.array(stations)
        x=np.linspace(data[0,0],data[-1,0],43)
        y,z,w,h=PchipInterpolator(data[:,0],data[:,1:])(x).T
        lateral=(y[:,None]+w[:,None]*np.cos(a))
        height=z[:,None]+h[:,None]*np.sin(a)-.12*lateral
        p=np.stack([x[:,None]+0*a,s*(-lateral+.046*x[:,None]),height],axis=2)+base
        return surface(p,SKIN)
    yield part([[-.043,0,0,.021,.018],[-.018,0,0,.027,.021],[.019,0,-.003,.032,.021],
                [.052,0,-.007,.039,.018],[.074,0,-.009,.039,.015],[.089,0,-.014,.034,.008],
                [.095,0,-.018,.001,.001]])
    for j,(y,r,length) in enumerate([(.028,.0094,.080),(.009,.0095,.090),(-.010,.009,.083),(-.028,.0081,.066)]):
        k=.071
        yield part([[k,y,-.009,r,.012],[k+.017,y,-.010,r,.0105],
            [k+.47*length,y*1.08,-.012,r*.95,.009],
            [k+.72*length,y*1.14,-.018,r*.89,.008],
            [k+.92*length,y*1.19,-.024,r*.78,.007],
            [k+length,y*1.18,-.025,.0006,.0008]])
    yield part([[.009,.016,-.003,.009,.010],[.029,.032,-.005,.014,.014],
                [.051,.045,-.009,.012,.011],[.077,.051,-.014,.009,.009],
                [.095,.055,-.020,.008,.008],[.102,.054,-.02,.0007,.0007]])


def tailor(cfg):
    for j,(v,f) in enumerate(clothes(cfg)):
        # The first three pieces are the torso and its hems. Two sleeves follow.
        if 3<=j<=10:
            side=3 if j<7 else 4
            cut=v[:,0]<cfg['pose']['elbow'][0]
            for i,p in [(side,v[cut,:3]),(side+2,v[~cut,:3])]:
                if len(p):
                    yield i,p
        else:
            yield 1,v[:,:3]
    for s,idx in ((-1,7),(1,8)):
        for v,f in hand_parts(cfg,s):
            yield idx,v[:,:3]


def manikin(c,info):
    yield from clothes(c)
    for s in (-1,1):
        yield from hand_parts(c,s)
    for key,g in info["groups"].items():
        for tag,color,v,f in glb(Path(c['care_root'])/'mj41/manikin'/(key+'.glb')):
            p=v+info['origin'][g['parent']]
            dz=c["bed"]["manikin_dz"]
            if key=="torso":
                continue
            if key=="feet":
                # Parts are separated on the two sides of the sagittal plane in these GLBs.
                for s,idx in [(-1,14),(1,13)]:
                    use=(p[f,1]*s>=0).all(1)
                    part=transform(idx,c['pose'],p)+info['offsets'][idx]
                    yield mesh(part,f[use],[225,223,211])
            elif key=='head':
                yield mesh(p+[0,0,dz],f,SKIN)
            else:
                # Long pajama bottoms. Wrap the motif across each leg.
                angle=np.arctan2(p[:,1]-np.sign(p[:,1])*.103,p[:,2]-.617)
                y=p[:,1]+.009*np.sin(angle*2)
                yield mesh(p+[0,0,dz],f,TRIM,1,np.c_[p[:,0]+.012,y]/c['gown']['check_m'])
