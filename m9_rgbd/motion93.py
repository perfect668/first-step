"""Independent raw-image lift witness. Intentionally has no mesh, material,
simulator, mask from renderer, controller belief or model input.
"""
import numpy as np
from scipy.spatial import cKDTree
TOP=('kinect_top_rgb','kinect_top_depth')
HEAD=('orbbec_head_rgb','orbbec_head_depth')

def cloth(rgb):
    c=rgb.astype('i4')
    r,g,b=c[...,0],c[...,1],c[...,2]
    v=r-b
    return (v>=21)&(r>40)&((g-b)*100>v*37)&((g-b)*100<v*98)&(10*b<8*r)

def cloud(views,dev,tip,center):
    """Forward-splat native Z in a calibrated ROI to RGB, take nearest Z.
    All accepted coordinates are converted back to the stationary bed frame.
    """
    col,d=(views[k] for k in dev)
    im,z=col['raw'],d['raw']
    T=d['T']
    K=d['K']
    # A conservative cube surrounds the 155 mm reference patch.
    vf=np.array(np.meshgrid(*([[-.193,.193]]*3))).reshape(3,-1).T
    corners=(center+vf-T[:3,3])@T[:3,:3]@K.T
    if np.min(corners[:,2])<=0:return np.empty((0,3))
    uv=corners[:,:2]/corners[:,2:]
    lo=np.maximum(np.floor(uv.min(0)).astype(int)-3,0)
    hi=np.minimum(np.ceil(uv.max(0)).astype(int)+4,z.shape[::-1])
    if (lo>=hi).any():return np.empty((0,3))
    y,x=np.nonzero(d['valid'][lo[1]:hi[1],lo[0]:hi[0]])
    y+=lo[1];x+=lo[0]
    dep=z[y,x]*d['scale']
    pt=np.column_stack([(x-K[0,2])*dep/K[0,0],(y-K[1,2])*dep/K[1,1],dep])
    bed=pt@T[:3,:3].T+T[:3,3]
    c=(bed-col['T'][:3,3])@col['T'][:3,:3]
    uv=c@col['K'].T
    u,v=np.rint(uv[:,:2]/np.maximum(uv[:,2:],1.e-6)).astype(int).T
    ok=(u>=0)&(v>=0)&(u<im.shape[1])&(v<im.shape[0])&(c[:,2]>.01)
    u,v,bed,cz=u[ok],v[ok],bed[ok],c[ok,2]
    if not len(u):return np.empty((0,3))
    u0=u.min();v0=v.min()
    nearest=np.full((v.max()-v0+1,u.max()-u0+1),np.inf)
    np.minimum.at(nearest,(v-v0,u-u0),cz)
    seen=(cz==nearest[v-v0,u-u0]) & cloth(im[v,u])
    bed=bed[seen]
    # Exclude the finger and a conservative region around the driven nodes.
    loc=(bed-tip[:3,3])@tip[:3,:3]
    far=(np.abs(loc[:,0])>.024)|(np.abs(loc[:,1])>.040)|(np.abs(loc[:,2])>.052)
    near=((bed[:,:2]-center[:2])**2).sum(1)<.158**2
    return np.ascontiguousarray(bed[near&far],dtype=float)

def coherent(points,base,t0,tip,top):
    # A steep hem can translate sideways past the same bed pixel. Test a second
    # hypothesis on raw, non-pad cloth: is a moving vs stationary 3-D surface
    # a better explanation? No displacement is applied to any mesh or command.
    if base is None or len(points)<15:return {}
    initial,tree2,tree=base
    loc=(points-tip[:3,3])@tip[:3,:3]
    hood=(abs(loc[:,0])>.024)&(abs(loc[:,0])<.053)&(abs(loc[:,1])<.032)&(abs(loc[:,2])<.043)
    m=int(hood.sum())
    if m<(8 if top else 19):return {}
    still=tree.query(points[hood])[0]*1e3
    moving=tree.query(loc[hood]@t0[:3,:3].T+t0[:3,3])[0]*1e3
    ok=(moving<(8. if top else 6.)) & (still-moving>5.)
    low=(still<(6. if top else 4.)) & (moving-still>5.)
    return dict(flow=int(ok.sum()),static=int(low.sum()),size=m,
             ratio=float(ok.mean()),contrast=float((int(ok.sum())-int(low.sum()))/m),
             closer=float(np.median(np.clip(still-moving,-30.,30.))))

def measure(points,base,t0,tip,top):
    # Work in the bed frame, not relative to a moving optical centre. Nearest
    # XY comparisons use real adjacent cloth on both sides of the pad.
    count=len(points)
    empty=dict(count=count,near=0,ring=0,signal=None,bg=None,p50=None,p85=None,support=0)
    if count<15 or base is None:return empty
    initial,tree,_=base
    distance,ids=tree.query(points[:,:2],distance_upper_bound=.007 if top else .0036)
    ok=np.isfinite(distance)
    p=points[ok]
    old=initial[ids[ok]]
    if len(p)<12:return empty
    org=t0[:3,3]
    dx=p-org
    r=np.linalg.norm(dx[:,:2],axis=1)
    d=(p[:,2]-old[:,2])*1000
    # No association across a large fold discontinuity or through the jaw.
    clear=(abs(d)<65)&(np.abs(dx[:,2])<.095)
    current=(p-tip[:3,3])@tip[:3,:3]
    ref=(old-org)@t0[:3,:3]
    close=clear&(r<.062)&(np.abs(ref[:,0])>.024)&(np.abs(current[:,0])>.024)&(np.abs(ref[:,2])<.045)
    ring=clear&(r>.096)&(r<.155)
    empty.update(near=int(close.sum()),ring=int(ring.sum()))
    if ring.sum()<18 or close.sum()<(9 if top else 24):return empty
    bg=float(np.median(d[ring]))
    adj=d[close]-bg
    p50,p72,p85=np.quantile(adj,[.5,.72,.85])
    return dict(count=count,near=int(close.sum()),ring=int(ring.sum()),signal=float(p72),bg=bg,
                p50=float(p50),p85=float(p85),support=int((adj>4).sum()))

class Motion:
    def __init__(self,p,tip):
        self.tick=p['tick']
        self.origin=tip.copy()
        self.prev=self.tick
        self.rows=[]
        self.base=[]
        for dev in [TOP,HEAD]:
            xyz=cloud(p['views'],dev,tip,tip[:3,3])
            self.base.append((xyz,cKDTree(xyz[:,:2]),cKDTree(xyz)) if len(xyz) else None)
        self.counts=[0 if v is None else len(v[0]) for v in self.base]

    def observe(self,p,tip):
        assert p['tick']==self.prev+5
        self.prev=p['tick']
        row=dict(tick=self.prev,rise=float((tip[2,3]-self.origin[2,3])*1000))
        for i,(dev,key) in enumerate(zip((TOP,HEAD),('top','head'))):
            xyz=cloud(p['views'],dev,tip,self.origin[:3,3])
            row[key]=measure(xyz,self.base[i],self.origin,tip,i==0)
            row[key]['flow']=coherent(xyz,self.base[i],self.origin,tip,i==0)
        self.rows.append(row)

def signal(rows,key):
    data=[r for r in rows if r['rise']>=6. and r[key]['signal'] is not None]
    if len(data)<4:return dict(status='sparse',frames=len(data))
    x=np.array([r['rise'] for r in data])
    d=np.array([r[key]['signal'] for r in data])
    c=np.array([r[key]['bg'] for r in data])
    dz=float(np.median(d[-3:]))
    slope=float(x@d/(x@x))
    corr=float(np.corrcoef(x,d)[0,1]) if np.ptp(d)>1.e-6 else 0.
    ratio=float(np.median([r[key]['support']/r[key]['near'] for r in data[-3:]]))
    return dict(status='measured',frames=len(data),dz=dz,slope=slope,corr=corr,ratio=ratio,
        bg=float(np.median(c[-3:])),rise=float(x[-1]))

def classify(rows,rules):
    pair={k:signal(rows,k) for k in ('top','head')}
    for v in pair.values():
        if v['status']!='measured':continue
        if abs(v['bg'])>rules['reference']:v['status']='moving_reference'
        elif v['dz']+v['bg']>=3. and v['dz']>=rules['min_mm'] and v['slope']>=rules['slope'] and v['corr']>=rules['corr'] and v['ratio']>=rules['fraction']:
            v['status']='moving'
        elif v['dz']<=rules['still_mm'] and v['slope']<=rules['still_slope']:v['status']='still'
        else:v['status']='weak'
    # A material fold can move across a fixed pixel, giving apparently
    # contradictory heights. Only give extra weight to 3-D transport with
    # a stable, observed reference zone for that camera.
    for key,v in pair.items():
        r=rules['flow']
        frames=[q[key]['flow'] for q in rows if q['rise']>=r['rise'] and q[key]['flow']]
        v['flow_frames']=len(frames)
        if len(frames)>=r['frames'] and v['status'] not in ('sparse','moving_reference'):
            v['flow_median']={k:float(np.median([a[k] for a in frames])) for k in ('size','ratio','contrast','closer')}
            a=v['flow_median']
            if a['contrast']>=r['contrast'] and a['ratio']>=r['support'] and a['closer']>=r['improve']:
                v['transport']='moving'
            elif a['contrast']<=-r['contrast'] and a['closer']<=-r['improve']:
                v['transport']='still'
    status=[r['status'] for r in pair.values()]
    flow=[r.get('transport') for r in pair.values()]
    agree=all(v['status'] in ('weak','moving') and v['dz']>=rules['min_mm'] and
              v['slope']>=rules['slope'] and v['corr']>=rules['both_corr'] and
              v['ratio']>=rules['fraction'] and v['dz']+v['bg']>=3. for v in pair.values())
    # A soft near hem bends even when it follows vertically. Non-rigidity
    # therefore cannot veto a coherent upward signal. Rigid transport is
    # corroborating evidence when a fold moves sideways.
    if 'moving' in status and 'still' not in status:label='held'
    elif 'moving' in flow and 'still' not in flow:label='held'
    elif 'moving' in flow and 'still' in flow:label='insufficient'
    elif agree:label='held'
    elif 'still' in status and 'moving' not in status:label='empty'
    else:label='insufficient'
    return dict(motion=label,views=pair)
