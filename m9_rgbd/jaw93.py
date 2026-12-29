"""Read-only metrology of recorded closures, separate from M5 capture and scoring.

The sheet is a triangulated midsurface. Quantities here are geometric and cannot
establish pressure, friction, safe loads or a secure hold. No control candidate,
threshold, simulated episode or change of the physical trajectory is produced.
"""
from collections import defaultdict
import argparse,json
import numpy as np
from common9 import Z,sha,read,dump,table,nominal,digest
from sections7 import fingers,slice_at
from pinch import LINES,PAD

X=(-8.,0.,8.)
NAMES=('minus','center','plus')
W,H,D=PAD*1000
np.testing.assert_allclose(np.r_[W,H,D,LINES*1000],[9,2,12,-8,8],rtol=0,atol=1e-7)

def y_nearest(segments,d):
    a,b=segments.transpose(1,0,2)
    mask=(a[:,0]<=d)!=(b[:,0]<=d)
    a,b=a[mask],b[mask]
    y=a[:,1]+(b[:,1]-a[:,1])*(d-a[:,0])/(b[:,0]-a[:,0])
    return y[np.argmin(abs(y))]

def nearby(seg):
    # Only for the drawing. Keep the original segments, including their slope.
    return seg[((seg.min(1)<[34,12])&(seg.max(1)>[-12,-12])).all(1)].round(7).tolist()

def profile(cuts):
    lengths=[]
    rows=[]
    for name,x in zip(NAMES,X):
        a,b=(cuts[name+'_'+k] for k in '12')
        for seg in (a,b):
            p=seg.reshape(-1,2)
            flat=p[np.abs(np.abs(p[:,1])-H)<1.e-4,0]
            assert abs(flat.min())<1.e-4
            lengths.append(float(flat.max()))
        for d in (.01,.1,.25,.5,1.,2.,4.,6.,8.,10.,12.,15.,20.,25.,30.,35.,40.):
            y1,y2=y_nearest(a,d),y_nearest(b,d)
            assert y1<0<y2 and abs(y1+y2)<1e-4
            if d<=10:assert abs(y2-H)<1.e-4
            rows.append(dict(x_mm=x,insertion_mm=d,lower_y_mm=y1,upper_y_mm=y2,gap_mm=y2-y1))
    assert np.ptp(lengths)<1.e-4 and 10<min(lengths)<D
    return min(lengths),rows

def topology(faces):
    links=defaultdict(list)
    for i,t in enumerate(faces):
        for a,b in zip(t,np.roll(t,-1)):links[tuple(sorted((a,b)))].append(i)
    assert all(0<len(t)<=2 for t in links.values())
    return links

def section_path(q,faces,links,edge,x,length):
    """Follow the actual hem's own sheet, even where another fold is nearer.

    Stop the axial run at the first wall, non-forward fold, end of this sheet
    or end of the flat portion. A static section is a necessary test for a
    straight, flat, continuous patch, not a prediction after moving the tool.
    """
    def cut(pair):
        a,b=q[list(pair)]
        assert (a[0]<x)!=(b[0]<x)
        return a+(b-a)*(x-a[0])/(b[0]-a[0])
    pair=tuple(sorted(edge))
    assert len(links[pair])==1
    p=start=cut(pair)
    depth=-start[2]
    assert -1.e-6<=depth<=D+1.e-6 and abs(p[1])<=H+1.e-6
    prev=-1
    angle=None
    cause='edge'
    for _ in range(len(faces)+1):
        candidates=[i for i in links[pair] if i!=prev]
        if not candidates:break
        prev,=candidates
        t=faces[prev]
        out,=[tuple(sorted((a,b))) for a,b in zip(t,np.roll(t,-1)) if
              tuple(sorted((a,b)))!=pair and (q[a,0]<x)!=(q[b,0]<x)]
        pair=out
        end=cut(pair)
        vec=end-p
        if np.linalg.norm(vec)<1.e-10:continue
        if angle is None:angle=float(np.degrees(np.arctan2(vec[1],vec[2])))
        if vec[2]<=0:
            cause='turn'
            break
        options=[((start[2]+length-p[2])/vec[2],'flat')]
        if vec[1]!=0:options.append(((np.sign(vec[1])*H-p[1])/vec[1],'wall'))
        f,reason=min(options)
        if f<=1:
            assert f>=-1.e-5
            p=p+max(0.,f)*vec
            cause=reason
            break
        p=end
    else:raise ValueError('cyclic section')
    span=p[2]-start[2]
    assert angle is not None and 0<=span<=length+1e-6
    return dict(x_mm=x,depth_mm=depth,y_mm=start[1],slope_deg=angle,run_mm=span,
                end_z_mm=p[2],end_y_mm=p[1],limit=cause)

def clip(points,width):
    # Sutherland-Hodgman on the mid-surface, not a compressed volume.
    for axis,sign,h in [(0,1,W),(0,-1,W),(1,1,H),(1,-1,H),(2,1,0),(2,-1,width)]:
        if not len(points):break
        out=[]
        a=points[-1]
        da=h-sign*a[axis]
        for b in points:
            db=h-sign*b[axis]
            if (da<0)!=(db<0):out.append(a+(b-a)*da/(da-db))
            if db>=0:out.append(b)
            a,da=b,db
        points=out
    return np.asarray(points)

def patch(q,faces,links,edge,length):
    """Central flat prism intersected with the original triangles. Count
    connected, clipped faces reachable through shared *segments*, not points.
    Sum XZ projected areas with multiplicity. Other components stay separate.
    """
    tri=q[faces]
    possible=np.flatnonzero(((tri.min(1)<[W,H,0])&(tri.max(1)>[-W,-H,-length])).all(1))
    areas={}
    for i in possible:
        poly=clip(tri[i],length)
        if len(poly)<3:continue
        v=np.cross(poly[1:-1]-poly[0],poly[2:]-poly[0]).sum(0)/2
        area=np.linalg.norm(v)
        if area>1e-11:areas[i]=(area,abs(v[1]))
    seen=set()
    pending=list(links[tuple(sorted(edge))])
    while pending:
        i=pending.pop()
        if i not in areas or i in seen:continue
        seen.add(i)
        t=faces[i]
        for a,b in zip(t,np.roll(t,-1)):
            nbr=links[tuple(sorted((a,b)))]
            if not any(j in areas and j not in seen for j in nbr):continue
            line=clip(q[[a,b]],length)
            if len(line)>1 and np.linalg.norm(np.ptp(line,axis=0))>1e-9:pending.extend(nbr)
    surface=sum(areas[i][0] for i in sorted(seen))
    projected=sum(areas[i][1] for i in sorted(seen))
    other=sum(area for i,(area,_) in areas.items() if i not in seen)
    assert 0<=projected<=surface+1e-9
    return dict(connected_mm2=surface,projected_mm2=projected,other_mm2=other,n_faces=len(seen))

def example_tests():
    # Synthetic tessellated sheet with known depth, angle, fold and remote layer.
    f=np.array([[0,1,2],[1,3,2],[4,5,6],[5,7,6]])
    links=topology(f)
    for slope in (-1.,0.,.5,2.):
        p=np.array([[x,slope*d,d-.5] for d in (0,20) for x in (-15.,15.)])
        q=np.vstack([p,p+[0.,.25,0.]])
        for x in X:
            r=section_path(q,f,links,[0,1],x,10.)
            np.testing.assert_allclose([r['depth_mm'],r['run_mm']],[.5,min(10.,2./abs(slope)) if slope else 10.])
        g=patch(q,f,links,[0,1],10.)
        assert g['other_mm2']>0
        np.testing.assert_allclose([g['projected_mm2'],g['connected_mm2']],[9.,9.*np.hypot(1.,slope)])
    q[2:4,2]=-2.
    assert section_path(q,f,links,[0,1],0.,10.)['limit']=='turn'

def run(root,closes,dest):
    example_tests()
    cfg,mesh=nominal()
    faces=mesh['faces']
    adj=topology(faces)
    cuts=fingers(cfg)
    length,cad=profile(cuts)
    records,paths=[],[]
    graphic={'cad':{k:nearby(v) for k,v in cuts.items()},'cloth':{}}
    last=None
    for c in closes:
        key,g,n,t=(c[k] for k in ('key','group','grasp','tick'))
        p=root/key/g
        if p!=last:
            with np.load(p/'frames.npz',allow_pickle=False) as archive:
                data={k:archive[k] for k in ('q','tick','tip','gap')}
            last=p
        j,=np.flatnonzero(data['tick']==t)
        T=data['tip'][j]
        gap=data['gap'][j]
        assert abs(gap*1000-2*H)<1.e-6
        q=(data['q'][j].astype('d')-T[:3,3])@T[:3,:3]*1000
        index=dict(key=key,group=g,grasp=n,tick=t)
        tag=f'{key}-{g}-{n}'
        graphic['cloth'][tag]=[nearby(slice_at(q[faces],x)) for x in X]
        edge=c['actual_ids']
        row=dict(**index,method=c['actual_method'],actual_ids=' '.join(map(str,edge)),
                 geometry=digest(T,data['q'][j],gap),depth_mm=min(c['actual_depth_mm']) if edge else None)
        if c['actual_method']=='linear_edge':
            assert len(edge)==2
            steps=[section_path(q,faces,adj,edge,x,length) for x in X]
            paths.extend(dict(**index,**s) for s in steps)
            np.testing.assert_allclose([steps[k]['depth_mm'] for k in (0,2)],c['actual_depth_mm'],rtol=0,atol=1.e-5)
            limiting=min(steps,key=lambda v:v['end_z_mm'])
            ceiling=row['depth_mm']+limiting['end_z_mm']
            assert ceiling<=length+1.e-5
            row.update(slope_center_deg=steps[1]['slope_deg'],flat_run_limit_mm=ceiling,
                       limiting_x_mm=limiting['x_mm'],limited_by=limiting['limit'],
                       **patch(q,faces,adj,edge,length))
        else:assert len(edge)<=1
        records.append(row)
    out={'jaw':records,'jaw_sections':paths,'jaw_cad':cad}
    hashes={}
    for name,data in out.items():
        f=dest/(name+'.csv')
        table(f,data)
        hashes[f.name]=sha(f)
    f=dest/'jaw_traces.json'
    f.write_text(json.dumps(graphic,allow_nan=False,separators=(',',':'))+'\n',encoding='utf8')
    hashes[f.name]=sha(f)
    dump(dest/'jaw.json',dict(source=sha(__file__),hashes=hashes,n=len(records),edge_count=len(paths)//3,
         flat_mm=length,central_width_mm=2*W,normal_gap_mm=2*H,window_mm=D))
    print('Measured',len(records),'closures,',len(paths)//3,'linear hems, CAD flat length',length)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--dev',action='store_true')
    dev=ap.parse_args().dev
    root=Z/('dev/gpilot' if dev else 'formal')
    summary=root/'audit' if dev else Z/'summary'
    assert len(read(summary/'episodes.json'))==(4 if dev else 80)
    dest=summary/'online'
    dest.mkdir(exist_ok=True,parents=True)
    run(root,read(summary/'closes.json'),dest)
