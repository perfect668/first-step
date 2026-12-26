"""Read-only camera audit. Independent float64 BVH, lens, mesh & causal clock checks."""
from pathlib import Path
import ctypes as ct
import hashlib,subprocess,tempfile
from functools import lru_cache
from collections import Counter
import numpy as np
from common7 import HERE,read,dump,sha,digest,load,table,root,teacher
from geometry7 import intrinsics,transform,rays,pixels
from optics7 import Render
from motion import Kinematics
from assets import bed_meshes
from sample7 import Sample,directory
from scipy.spatial.transform import Rotation

TICKS = [1440,1815,1970,2130,2480,2775,3720,4175,4355,4580,4735,5230]
TITLES = ['初始落稳','首次闭合','起提','越过床沿','转向','首次松爪','掀开落稳','二次闭合','提起折边','向脚端展开','盖回松爪','盖回落稳']
SITES = ['corner','corner_patch','finger','cloth']
DEVICES = ['kinect_top','orbbec_head']


def statistics(v):
    values = np.asarray(v)
    if not len(values):
        return dict(n=0)
    assert np.isfinite(values).all()
    return dict(n=len(values),median=float(np.median(values)),p95=float(np.quantile(values,.95)),
                max=float(values.max()),mean=float(values.mean()))


@lru_cache(None)
def ray_library():
    with tempfile.TemporaryDirectory() as d:
        so = Path(d)/'visible.so'
        subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared',str(HERE/'visible7.cc'),
                        '-o',str(so)],check=True)
        op = ct.CDLL(str(so)).cast_visible
    p,i = ct.c_void_p,ct.c_int
    op.argtypes = [p,p,i,p,p,i,ct.c_double,p,p]
    op.restype = None
    return op


def physical_scene(model,q,i):
    # Assign an ID to each triangle independently of project7.cc.
    names = ['cloth']
    pad = len(model.room.frame)-3
    tags = list(bed_meshes(model.room.cfg,model.room.info))
    assert len(tags)==pad
    for j in range(len(model.static)):
        if j==pad:
            names.append('pad')
        elif j<pad and 'armrest' in tags[j][0]:
            names.append('rail')
        else:
            names.append('bed' if j<len(model.room.frame) else 'person')
    for k in model.links:
        names.append('finger' if k.startswith('R_gripper_link') else
                     'wrist' if k.startswith(('R_adapter','R_gripper_base')) else
                     'arm' if k.startswith('AR5-5_07R') else 'robot')
    parts = [(q,model.room.faces),*model.static,*model.rig.world(i)[0]]
    vs,fs,ids = [],[],[]
    points,owner,vid,sites,num = [],[],[],[],[]
    n = 0
    for obj,((v,f),tag) in enumerate(zip(parts,names,strict=True)):
        v = v[:,:3].astype('f8')
        vs.append(v)
        fs.append(f+n)
        ids.append(np.full(len(f),obj,'i'))
        if tag in ('cloth','finger'):
            points.extend(v)
            owner.extend([obj]*len(v))
            vid.extend(np.arange(len(v))+n)
            sites.extend([tag]*len(v))
            num.extend(np.arange(len(v)))
        if tag=='pad':
            a,b = v.min(0),v.max(0)
            for u in (0,1):
                for w in (0,1):
                    # Corner + 3x3 patch 6-30 mm inboard, fixed before visibility tests.
                    for dx,dy in [(0.,0.)]+[(x,y) for x in (.006,.018,.030) for y in (.006,.018,.030)]:
                        points.append([b[0]-dx if u else a[0]+dx,b[1]-dy if w else a[1]+dy,b[2]])
                        owner.append(obj)
                        vid.append(-1)
                        sites.append('corner' if dx==0 else 'corner_patch')
                        num.append(2*u+w)
        n += len(v)
    return dict(v=np.ascontiguousarray(np.vstack(vs),dtype='f8'),f=np.ascontiguousarray(np.vstack(fs),dtype='i'),
          obj=np.r_[np.concatenate(ids),-1].astype('i'),names=np.array(names+['background']),
          markers=np.array(points),owner=np.array(owner),vid=np.array(vid),site=np.array(sites),id=np.array(num))


def hit_test(scene,cfg,cal,index):
    origins,dirs,labels = [],[],{}
    points = scene['markers']
    corners = np.where(scene['site']=='corner')[0]
    du = np.array([(x,y) for y in [-1,0,1] for x in [-1,0,1]])
    for device in DEVICES:
        d = cfg['devices'][device]
        for kind in ('rgb','depth'):
            key = device+'_'+kind
            op = d[kind]
            T = cal[key+'_T_bed_optical'][index]
            xyz = transform(cal[key+'_T_optical_bed'][index],points)
            uv = pixels(xyz,op)
            pix = np.rint(uv).astype('i')
            ok = ((xyz[:,2]>cfg['render']['near_clip_m'])&(pix[:,0]>=0)&(pix[:,0]<op['width'])&
                  (pix[:,1]>=0)&(pix[:,1]<op['height']))
            labels[key] = dict(z=xyz[:,2],uv=uv,pix=pix,in_fov=ok)
            extra = pix[corners,None,:]+du[None,:,:]
            labels[key]['corner_pixels'] = extra
            for xy in [uv,pix,extra.reshape(-1,2)]:
                x,y = rays(*xy.T,op)
                dirs.append(np.c_[x,y,np.ones(len(x))]@T[:3,:3].T)
                origins.append(np.tile(T[:3,3],(len(x),1)))
    a,b = [np.ascontiguousarray(np.vstack(x),dtype='f8') for x in [origins,dirs]]
    z,ids = np.full(len(a),np.inf,'f8'),np.full(len(a),-1,'i')
    ray_library()(scene['v'].ctypes.data,scene['f'].ctypes.data,len(scene['f']),a.ctypes.data,
                  b.ctypes.data,len(a),cfg['render']['near_clip_m'],z.ctypes.data,ids.ctypes.data)
    for key,all_z,all_hit in zip(labels,z.reshape(len(labels),-1),ids.reshape(len(labels),-1),strict=True):
        n = len(points)
        zz,hit = all_z[:2*n].reshape(2,n),all_hit[:2*n].reshape(2,n)
        r = labels[key]
        r['corner_z'] = all_z[2*n:].reshape(-1,9)
        support = all_hit[2*n:].reshape(-1,9)
        face = scene['f'][support]
        on_top = (abs(scene['v'][face,2]-points[corners,2,None,None])<1.e-6).all(2)
        r['corner_support'] = (scene['obj'][support]==scene['owner'][corners,None])&on_top
        # Continuous line of sight must reach this physical marker (20 um tolerance).
        correct = (np.abs(zz[0]-r['z'])<=.00002)&(scene['obj'][hit[0]]==scene['owner'])
        # Nearest integer pixel must hit an incident triangle or the top of that pad.
        faces = scene['f'][hit[1]]
        same = (scene['obj'][hit[1]]==scene['owner'])&(hit[1]>=0)
        incident = (faces==scene['vid'][:,None]).any(1)
        pad = (scene['vid']==-1)&(abs(scene['v'][faces,2]-scene['markers'][:,2:3])<1.e-6).all(1)
        expected = correct&same&(incident|pad)&r['in_fov']
        r.update(near_z=zz[0],cell_z=zz[1],line_of_sight=correct&r['in_fov'],surface=expected,
                 blocker=scene['names'][scene['obj'][hit[0]]])
    return labels


def corner_support(scene,key,item,render,op,tick):
    # A mathematical corner may round to a point just outside the mattress.
    # Keep the strict result and report the nearest supported pixel separately.
    result = []
    for ci,j in enumerate(np.where(scene['site']=='corner')[0]):
        row = dict(tick=tick,stream=key,corner=int(scene['id'][j]),in_fov=int(item['in_fov'][j]),
                   sight=int(item['line_of_sight'][j]),supported=0)
        xy = item['corner_pixels'][ci]
        u,v = xy.T
        possible = item['corner_support'][ci]&(u>=0)&(v>=0)&(u<op['width'])&(v<op['height'])
        if possible.any() and row['sight']:
            dst = np.linalg.norm(xy-item['uv'][j],axis=1)
            p = np.argmin(np.where(possible,dst,np.inf))
            x,y = xy[p]
            z = float(render[y,x])
            if key.endswith('_depth'):
                z = np.nan if z==op['invalid'] else z*op['unit_m']
            if np.isfinite(z) and z<99:
                row.update(supported=1,u=int(x),v=int(y),pixel_error=float(dst[p]),optical_z_m=z,
                     cell_error_mm=abs(z-item['corner_z'][ci,p])*1.e3,
                     marker_error_mm=abs(z-item['z'][j])*1.e3)
        result.append(row)
    return result


def evaluate(scene,key,item,render,op):
    valid = item['in_fov']
    uv = item['pix']
    depth = key.endswith('_depth')
    observed = np.full(len(valid),np.nan)
    seen = np.full(len(valid),False)
    x,y = uv[valid].T
    if depth:
        d = render[y,x]
        seen[valid] = d!=op['invalid']
        observed[valid] = d.astype(float)*op['unit_m']
    else:
        d = render[y,x]
        seen[valid] = d<99
        observed[valid] = d
    # Reject missing depth or geometry hidden by a nearer object, never fill holes.
    oks = item['surface']&seen
    residual = np.linalg.norm(uv-item['uv'],axis=1)
    item.update(observed=observed,valid_z=seen,visible=oks,pixel_error=residual,
           cell_error_mm=1.e3*np.abs(observed-item['cell_z']),
           marker_error_mm=1.e3*np.abs(observed-item['z']))
    rows = []
    for site in SITES:
        total = scene['site']==site
        mask = total&oks
        assert not (mask&~item['line_of_sight']).any()
        hide = total&valid&~item['line_of_sight']
        blocked = Counter(item['blocker'][hide])
        rec = dict(stream=key,site=site,count=int(total.sum()),in_frame=int((total&valid).sum()),
                   hidden=int(hide.sum()),by_arm=int(sum(blocked[s] for s in ('arm','wrist','finger'))),
                   by_rail=int(blocked['rail']),by_cloth=int(blocked['cloth']),visible=int(mask.sum()),
                   missing_z=int((total&item['surface']&~seen).sum()))
        for k in ['pixel_error','cell_error_mm','marker_error_mm']:
            for tag,v in statistics(item[k][mask]).items():
                if tag!='n':
                    rec[k+'_'+tag] = v
        rows.append(rec)
    return rows


def kinematics(cfg,source,m,cal):
    from assess import target
    from geometry import load_scene
    kin = Kinematics(source)
    top = cal['kinect_top_rgb_T_bed_optical']
    head = cal['orbbec_head_rgb_T_bed_optical']
    T = np.array(cfg['devices']['orbbec_head']['mount']['T_parent_rgb'])
    truth = []
    for j,g in zip(m['j'],m['gap']):
        joints = kin.poses(j,g)
        truth.append(joints['Head_link']@T)
    assert np.array_equal(top,np.broadcast_to(top[0],top.shape))
    err = np.max(abs(head-np.asarray(truth)))
    assert err<1.e-11
    rotation = Rotation.from_matrix(head[:,:3,:3]@head[0,:3,:3].T).magnitude()
    displacement = np.linalg.norm(head[:,:3,3]-head[0,:3,3],axis=1)
    assert displacement.max()>.01
    bed,body,_ = load_scene(source)
    calf = target(source,body)
    a,b = bed['pad'].min(0),bed['pad'].max(0)
    marks = np.array([[a[0],0.,b[2]],[b[0],0.,b[2]],[*calf.xy.mean(0),calf.z.mean()],
                      m['tip'][0,:3,3],[b[0],a[1],b[2]],[b[0],b[1],b[2]]])
    maps = {}
    for dev in DEVICES:
        for kind in ['rgb','depth']:
            name = dev+'_'+kind
            op = cfg['devices'][dev][kind]
            p = transform(cal[name+'_T_optical_bed'][0],marks)
            uv = pixels(p,op)
            if dev=='kinect_top':
                assert uv[0,0]>uv[1,0] and uv[2,1]<uv[0,1] and uv[4,1]<uv[5,1]
            assert np.all(p[2:4,2]>0) and np.all(uv[2:4]>=0) and np.all(uv[2:4]<[op['width'],op['height']])
            maps[name] = uv
    return dict(T_top_change_m=0.,head_FK_max_abs=float(err),max_translation_m=float(displacement.max()),
           max_rotation_deg=float(np.rad2deg(rotation.max())),unique_head_poses=len(np.unique(head,axis=0)),
           joints=kin.names,initial_markers=['head','foot','right_calf','gripper_TCP','near_foot','far_foot'],
           bed_xyz_m=marks,initial_projected_px=maps)


def audit(dest,trial=False):
    src = teacher('tr00')
    p = directory('teacher/tr00')
    cfg = read(p/'calibration/cameras.json')
    cal = load(p/'calibration/poses.npz')
    f = load(src/'frames.npz')
    info = kinematics(cfg,read(src/'config.json'),f,cal)
    np.testing.assert_array_equal(f['tick'],cal['tick'])
    print('POSE',info['max_translation_m'],info['max_rotation_deg'],info['head_FK_max_abs'],flush=True)
    dest.mkdir(parents=True,exist_ok=True)
    ids = np.searchsorted(f['tick'],TICKS)
    np.testing.assert_array_equal(f['tick'][ids],TICKS)
    m = {k:v[ids] for k,v in f.items()}
    model = Render(src,cfg,m)
    sample = None if trial else Sample(p)
    summary,view,out,records,corners = [],[],{},{},[]
    for i,tick in enumerate(TICKS):
        for k,a in model.cal.items():
            ref = cal[k] if k.endswith('_K') else cal[k][ids]
            np.testing.assert_allclose(a,ref,atol=1.e-12,rtol=0)
        q = m['q'][i]
        buffers = model.frame(i,tick,q)
        scene = physical_scene(model,q,i)
        labels = hit_test(scene,cfg,model.cal,i)
        obs = {} if sample is None else sample.at(tick,registration=False)[0]
        if sample is not None:
            np.testing.assert_array_equal(obs['q'],q)
        records[str(tick)+'_markers'] = scene['markers']
        if i==0:
            records.update(site=scene['site'],id=scene['id'],owner=scene['owner'])
        for k,item in labels.items():
            dev,kind = k.rsplit('_',1)
            op = cfg['devices'][dev][kind]
            a = buffers[k][0]
            quality = dict(tick=tick,stream=k)
            if kind=='rgb':
                z = -model.eyes[k].pix[:,:,0]
                if sample is not None:
                    mae = float(np.mean(np.abs(obs[k].astype('f4')-a)))
                    quality['mae_8bit'] = mae
                    assert mae<8.
            else:
                z = a if sample is None else obs[k]
                np.testing.assert_array_equal(z,a)
                quality['sha256'] = hashlib.sha256(z).hexdigest()
            view.append(quality)
            corners.extend(corner_support(scene,k,item,z,op,tick))
            rows = evaluate(scene,k,item,z,op)
            held = m['ids'][i]
            hold = np.where((scene['site']=='cloth')&np.isin(scene['id'],held[held>=0]))[0]
            for r in rows:
                r.update(tick=tick,event=TITLES[i])
                if r['site']=='cloth':
                    r.update(held=len(hold),held_visible=int(item['visible'][hold].sum()),
                         held_blocker=' '.join(('visible' if item['visible'][j] else
                             ('subpixel' if item['line_of_sight'][j] else
                              (item['blocker'][j] if item['in_fov'][j] else 'offscreen'))) for j in hold))
                summary.append(r)
            for key,v in item.items():
                records[f'{tick}_{k}_{key}'] = v
            for tag in SITES:
                sel = (scene['site']==tag)&item['visible']
                for name in ['pixel_error','cell_error_mm','marker_error_mm']:
                    out.setdefault((k,tag,name),[]).extend(item[name][sel])
        print('CHECKED',tick,[(k,int(x['visible'].sum())) for k,x in labels.items()],flush=True)
    grouped = []
    for k in labels:
        for site in SITES:
            values = dict(stream=k,site=site)
            for name in ['pixel_error','cell_error_mm','marker_error_mm']:
                for metric,x in statistics(out[(k,site,name)]).items():
                    values['n' if metric=='n' else name+'_'+metric] = x
            grouped.append(values)
    table(dest/'corners.csv',corners)
    table(dest/'visible.csv',summary)
    table(dest/'projection.csv',grouped)
    table(dest/'decode.csv',view)
    dump(dest/'mounts.json',info)
    np.savez_compressed(dest/'rays.npz',**records)
    for k in labels:
        groups = [r for r in grouped if r['stream']==k]
        assert all(r['n']>0 for r in groups if r['site'] in ('finger','cloth'))
        for r in groups:
            if r['n']:
                assert r['pixel_error_max']<=.708
                assert r['cell_error_mm_p95']<(.51 if k.endswith('_depth') else .05)
    print('VISIBLE_AUDIT_OK',dest,flush=True)


if __name__=='__main__':
    import argparse
    a = argparse.ArgumentParser()
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--trial',action='store_true')
    args = a.parse_args()
    audit(args.out,args.trial)
