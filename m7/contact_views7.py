"""Link every actual closure to native-pixel sensor crops. No visibility labels.

The work point only centres a crop. Geometric scale is computed on a virtual
segment along the tool axis, with no inference about which material is visible.
"""
import argparse,csv,hashlib
from pathlib import Path
import numpy as np
from common7 import HERE,load,read,root,sha,table,digest
from geometry7 import intrinsics,pixels,transform,pose

W,H = 320,224
STREAMS = ('kinect_top_rgb','kinect_top_depth','orbbec_head_rgb','orbbec_head_depth')


def rows(p):
    with p.open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def project(tip,extrinsic,op,closure):
    # The virtual length uses the intended edge centre at X = 0, at fixed
    # tool Y. The start is on the fingertip plane, the end is on the edge.
    y = float(closure['center_y_mm'])*.001
    z = float(closure['center_depth_mm'])*.001
    local = np.array([[0,0,0],[0,y,0],[0,y,-z],[0,y,-.001]])
    xy = transform(pose(extrinsic),transform(pose(tip),local))
    assert np.min(xy[:,2])>0
    uv = pixels(xy,op)
    assert np.isfinite(uv).all()
    x0,y0 = np.clip(np.rint(uv[0]).astype(int)-[W//2,H//2],
                   [0,0],[op['width']-W,op['height']-H])
    k = intrinsics(op)
    k[:2,2] -= [x0,y0]
    return k,dict(left=int(x0),top=int(y0),width=W,height=H,
            crop_fx=k[0,0],crop_fy=k[1,1],crop_cx=k[0,2],crop_cy=k[1,2],
            center_mm=z*1000,projected_px=np.linalg.norm(uv[2]-uv[1]),
            one_mm_px=np.linalg.norm(uv[3]-uv[1]),
            delta_optical_z_mm=(xy[2,2]-xy[1,2])*1000.)


def display(path,images,rec,cfg):
    from quad7 import palette,BG,PAPER,SOFT,GOLD,LIMITS
    from replay import text
    from PIL import Image,ImageDraw
    im = Image.new('RGB',(700,714),BG)
    d = ImageDraw.Draw(im)
    first = rec[0]
    name = first['case'].upper()+' · '+first['group']
    title = '首次闭合' if first['grasp']=='1' else '二次闭合'
    text(d,20,28,f"{name}    /    {title}    /    第 {first['tick']} 步",21,PAPER,True)
    text(d,680,28,f"选定边中心深度  {first['center_mm']:+.3f} mm",17,GOLD,True,'rm')
    for i,(ch,r) in enumerate(zip(STREAMS,rec)):
        col,row = i%2,i//2
        x,y = 20+340*col,91+288*row
        view = images[ch]
        if col==1:
            op = cfg['devices'][ch.rsplit('_',1)[0]]['depth']
            view = palette(row,op['unit_m'],op['invalid'])[view]
            lo,hi = LIMITS[row]
            label = f'Z  {lo:.2f} – {hi:.2f} m'
        else:
            label = ('顶视  Kinect V2' if row==0 else '头部  Gemini 335L')+'  RGB'
        im.paste(Image.fromarray(view),(x,y))
        text(d,x,y-21,label,16,PAPER,True)
        text(d,x+W,y-21,f"{r['projected_px']:.3f} px",16,GOLD,True,'rm')
        text(d,x,y+H+17,f"原图左上角偏移   ({r['left']}, {r['top']}) px",13,SOFT)
    text(d,20,652,'每格取原分辨率的 320 × 224 像素。深度仅作伪彩预览，由青到黄逐渐变远，黑色无效。',14,PAPER)
    text(d,20,685,'黄色数字表示中心深度沿夹爪轴的理论投影长度。遮挡保留，不能据此判定被边可见。',14,GOLD)
    im.save(path,optimize=True)


def assemble(e,archive,out):
    from sample7 import Sample,directory
    out.mkdir(parents=True,exist_ok=True)
    cfg = read(e/'cameras/sample/cameras.json')
    payload,stats,src = {},[],None
    for i,r in enumerate(rows(e/'closeups/index.csv')):
        ep = 'formal/'+r['case']+'/'+r['group']
        if src!=ep:
            src = ep
            reader = Sample(directory(ep,archive),root())
        t = int(r['tick'])
        x,m = reader.at(t,registration=False)
        assert reader.cfg==cfg and m['request_tick']==t
        assert r['pose_cloth_sha256']==digest(x['q'],x['tip'],x['j'],x['gap'])
        fname = ep.replace('formal/','').replace('/','-')+'-'+r['grasp']+'.png'
        frame = {}
        idx = []
        for ch in STREAMS:
            op = cfg['devices'][ch.rsplit('_',1)[0]][ch.rsplit('_',1)[1]]
            T = x[ch+'_T_optical_bed']
            K,row = project(x['tip'],T,op,r)
            y0,x0 = row['top'],row['left']
            img = frame[ch] = x[ch][y0:y0+H,x0:x0+W].copy()
            assert img.shape[:2]==(H,W)
            for suffix,a in [('',img),('_K',K),('_T_optical_bed',T)]:
                payload.setdefault(ch+suffix,[]).append(a)
            stream = reader.info['streams'][ch]
            idx.append(dict(index=i,case=r['case'],group=r['group'],grasp=r['grasp'],tick=t,
                        stream=ch,frame=m['streams'][ch]['frame'],file=fname,
                        receipt=sha(reader.path/'capture_complete.json'),
                        original=reader.info['files'][stream['file']],
                        pixels_sha256=hashlib.sha256(img).hexdigest(),**row))
        display(out/fname,frame,idx,cfg)
        h = sha(out/fname)
        stats.extend(dict(**row,preview_sha256=h) for row in idx)
        print('CROPPED',fname,flush=True)
    np.savez_compressed(out/'pixels.npz',**{k:np.stack(v) for k,v in payload.items()})
    table(out/'views.csv',stats)


def verify(e):
    out = e/'cameras/closures'
    cfg = read(e/'cameras/sample/cameras.json')
    archive = read(e/'cameras/capture_sha256.json')['files']
    rec = rows(out/'views.csv')
    contacts = rows(e/'closeups/index.csv')
    data = load(out/'pixels.npz')
    assert all(len(a)==len(contacts) for a in data.values())
    assert len(rec)==4*len(contacts)
    active = None
    for i,r in enumerate(contacts):
        ep = 'formal/'+r['case']+'/'+r['group']
        t = int(r['tick'])
        if ep!=active:
            motion = load(e/ep/'motion.npz')
            active = ep
        j, = np.flatnonzero(motion['tick']==t)
        tip = motion['tip'][j]
        files = archive[cfg['version']+'/control/'+ep]
        four = rec[4*i:4*i+4]
        name = r['case']+'-'+r['group']+'-'+r['grasp']+'.png'
        h = sha(out/name)
        for v,ch in zip(four,STREAMS):
            assert v['stream']==ch and int(v['index'])==i
            assert all(v[n]==r[n] for n in ('case','group','grasp','tick'))
            assert int(v['frame'])*5+1440==t
            assert v['file']==name and v['preview_sha256']==h
            assert v['receipt']==files['capture_complete.json']['sha256']
            dev,kind = ch.rsplit('_',1)
            key = 'observations/'+ch+('.mp4' if kind=='rgb' else '.zst')
            assert v['original']==files[key]['sha256']
            a = data[ch][i]
            assert hashlib.sha256(a).hexdigest()==v['pixels_sha256']
            if kind=='depth':
                assert a.shape==(H,W) and a.dtype==np.uint16
            else:
                assert a.shape==(H,W,3) and a.dtype==np.uint8
            T = data[ch+'_T_optical_bed'][i]
            K,calc = project(tip,T,cfg['devices'][dev][kind],r)
            np.testing.assert_allclose(data[ch+'_K'][i],K,atol=1.e-10,rtol=0)
            for k,val in calc.items():
                assert abs(val-float(v[k]))<1.e-8
    print('SENSOR_DETAIL',len(contacts),'closures',len(rec),'native pixel windows',flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evidence',type=Path)
    p.add_argument('--archive',type=Path)
    p.add_argument('--build',action='store_true',help='Read control archive, no physics or rendering')
    a = p.parse_args()
    if a.build:
        e = a.evidence or root()/'bundle/m7/evidence'
        assemble(e,a.archive,e/'cameras/closures')
    else:
        verify(a.evidence or HERE/'evidence')
