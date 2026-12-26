"""Metric slices across each observed M7 closure, including failed attempts.

Generate on the asset server with --render. All numeric checks also work
from the portable review with NumPy only.
"""
from pathlib import Path
import csv,argparse
import numpy as np
from common7 import HERE,load,read,digest,sha,table,root

XPOS = (-8.,0.,8.)
KEYS = ('minus','center','plus')


def rows(p):
    with p.open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def slice_at(tri,x):
    """Segments at tool X=x, with axes (-Z, Y), in millimetres."""
    a = np.asarray(tri,dtype=float).reshape(-1,3,3)
    b = np.roll(a,-1,axis=1)
    mask = (a[:,:,0]<x)!=(b[:,:,0]<x)
    assert np.isin(mask.sum(1),[0,2]).all()
    a,b = a[mask],b[mask]
    p = a+(x-a[:,0:1])/(b[:,0:1]-a[:,0:1])*(b-a)
    return (p[:,[2,1]]*[-1.,1.]).reshape(-1,2,2)


def fingers(cfg):
    from assets import visuals
    from motion import Kinematics
    from screen import Entry
    kin = Kinematics(cfg)
    entry = Entry(cfg,kin)
    cuts = {}
    try:
        for k,v,_ in visuals(kin.r):
            if k in ('R_gripper_link1','R_gripper_link2'):
                T = entry.base[k]
                tri = (v.reshape(-1,3)@T[:3,:3].T+T[:3,3])*1000.
                for pos,name in zip(XPOS,KEYS):
                    cuts[name+'_'+k[-1]] = slice_at(tri,pos)
    finally:
        entry.close()
    assert len(cuts)==6
    return cuts


def encounters(e):
    faces = load(e/'regions.npz')['faces']
    for r in rows(e/'grasp_depth.csv'):
        src = e/'formal'/r['case']/r['group']
        t = int(r['tick'])
        st = load(src/'motion.npz')
        mesh = load(src/'contacts.npz')
        j, = np.flatnonzero(st['tick']==t)
        k, = np.flatnonzero(mesh['tick']==t)
        q,T = mesh['q'][k],st['tip'][j]
        assert abs(st['gap'][j]-.004)<1.e-8
        events = [v for v in read(src/'events.json') if v['event']=='close']
        close = events[int(r['grasp'])-1]
        assert close['tick']==t
        np.testing.assert_array_equal(T,close['T'])
        sig = digest(q,T,st['j'][j],st['gap'][j])
        item = dict(case=r['case'],group=r['group'],grasp=r['grasp'],tick=t,
                    pose_cloth_sha256=sig,chosen_ids=r['intended_ids'],actual_ids=r['ids'],
                    held=r['held'],method=r['method'])
        coords = (q.astype(float)-T[:3,3])@T[:3,:3]*1000.
        a,b = coords[list(map(int,r['intended_ids'].split()))]
        cuts = {}
        margin = []
        for pos,name in zip(XPOS,KEYS):
            ratio = (pos-a[0])/(b[0]-a[0])
            assert 0.<=ratio<=1.
            _,y,z = a+ratio*(b-a)
            depth = float(-z)
            assert abs(depth-float(r['intended_'+name+'_mm']))<1.e-8
            item[name+'_depth_mm'] = depth
            item[name+'_y_mm'] = float(y)
            clearance = min(depth,12.-depth,2.-abs(y))
            if pos!=0:
                margin.append(clearance)
            item[name+'_clearance_mm'] = float(clearance)
            cuts[name] = slice_at(coords[faces],pos)
            points = cuts[name].reshape(-1,2)
            assert np.linalg.norm(points-[depth,y],axis=1).min()<1.e-7
        item['margin_mm'] = float(min(margin))
        assert abs(item['margin_mm']-float(r['intended_margin_mm']))<1.e-8
        # The present M7 batch had no captures on another edge or vertex.
        # Retain the distinction when reviewing any later rerun.
        if r['held']=='True' and r['ids']==r['intended_ids'] and r['method']=='linear_edge':
            assert item['margin_mm']>=0
        yield item,cuts,dict(q=q,tip=T,j=st['j'][j],gap=st['gap'][j])


def shot(room,data):
    from film7 import Views
    # High-resolution rendering of the same auxiliary diagnostic camera as
    # the film. This frame is not used as an observation in either device.
    from shots import paint,raster,ortho,DETAIL
    from render import blanket
    m = {k:v[None] for k,v in data.items() if k!='q'}
    camera = Views(room,m,small=(900,522))
    cloth = blanket(room,data['q'])
    full,hand = camera.rig.world(0)
    shadow = camera.main.shadow.copy()
    for obj in [cloth]+full:
        raster(camera.main,obj,camera.main.cache,shadow,1)
    T = data['tip']
    eye = np.array(DETAIL['eye'])
    dot = eye@T[:3,1]
    eye -= np.clip((abs(dot)-.75)*2.,0.,.60)*dot*T[:3,1]
    view = camera.close
    center = T[:3,3]-.032*T[:3,2]
    view.cam = ortho(eye,center,view.w,view.h,DETAIL['span'])
    return paint(view,[camera.floor]+room.frame+room.person+[cloth]+hand,shadow,True)

def draw(path,item,cuts,fingers,photo,groups):
    from fig7 import Canvas,NAVY,TEAL,MUTED,RED
    from grip_plot7 import panel,ORANGE
    from PIL import Image
    c = Canvas(1640,1248)
    held = item['held']=='True'
    ok = item['margin_mm']>=0
    color = TEAL if held else RED
    t = item['tick']
    slug = item['case'].upper()+'   /   '+' · '.join(groups)
    title = '首次闭合' if item['grasp']=='1' else '二次闭合'
    c.text(30,48,slug+'      '+title,34,NAVY,True)
    c.text(1608,48,f'H1    /    物理步  {t}    /    {t/120:.3f} s',23,MUTED,True,'rm')
    c.im.paste(photo.resize((1800,1044),Image.Resampling.LANCZOS),(60,184))
    c.block(950,92,1610,614)
    c.text(976,137,'          '.join(['选定材料边',item['chosen_ids'].replace(' ',' – ')]),25,NAVY,True)
    c.block(1438,112,1580,162,color,6)
    status = '夹空' if not held else ('双点绑定' if item['method']=='linear_edge' else '单点绑定')
    c.text(1509,137,status,21,'white',True,'mm')
    c.line([(976,178),(1580,178)])
    for x,title in zip((978,1264,1420,1579),('截面 X','深度 −Z','横向 Y','截面余量')):
        c.text(x,212,title,21,MUTED,False,'lm' if x==978 else 'rm')
    for i,(pos,name) in enumerate(zip(XPOS,KEYS)):
        y = 260+50*i
        c.text(978,y,['−8   检测','  0   中心','+8   检测'][i],21,NAVY,True)
        for x,term in zip((1264,1420,1579),('depth','y','clearance')):
            v = item[name+'_'+term+'_mm']
            col = RED if (v<0 if term!='y' else abs(v)>2.) else NAVY
            c.text(x,y,f'{v:+.3f}',24,col,term=='depth','rm')
    c.line([(976,397),(1580,397)])
    c.text(978,441,'两处检测点的最小余量',22,NAVY,True)
    c.text(1579,441,f"{item['margin_mm']:+.3f} mm",31,TEAL if ok else RED,True,'rm')
    marks = [s for s,k in zip(('−8','+8'),('minus','plus')) if item[k+'_clearance_mm']<0]
    if marks:
        msg = 'X = '+' 和 '.join(marks)+' mm 处的被边在夹口外。'
    elif held:
        msg = '两点均在夹口内，仍需另查碰撞与局部拉伸。'
    else:
        msg = '两点均在夹口内，但没有形成有效绑定。'
    c.text(978,497,msg,21,NAVY)
    c.text(978,544,'上表单位为毫米。深度为负表示尚未越过指尖。',20,MUTED)
    c.text(978,578,'中心截面辅助读图。双点判定检查两侧的采样线。',20,MUTED)
    c.text(30,659,'沿被边的三个截面',26,NAVY,True)
    c.block(469,648,493,669,'#191e25',3)
    c.text(504,659,'夹指 CAD',20,NAVY)
    c.line([(666,659),(707,659)],ORANGE,5)
    c.dot(687,659,6,ORANGE)
    c.text(723,659,'被面与选定边',20,NAVY)
    c.line([(944,647),(944,657)],TEAL,3)
    c.line([(944,662),(944,672)],TEAL,3)
    c.text(958,659,'指尖入口',20,NAVY)
    c.text(1608,659,'网格 1 mm    ·    向右为夹入方向',20,MUTED,False,'rm')
    for i,(pos,name) in enumerate(zip(XPOS,KEYS)):
        x,y = 30+532*i,704
        c.block(x,y,x+516,y+445)
        c.text(x+13,y+27,['检测点   X = −8 mm','中心   X = 0 mm','检测点   X = +8 mm'][i],20,NAVY,True)
        edge = [item[name+'_depth_mm'],item[name+'_y_mm']]
        col = RED if item[name+'_clearance_mm']<0 else TEAL
        c.text(x+501,y+27,f'{edge[0]:+.3f} mm',21,col,True,'rm')
        walls = [fingers[name+'_'+str(j)] for j in [1,2]]
        panel(c,x+8,y+49,walls,cuts[name],edge)
    c.text(31,1180,'上图由闭合当步的关节和被面重新渲染。下图按实际夹爪坐标切取网格，指间距 4 mm。橙线粗细不代表被子的厚度。',20,MUTED)
    c.text(31,1216,'截面余量取到指尖入口、12 mm 判定上限与两侧指面的最小有符号距离。该几何检查无法测得滑移、抓持力和材料破坏。',20,MUTED)
    c.im.resize(c.size,Image.Resampling.LANCZOS).save(path,quality=94,subsampling=0,optimize=True)


def combine(e):
    groups = {}
    for item,cuts,data in encounters(e):
        key = (item['case'],item['grasp'],item['tick'],item['pose_cloth_sha256'],
               item['chosen_ids'],item['actual_ids'],item['method'])
        groups.setdefault(key,[]).append((item,cuts,data))
    for entries in groups.values():
        gs = ''.join(u[0]['group'] for u in entries)
        row,_,_ = entries[0]
        name = row['case']+'-'+gs+'-'+row['grasp']+'.jpg'
        yield name,gs,entries


def verify(e,render=False,o=None):
    out = e/'closeups'
    if render:
        from film7 import room_for
        out.mkdir(exist_ok=True)
        f = fingers(read(o/'teacher/tr00/config.json'))
    else:
        f = load(out/'sections.npz')
    old = load(e/'development/pinch.npz')
    for a,b in zip(('left','right'),('center_1','center_2')):
        np.testing.assert_allclose(old[a],f[b],atol=1.e-7)
    records = []
    seen = set()
    for name,gs,entries in combine(e):
        path = out/name
        item,cuts,data = entries[0]
        if render:
            room = room_for(o/'formal'/item['case']/item['group'])
            photo = shot(room,data)
            draw(path,item,cuts,f,photo,gs)
            print('DETAIL',name,flush=True)
        assert path.name not in seen
        seen.add(path.name)
        h = sha(path)
        for row,cut,_ in entries:
            for k in KEYS:
                key = name[:-4]+'_'+k
                if render:
                    f[key] = cut[k]
                else:
                    np.testing.assert_allclose(f[key],cut[k],atol=1.e-7)
            records.append(dict(**row,file=name,sha256=h))
    if render:
        np.savez_compressed(out/'sections.npz',**f)
        table(out/'index.csv',records)
    else:
        saved = rows(out/'index.csv')
        assert {p.name for p in out.glob('*.jpg')}==seen
        assert len(f)==6+3*len(seen)
        assert len(saved)==len(records)==len(rows(e/'grasp_depth.csv'))
        for r,s in zip(records,saved):
            assert set(r)==set(s)
            for field,value in r.items():
                if isinstance(value,float):
                    assert abs(value-float(s[field]))<1.e-7
                else:
                    assert str(value)==s[field]
    print('CLOSURES',len(records),'unique views',len(seen),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence',type=Path)
    parser.add_argument('--render',action='store_true',help='Regenerate from server assets and recorded events')
    args = parser.parse_args()
    if args.render:
        o = root()
        verify(args.evidence or o/'bundle/m7/evidence',True,o)
    else:
        verify(args.evidence or HERE/'evidence')
