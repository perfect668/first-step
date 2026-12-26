"""Last second before the second release. Post hoc geometry, never used for control."""
import argparse,csv
from pathlib import Path
import numpy as np
from common7 import HERE,read,load,table,TOTAL

FIELDS = ('case','group','passed','tick','time_to_open_s','phase','coverage',
          'peak_ratio','start_id','end_id','rest_mm','distance_mm')


def records(e):
    data = []
    for key in read(e/'freeze.json')['keys']:
        for group in 'ABC':
            src = e/'formal'/key/group
            info = read(src/'local.json')
            if 'S2_release' not in info:
                continue
            passed = read(src/'result.json')['passed']
            z = load(src/'local.npz')
            edges = z['S2_edges']
            a,b = np.searchsorted(z['S2_ids'],edges).T
            xyz = z['S2_xyz'].astype(float)
            rest = load(src/'mesh.npz')['rest'][z['S2_ids']].astype(float)
            flying = np.linalg.norm(xyz[:,a]-xyz[:,b],axis=2)
            relaxed = np.linalg.norm(rest[a]-rest[b],axis=1)
            ratio = flying/relaxed
            np.testing.assert_allclose(ratio,z['S2_ratio'],rtol=1.e-12,atol=1.e-12)
            coverage = load(src/'coverage.npz')['count']
            motion = load(src/'motion.npz')
            end = info['S2_release']
            assert end==int(z['S2_tick'][-1])
            for j,t in enumerate(z['S2_tick']):
                if t<end-120:
                    continue
                assert motion['tick'][t-1440]==t
                i = int(ratio[j].argmax())
                data.append(dict(case=key,group=group,passed=passed,tick=int(t),
                    time_to_open_s=(end-int(t))/120,phase=str(motion['phase'][t-1440]),
                    coverage=float(coverage[t-1440])/TOTAL,peak_ratio=float(ratio[j,i]),
                    start_id=int(edges[i,0]),end_id=int(edges[i,1]),
                    rest_mm=float(relaxed[i]*1000),distance_mm=float(flying[j,i]*1000)))
    return data


def draw(e,records):
    # Geometry draws only on the full workspace. Reading and verification use NumPy alone.
    from fig7 import Canvas,NAVY,MUTED,LINE,TEAL
    series = {}
    for r in records:
        if r['group']=='B' and r['passed']:
            series.setdefault(r['case'],[]).append(r)
    if not series:
        return
    colors = dict(zip(series,[TEAL,'#a2481e','#4d61a8','#734c91','#923452','#485b1f']))
    draw_data = [v for s in series.values() for v in s]
    c = Canvas(1610,1000)
    c.text(47,53,'网络直跑通过的回合    /    第二次松手前 1 秒',35,NAVY,True)
    c.text(1561,53,'120 Hz     ·     同步到各自的松手时刻',22,MUTED,True,'rm')
    for j,(key,col) in enumerate(colors.items()):
        x = 51+j*236
        c.line([(x,114),(x+43,114)],col,5)
        c.text(x+59,113,key.upper(),22,col,True)
    left,right = 156,1278
    c.block(32,157,1578,855)
    for name,y0,y1,field,limit in [
            ('右小腿即时覆盖率',241,438,'coverage',100),
            ('夹持邻域最大边长比',557,764,'peak_ratio',1)]:
        c.text(58,y0-49,name,25,NAVY,True)
        if field=='coverage':
            lower = min(80,5*np.floor(min(v[field]*100 for v in draw_data)/5))
            upper = 100
            labels = lambda u:f'{u:g}%'
        else:
            lower = min(1.2,np.floor(5*min(v[field] for v in draw_data))/5)
            upper = max(2.2,np.ceil(5*max(v[field] for v in draw_data))/5)
            labels = lambda u:f'{u:.2f}'
        x = lambda sec:left+(sec+1)*(right-left)
        y = lambda v:y1-(v-lower)/(upper-lower)*(y1-y0)
        for t in [-1.,-.75,-.5,-.25,0.]:
            c.line([(x(t),y0),(x(t),y1)],LINE,1)
            if field!='coverage':
                c.text(x(t),y1+40,(f'{t:.2f} s' if t else '0 s  松手'),20,MUTED,False,'mm')
        for v in np.linspace(lower,upper,5 if field=='coverage' else 6):
            c.line([(left,y(v)),(right,y(v))],LINE,1)
            c.text(left-18,y(v),labels(v),19,MUTED,False,'rm')
        for j,(k,s) in enumerate(series.items()):
            col = colors[k]
            pts = [(x(-r['time_to_open_s']),y(r[field]*limit)) for r in s]
            c.line(pts,col,4)
            p = min(range(len(s)),key=lambda i:abs(s[i]['time_to_open_s']-.5))
            for i in [p,-1]:
                c.dot(*pts[i],5,col)
            q = y0+22+min(j,5)*32
            end = s[-1][field]*limit
            text = f'{end:.2f}%' if field=='coverage' else f'{end:.3f} 倍'
            c.text(right+36,q,k.upper()+'    '+text,20,col,True)
        c.text(right+35,y0-30,'松手瞬间',18,MUTED)
    c.text(45,899,'边长比按当前材料边长除以其静止长度计算。每个时刻取与夹持点相邻的全部三角形中比值最大的一条边。',21,NAVY,True)
    c.text(45,947,'曲线按各回合实际松手时刻对齐。即时覆盖与落稳结果分开统计。边长比是仿真几何量，无法据此推断实物的拉力或损坏。',20,MUTED)
    c.save(e/'release.png')


def audit(e,write=False):
    p = e/'release.csv'
    data = records(e)
    if write:
        table(p,data,FIELDS)
        draw(e,data)
    with p.open(encoding='utf8') as f:
        stored = list(csv.DictReader(f))
    assert len(stored)==len(data)
    for k in FIELDS:
        if not data:
            break
        if isinstance(data[0][k],float):
            np.testing.assert_allclose([float(v[k]) for v in stored],[v[k]for v in data],atol=1.e-10,rtol=1.e-9)
        else:
            assert all(x[k]==str(y[k]) for x,y in zip(stored,data,strict=True))
    print('RELEASE',len(data),'physics samples')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--evidence',type=Path,default=HERE/'evidence')
    p.add_argument('--write',action='store_true')
    args = p.parse_args()
    audit(args.evidence,args.write)
