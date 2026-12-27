"""Same-scale views of every attempted second close, including misses.

Reproject the already frozen evidence on the original RGB. No new prediction,
controller call or fitted parameter. The crops are for manual review only.
"""
import hashlib, math
from film8 import Sample, camdir, load, read, rows, project, A, R, TOP, dump
from charts8 import title, panel, put, number, line, MID, SEA, INK, SLATE, RUST
from PIL import Image, ImageDraw
import numpy as np

GT='#007766'
RGB='#233bed'
W=260
H=164

def edge(d,points,color,r):
    ends=np.asarray(points).round().astype(int)
    a,b=map(tuple,ends[[0,2]])
    d.line((a,b),'white',7)
    d.line((a,b),color,4)
    x,y=ends[1]
    d.ellipse((x-r-2,y-r-2,x+r+2,y+r+2),'white')
    d.ellipse((x-r,y-r,x+r,y+r),color)
    if r>4:d.ellipse((x-r+3,y-r+3,x+r-3,y+r-3),'white')

def sheet(src=None,out=None):
    src=src or R/'comparison'
    out=out or A/'figures'
    out.mkdir(exist_ok=True,parents=True)
    audit=rows(src/'edge_attempts.csv')
    data=load(src/'edge_witness.npz')
    rig=read(A/'calibration.json')
    K=np.asarray(rig['K'])
    T=np.linalg.inv(rig['T_bed_optical'])
    log=[r for r in audit if r['grasp']=='2']
    items=[r for r in log if r['attempted']=='1']
    assert len(log)==18 and len(items)==(data['grasp']==2).sum()
    height=248+math.ceil(len(items)/3)*327+139
    im,d=title(height,'二次闭合瞬间，原动作瞄准的被边在哪里','顶视原图局部   /   保留夹空   /   同一放大比例',False)
    for x,c,s in [(63,GT,'真值材料边'),(294,RGB,'单图预测材料边')]:
        line(d,x,151,x+50,151,c,4)
        put(d,x+65,149,s,21,INK,True)
    put(d,615,149,'每组左侧为原始画面，右侧显示同编号边的投影。圆点标记中点。',22,SLATE)
    misses=sum(a['status']=='miss' for a in items)
    put(d,63,201,f'18 回合   /   {len(items)-misses} 次绑定   /   {misses} 次夹空   /   {len(log)-len(items)} 回合未执行第二次闭合',20,MID)
    report=[]
    for j,r in enumerate(items):
        t=int(r['tick'])
        i=(t-1440)//5
        case=Sample(camdir(r['episode']))
        k,=np.flatnonzero((data['idx']==int(r['idx']))&(data['grasp']==2))
        assert case.index[TOP+'_tick'][i]==t==data['tick'][k]
        assert np.allclose(case.pose[TOP+'_T_optical_bed'][i],T,rtol=0,atol=1e-9)
        frame=case.picture(TOP,i)
        q=data['edge_m'][k]
        assert q.shape==(2,2,3)
        tri=np.stack((q[:,0],q.mean(1),q[:,1]),1)
        uv,z=project(tri,K,T)
        np.testing.assert_allclose(uv[:,1],data['uv'][k],rtol=0,atol=1e-7)
        origin=np.rint(uv[0,1]-np.array([W,H])/4).astype(int)
        ux,uy=origin
        crop=frame[uy:uy+H//2,ux:ux+W//2]
        assert crop.shape==(H//2,W//2,3) and z.min()>0
        patch=Image.fromarray(crop).resize((W,H),Image.Resampling.LANCZOS)
        marked=patch.copy()
        plot=ImageDraw.Draw(marked)
        coords=(uv-origin+.5)*2-.5
        inside=(coords>=0)&(coords<np.array([W,H]))
        for a,c,size in [(0,GT,6),(1,RGB,3)]:edge(plot,coords[a],c,size)
        x,y=40+j%3*579,237+j//3*327
        panel(d,x,y,562,311)
        status='绑定' if r['status']=='bound' else '夹空'
        number(d,x+17,y+28,r['scene'].upper()+'  /  '+r['group'],22,INK,True)
        number(d,x+165,y+28,'TICK '+str(t),18,MID)
        put(d,x+544,y+26,status,21,SEA if status=='绑定' else RUST,True,'rm')
        im.paste(patch,(x+16,y+54))
        im.paste(marked,(x+286,y+54))
        for dx,lab,value in [(19,'中点误差 mm',f"{float(r['mean']):.2f}"),
                             (204,'投影差 px',f"{float(r['px_shift']):.2f}"),
                             (373,'捕获余量 mm',f"{float(r['margin_mm']):+.3f}" if r['margin_mm'] else '—')]:
            put(d,x+dx,y+244,lab,17,MID)
            number(d,x+dx,y+280,value,26,RUST if value.startswith('-') else INK,True)
        report.append(dict(episode=r['episode'],tick=t,frame=i,ids=data['ids'][k].tolist(),
                     rgb_sha256=hashlib.sha256(frame).hexdigest(),crop=[int(ux),int(uy),W//2,H//2],
                     truth=uv[0].tolist(),estimate=uv[1].tolist(),all_inside=bool(inside.all())))
    put(d,53,height-103,'只在此图中按真值中点截取 130 × 82 像素，放大 2 倍。预测模型用的是统一中心方窗。遮挡位置也绘制投影。',20,MID)
    put(d,53,height-57,'中点误差按三维距离计算。捕获余量来自原夹爪几何判定，负值表示超出判定窗口。两者均不能代表接触力。',20,MID)
    assert all(r['all_inside'] for r in report)
    im.save(out/'contacts.jpg',quality=94,subsampling=0)
    dump(out/'contacts.json',report)
    print('CONTACTS_OK',len(report),misses,flush=True)

if __name__=='__main__':sheet()
