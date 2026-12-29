"""Post-hoc native sensor and jaw-plane plates for a single recorded close.
The original images, coordinate transforms and projected values are also saved.
"""
import os,argparse
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from common9 import Z,load,read,sha,array_sha,table,dump
from evaluate93 import score,GROUPS
from bench93 import contact,edge_metrics
from clips93 import read_images
from rig93 import TR,TD,HR,HD,CHANNELS
from film93 import txt
INK='#122d41'
SOFT='#4f6878'
BG='#eff3f6'
WHITE='#ffffff'
BORDER='#ccdae2'
GOOD='#08766a'
WARN='#b04435'
COL=['#f96154','#08b0a6','#5e70ec','#ffe478']
TAGS=['先验 q0','融合 q_fused','输入 q_used','真实被面']
TEXT=['#ba4037','#007c73','#414ecd','#785800']
def projection(q,T,K):
    v=(q-T[:3,3])@T[:3,:3]
    uvz=v@K.T
    assert np.all(uvz[:,2]>.005)
    return uvz[:,:2]/uvz[:,2:],uvz[:,2]

def patch(ids):
    a,b=ids
    if b-a==31:
        lo=max(0,a//31-4)
        x=np.arange(lo,min(61,a//31+6))
        y=np.arange(5)
    else:
        x=np.arange(56,61)
        y=np.arange(max(0,a%31-4),min(31,a%31+6))
    grid=x[:,None]*31+y[None,:]
    links=[]
    for seq in (grid,grid.T):
        for line in seq:links.append(line)
    return links

def false_z(z,center):
    a=np.clip((z.astype('f')*.001-center)/.28*.5+.5,0.,1.)
    lut=np.array([[252,220,129],[236,148,81],[183,77,120],[85,67,153],[32,55,115],[14,31,62]])
    out=np.stack([np.interp(a,np.arange(len(lut))/(len(lut)-1),v) for v in lut.T],2)
    out[z==0]=[9,17,24]
    return Image.fromarray(out.astype('u1'))

def fit_box(shape,target,w,h,span):
    X,Y=shape
    width=max(42.,min(X-1.,span))
    height=width*h/w
    if height>Y:height=Y-1.;width=height*w/h
    x0=float(np.clip(target[0]-width/2,0,X-width))
    y0=float(np.clip(target[1]-height/2,0,Y-height))
    return (x0,y0,x0+width,y0+height)

def zoom(pic,box,size):
    return pic.resize(size,Image.Resampling.BICUBIC,box=box)
def remap(uv,box,size):
    x0,y0,x1,y1=box
    return (uv+.5-[x0,y0])*np.array(size)/[x1-x0,y1-y0]-.5

def line(d,q,col,width=2):
    d.line([tuple(t) for t in q],fill=col,width=width,joint='curve')
def stroke(d,q,col,thick=3):
    line(d,q,INK,thick+3)
    line(d,q,col,thick)
def grid_plate(raw,pts,rect,ids):
    x=zoom(raw,rect,(394,253))
    draw=ImageDraw.Draw(x,'RGBA')
    coords=[remap(p,rect,x.size) for p in pts]
    for j in (0,2):
        for chain in patch(ids):
            line(draw,coords[j][chain],(247,62,54,125) if not j else (32,64,198,150),1)
    for j in (0,3,2):
        a,b=coords[j][ids]
        stroke(draw,[a,b],COL[j],4 if j!=3 else 6)
        for u,v in (a,b):draw.ellipse((u-4,v-4,u+4,v+4),fill=COL[j],outline=INK,width=1)
    return x

def small_chart(img,group,images,K,T,q,ids,left,top,dev):
    rgb,z=((TR,TD),(HR,HD))[dev]
    raw=Image.fromarray(images[rgb])
    uv=[projection(x,T[rgb],K[rgb])[0] for x in q]
    pd,zz=projection(q[-1],T[z],K[z])
    rp,rz=projection(q[-1],T[rgb],K[rgb])
    center=rp[ids].mean(0)
    meters=.31
    rect=fit_box(raw.size,center,394,253,meters*K[rgb][0,0]/rz[ids].mean())
    w,h=images[z].shape[::-1]
    dbox=fit_box((w,h),pd[ids].mean(0),344,253,meters*K[z][0,0]/zz[ids].mean())
    zpic=false_z(images[z],zz[ids].mean())
    depth=zoom(zpic,dbox,(344,253))
    full=raw.resize((424,239),Image.Resampling.LANCZOS)
    scale=424/raw.width
    draw=ImageDraw.Draw(full)
    draw.rectangle([v*scale for v in rect],outline='#062028',width=5)
    draw.rectangle([v*scale for v in rect],outline='#a3ffec',width=2)
    plate=grid_plate(raw,uv,rect,ids)
    depth_pen=ImageDraw.Draw(depth)
    stroke(depth_pen,remap(pd[ids],dbox,depth.size),COL[3],3)
    draw=ImageDraw.Draw(img)
    actual=dev==0 or group in ('G2','G3')
    depth_active=actual and group!='G0'
    key='顶视' if dev==0 else '头部'
    label='输入' if actual else '仅复盘'
    dlabel='输入' if depth_active else '仅复盘'
    txt(draw,left,top,key+' RGB   '+str(raw.width)+' × '+str(raw.height)+'    '+label,19,INK,True)
    txt(draw,left+442,top,'同帧局部 · 材料网格投影',19,INK,True)
    txt(draw,left+853,top,f'原生 Z   {w} × {h}    '+dlabel,19,INK,True)
    img.paste(full,(left,top+34))
    img.paste(plate,(left+442,top+27))
    img.paste(depth,(left+853,top+27))
    return dict(rgb=rgb,z=z,roi=rect,z_roi=dbox,depth_mid_m=zz[ids].mean(),
        rgb_target=np.stack([p[ids] for p in uv]),z_target=pd[ids])

def coords(q,tip,ids):
    return ((q[ids].astype('d')-tip[:3,3])@tip[:3,:3])*1000.
def probes(local):
    a,b=local
    if min(a[0],b[0])>-8. or max(a[0],b[0])<8.:return None
    return a+(b-a)*(np.array([-8,8])[:,None]-a[0])/(b[0]-a[0])
def draw_jaw(im,x,y,q,T,ids):
    d=ImageDraw.Draw(im)
    samples=[probes(coords(z,T,ids)) for z in q]
    txt(d,x,y,'闭合窗口',23,INK,True)
    txt(d,x+500,y,'工具系 · mm',19,SOFT,False,'rm')
    txt(d,x,y+37,'圆点和方块分别对应横轴 −8 和 +8 mm。',17,SOFT)
    pts=[r for r in samples if r is not None]
    points=np.concatenate([*pts,np.array([[0.,-2.,0.],[0.,2.,-12.]])])
    lower=np.array([points[:,1].min(),-points[:,2].max()])
    upper=np.array([points[:,1].max(),-points[:,2].min()])
    lens=np.maximum(upper-lower,[10,15])
    step=2 if max(lens)<=20 else 5 if max(lens)<53 else 10
    length=np.ceil(lens*1.25/(step*2))*2*step
    mid=np.rint(.5*(upper+lower)/step)*step
    lo,hi=mid-length*.5,mid+length*.5
    w,h=432,446
    def pos(a,b):return (x+51+w*(a-lo[0])/length[0],y+79+h*(hi[1]-b)/length[1])
    d.rectangle([pos(lo[0],hi[1]),pos(hi[0],lo[1])],fill='#f6f8fa',outline=BORDER)
    d.rectangle([pos(-2,12),pos(2,0)],fill='#d5f2e6')
    for j in [0,1]:
        for a in np.arange(lo[j],hi[j]+step*.1,step):
            c=('#b5c9d3' if not a else '#d6e2e8')
            if j==0:
                u,v=pos(a,lo[1]);d.line((u,v,u,y+79),fill=c,width=1)
                txt(d,u,v+18,f'{a:.0f}',15,SOFT,False,'mm')
            else:
                u,v=pos(lo[0],a);d.line((u,v,u+w,v),fill=c,width=1)
                txt(d,u-8,v,f'{a:.0f}',15,SOFT,False,'rm')
    d.rectangle([pos(-2,12),pos(2,0)],outline=GOOD,width=3)
    txt(d,x+51,y+59,'夹入量  −Z',16,SOFT)
    txt(d,x+482,y+566,'法向  Y',16,SOFT,True,'rm')
    layers=[]
    for j in (3,0,1,2):
        if samples[j] is None:continue
        points=[pos(t[1],-t[2]) for t in samples[j]]
        radius={0:9,1:7,2:4,3:12}[j]
        stroke(d,points,COL[j],3)
        for idx,(u,v) in enumerate(points):
            if j in (1,2) and np.allclose(q[0],q[j],atol=0,rtol=0):continue
            shape=(u-radius,v-radius,u+radius,v+radius)
            if idx:d.rectangle(shape,fill=COL[j],outline=INK,width=1)
            else:d.ellipse(shape,fill=COL[j],outline=INK,width=1)
        layers.append(points)
    txt(d,x+1,y+600,'绿色框内为双点几何允许区，仍须检查遮挡和歧义。',17,GOOD,True,width=515)
    return samples

def make(p,num,out):
    name=f'{p.parent.name}_{p.name}_close{num}'
    r,closes=score(p)
    c=closes[num-1]
    t=c['tick']
    ix=(t-1440)//5
    raw=p/'images'/f'{t}.zst'
    s=next(a for a in read(p/'acquire.json')['render'] if a['tick']==t)
    assert sha(raw)==s['archive']
    images=read_images(raw)
    assert s['images']=={k:array_sha(v) for k,v in images.items()}
    T={k:np.array(v) for k,v in s['T'].items()}
    cam=read(p/'camera.json')
    K={k:np.array(v) for k,v in cam['native'].items()}
    f=load(p/'frames.npz')
    est=load(p/'estimate.npz')
    j=int(est['tick'].searchsorted(t))
    assert est['tick'][j]==f['tick'][ix]==t
    q=[est[k][j] for k in ('raw','fused','used')]+[f['q'][ix]]
    tip=f['tip'][ix]
    ids=np.array(c['edge'])
    folder=out/name
    folder.mkdir(parents=True,exist_ok=True)
    for k,im in images.items():
        path=folder/(k+'.png')
        Image.fromarray(im).save(path,compress_level=5)
        np.testing.assert_array_equal(np.asarray(Image.open(path)),im)
    page=Image.new('RGB',(1824,1140),BG)
    d=ImageDraw.Draw(page)
    d.rectangle((0,0,1823,109),fill=INK)
    txt(d,34,36,'H1    /    夹口定位复核',30,WHITE,True)
    txt(d,463,36,p.parent.name.upper()+'    '+p.name+'     '+('首抓' if num==1 else '重抓'),26,'#94e1cf',True)
    txt(d,1786,36,f'{t} 步    {t/120:.3f} s      ·      目标段 {ids[0]} / {ids[1]}',23,WHITE,True,'rm')
    cv=lambda ids:' / '.join(map(str,ids)) if ids else '空'
    label=f"执行端   {cv(c['actual_ids'])}       闭合估计   {cv(c['old_ids'])}"
    if c['probe_end']:label+=f"       试提后   {cv(c['new_ids']) if c['new']!='reject' else '拒判'}"
    txt(d,36,80,label,21,WHITE,True)
    txt(d,1786,80,'真实网格只用于复核。深度按本机坐标显示，亮近暗远。',18,'#c8dbe8',False,'rm')
    d.rounded_rectangle((20,126,1253,826),14,WHITE)
    d.rounded_rectangle((1270,126,1804,826),14,WHITE)
    views=[small_chart(page,p.name,images,K,T,q,ids,38,155+i*308,i) for i in range(2)]
    for i,x in enumerate((48,245,490,710)):
        d.ellipse((x,776,x+17,793),fill=COL[i],outline=INK,width=1)
        txt(d,x+27,785,TAGS[i],18,TEXT[i],True)
    txt(d,1229,785,'局部网格显示先验与输入，黄色标出真实目标段。',16,SOFT,False,'rm',376)
    dots=draw_jaw(page,1287,157,q,tip,ids)
    d.rounded_rectangle((20,842,1804,1120),14,WHITE)
    columns=['闭合时刻','中点距离','高度偏差','进爪偏差','法向偏差','边方向角','最浅夹入','最大法向距离','余量']
    positions=[50,444,632,829,1026,1209,1399,1621,1770]
    for k,(a,b) in enumerate(zip(columns,positions)):
        txt(d,b,872,a,19,SOFT,True,'rm' if k else 'lm')
    d.line((48,897,1774,897),fill=BORDER,width=2)
    rows=[]
    for k,node in enumerate(q):
        m=edge_metrics(node,q[-1],ids,tip)
        slot=contact(node,ids,tip)
        rows.append(dict(name=TAGS[k],points=dots[k],**m,**slot))
        vals=[f"{m['midpoint']:.2f}",f"{m['height']:+.2f}",f"{m['approach']:+.2f}",f"{m['normal']:+.2f}",
              f"{m['angle']:.2f}°"] if k!=3 else ['—']*5
        vals.extend([f"{slot['min_mm']:+.2f}",f"{slot['offset_mm']:.2f}",f"{slot['margin_mm']:+.2f}"] if slot['span'] else ['未跨双点']*3)
        y=920+k*41
        txt(d,50,y,TAGS[k],20,TEXT[k],True)
        for n,sx in enumerate(vals):
            col=INK
            if n==7:col=GOOD if slot.get('margin_mm',-1)>=0 else WARN
            txt(d,positions[n+1],y,sx,20,col,True,'rm')
    txt(d,50,1090,'距离单位为毫米。偏差取估计减真实值，余量为 0–12 mm 夹入和 ±2 mm 法向窗口中最小的剩余距离。负数表示至少一个样点越界。',17,SOFT)
    page.save(out/(name+'.png'))
    dump(folder/'evidence.json',dict(scene=r['key'],group=p.name,grasp=num,tick=t,tip=tip,target=ids,source=s['images'],
        native=cam,poses=T,views=views,measurements=rows,episode=sha(p/'complete.json'),
        png={f.name:sha(f) for f in folder.glob('*.png')}))
    print('plate',name,t,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('key')
    p.add_argument('group',choices=GROUPS)
    p.add_argument('grasp',choices=[1,2],type=int)
    p.add_argument('--dev',action='store_true')
    a=p.parse_args()
    assert a.key in (['tr00'] if a.dev else [r['id'] for r in read(Z/'placements.json')['rows']])
    make(Z/('dev/gpilot' if a.dev else 'formal')/a.key/a.group,a.grasp,Z/('preview' if a.dev else 'overlays'))
