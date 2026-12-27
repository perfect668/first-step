"""Two real RGB exposures and a visibility diagnosis. No auxiliary input to the model."""
from film8 import *
import argparse
from geometry7 import pixels, transform

HEAD='orbbec_head_rgb'

def window(img,uv,size):
    w,h=size
    x,y=uv
    a=int(np.clip(np.rint(x-w/2),0,img.shape[1]-w))
    b=int(np.clip(np.rint(y-h/2),0,img.shape[0]-h))
    return Image.fromarray(img[b:b+h,a:a+w]).resize((520,260),Image.Resampling.LANCZOS)

def pair(take,tick,out,slug,write_original=False):
    i=(tick-take.r['first'])//5
    key=take.r['episode']
    reader=Sample(take.path)
    tag=load(R/'visibility'/f"{take.r['idx']:03d}.npz")
    assert tick==tag['tick'][i]==reader.index[TOP+'_tick'][i]==reader.index[HEAD+'_tick'][i]
    assert tick==take.m['tick'][i]
    top,head=tag['tag'][i]==0
    first,second=neighborhoods(take.r)
    item=next((k for k in (first,second) if k['tick']==tick),None)
    border=np.unique(np.concatenate([take.mesh[k] for k in ('near','foot','head','far')]))
    focus=take.m['tip'][i,:3,3]
    bound=np.asarray(item['ids'] if item else [],int)
    if len(bound):focus=take.q[i,bound].mean(0)
    q=take.q[i]
    p=take.xyz[i]
    label='本帧全被边'
    sel=border
    suffix='窗口对准夹爪的工具中心'
    if item and len(bound):
        sel=np.where(item['near'])[0]
        label='第'+('一' if item['grasp']==1 else '二')+'次抓取邻域'
        suffix='窗口对准绑定中心，统计材料平面半径 60 mm 内的点'
    elif item:suffix='本次夹空，无真实抓点。窗口对准夹爪的工具中心'
    a=int(top[sel].sum())
    b=int((~top[sel]&head[sel]).sum())
    c=int((~top[sel]&~head[sel]).sum())
    assert a+b+c==len(sel)
    measures=dict(episode=key,tick=int(tick),frame=int(i),phase=str(take.m['phase'][i]),
            count=len(sel),top=a,head_only=b,neither=c,head=int(head[sel].sum()),
            ids=bound.tolist(),area=label,centre_m=focus.tolist(),
            error_mm=float(1000*np.linalg.norm(q[sel]-p[sel],axis=-1).mean()))
    im=Image.new('RGB',(1920,1120),BG)
    d=ImageDraw.Draw(im)
    d.rectangle((0,0,1919,95),fill=INK)
    d.rounded_rectangle((40,22,117,73),10,fill='#bbf3df')
    number(d,78,48,'M8',29,INK,True,'mm')
    put(d,142,43,'同一时刻的双相机视野',35,PAPER,True)
    put(d,600,45,take.label,23,'#e1eaf1')
    put(d,1535,43,PHASE[measures['phase']],30,'#bbf3df',True,'rm')
    number(d,1878,49,f'TICK {tick}     /     {(tick-1440)/120:.2f} s',23,PAPER,True,'rm')
    for x,xx,title,device,stream,tagline in [(40,40,'顶视','Kinect V2',TOP,'模型输入'),(984,1360,'头部','Gemini 335L',HEAD,'仅用于诊断')]:
        raw=reader.picture(stream,i)
        m=reader.pose[stream+'_T_optical_bed'][i]
        dev=reader.cfg['devices'][stream[:-4]]['rgb']
        uv=pixels(transform(m,focus),dev)
        valid=(uv>=0).all() and (uv<np.array([raw.shape[1],raw.shape[0]])).all()
        measures[stream]=dict(pixel=uv.tolist(),in_view=bool(valid),rgb=hashlib.sha256(raw).hexdigest(),
                shape=list(raw.shape),file=reader.info['streams'][stream]['file'])
        if write_original:
            if stream==TOP:np.testing.assert_array_equal(raw,np.asarray(Image.open(A/'check_4175.png')))
            else:Image.fromarray(raw).save(out/'head-4175.png')
        put(d,x,135,title,26,INK,True)
        number(d,x+78,138,device,25,TRUTH if x==40 else EST)
        put(d,x+896,135,f'{raw.shape[1]} × {raw.shape[0]}     /     {tagline}',20,MID,False,'rm')
        im.paste(Image.fromarray(raw).resize((896,504),Image.Resampling.LANCZOS),(x,166))
        put(d,xx,714,title+'局部',22,INK,True)
        if valid:
            number(d,xx+520,717,f'u = {uv[0]:.1f}      v = {uv[1]:.1f}   px',19,MID,False,'rm')
            im.paste(window(raw,uv,(260,130)),(xx,746))
        else:
            panel(d,xx,746,520,260)
            put(d,xx+260,875,'中心在视野外',24,MID,False,'mm')
    panel(d,596,702,728,304,10)
    put(d,628,742,label,24,INK,True)
    put(d,1290,743,f'共 {len(sel)} 个材料点',20,MID,False,'rm')
    pos=628
    cols=[TRUTH,EST,'#9ba9bb']
    for j,(k,v,color) in enumerate(zip(('顶视可见','仅头部可见','两者均不可见'),(a,b,c),cols)):
        x=628+j*224
        d.rectangle((x,795,x+12,807),fill=color)
        put(d,x+23,800,k,19,INK)
        number(d,x,851,str(v),36,color if j<2 else OBS)
        right=pos+660*v/len(sel)
        if right>pos:d.rectangle((round(pos),893,round(right),912),fill=color)
        pos=right
    put(d,628,957,'同编号顶点的平均误差',20,MID)
    number(d,1290,960,f"{measures['error_mm']:.2f}  mm",27,ORANGE,True,'rm')
    put(d,40,1069,suffix,20,MID)
    put(d,1880,1069,'连续射线判断可见性     /     画面无法证明夹持成功',20,MID,False,'rm')
    im.save(out/(slug+'-pair.jpg'),quality=94,subsampling=0)
    dump(out/(slug+'-pair.json'),measures)
    return measures

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('pool',choices=['demo','validation','comparison'])
    a.add_argument('episode')
    a.add_argument('--out',required=True,type=Path)
    a.add_argument('--source',type=Path)
    a.add_argument('--name',default='demo')
    a.add_argument('--tick',type=int,default=4175)
    a.add_argument('--preview',action='store_true')
    z=a.parse_args()
    z.out.mkdir(exist_ok=True,parents=True)
    print(pair(Take(z.pool,z.episode,z.source,z.preview),z.tick,z.out,z.name))
