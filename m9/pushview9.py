"""Slow comparison of the *executed* first paired push. Offline display only."""
import os,math,argparse
import multiprocessing as mp
from PIL import Image,ImageDraw
import numpy as np
from common9 import Z,read,dump,load,sha
from clock7 import unpack
from film7 import room_for,encoder,probe
from appearance7 import Rig
from shots import raster,paint
from render import View,blanket,ortho,flat
from replay import box,text
from queue9 import lock
from film9 import INK,INK2,W,DIM,GRN,GOLD,FG
from impact9 import compare

S=(922,526)
START=2170
FIRST=START-30
LAST=START+300
CASE='m9_00'
GROUP='B'
SUFFIX='m9_00_edge'
SITES=np.arange(1863,1869)
PATHS=[Z/t/CASE/GROUP for t in ('normal','disturb')]
OUT=Z/'media/disturb'
SEL=slice(FIRST-1440,LAST-1440+1)
TICKS=np.arange(FIRST,LAST+1)
EYE=[1.,-.75,.68]

def measure():
    a,b=[read(Z/'measures'/p.relative_to(Z)/'report.json')['episode'] for p in PATHS]
    r,series=compare(a,b)
    assert r['finished'] and r['origin_tick']==START and r['pushed_ticks']==30
    push=read(PATHS[1]/'push.json')
    assert push['spec']['ids']==list(SITES)
    q=[unpack(p/'q120.zst')[SEL].copy() for p in PATHS]
    pos=np.array([x[:,SITES] for x in q])
    delta=(pos[1]-pos[0])*1000
    norm=np.linalg.norm(delta,axis=2).mean(axis=1)
    z=delta[:,:,2].mean(axis=1)
    np.testing.assert_allclose(norm[30:],series['patch'][:len(norm)-30],atol=2.e-5)
    np.testing.assert_allclose(z[30:],series['axial'][:len(z)-30],atol=2.e-5)
    assert np.all(delta[:31]==0.)
    load_N=np.zeros(len(norm));stroke=np.zeros(len(norm))
    for track in push['trace']:
        i=track['tick']-FIRST
        load_N[i]=sum(track['load_N'])
        stroke[i]=track['stroke']*1000
    return dict(sites=SITES,positions_m=pos,mean_separation_mm=norm,vertical_mm=z,load_N=load_N,
           surface_travel_mm=stroke,first=FIRST,last=LAST,origin=START,after=START+30,
           step_hz=120,display_hz=24,paired_push=True,group=GROUP,case=CASE,
           source=[{k:sha(p/k) for k in ('q120.zst','motion.npz','push.json','complete.json')} for p in PATHS])

def setup(u):
    global store
    os.nice(5)
    room=room_for(PATHS[0])
    motions=[load(p/'motion.npz') for p in PATHS]
    meshes=[unpack(p/'q120.zst')[SEL].copy() for p in PATHS]
    rigs=[Rig(room,x['j'][SEL],x['gap'][SEL]) for x in motions]
    for m in motions:np.testing.assert_array_equal(m['tick'][SEL],TICKS)
    cam=View(room,S,'grasp',override=dict(center=[0.,0.,.8],span=.64,eye=EYE))
    floor=flat(box([0,0,-.07],[18,18,.14]),[222,230,234])
    # A shared moving camera follows the unforced edge, in the original world.
    # The two pictures at a given time always use the exact same projection.
    target=u['positions_m'][0].mean(axis=1)
    avg=np.pad(target,((8,8),(0,0)),mode='edge')
    center=np.array([avg[i:i+17].mean(axis=0) for i in range(len(target))])
    store=(u,room,meshes,rigs,cam,floor,center)

def photos(i):
    u,room,meshes,rigs,cam,floor,center=store
    cam.cam=ortho(EYE,center[i]+np.array([0.,0.,.035]),cam.w,cam.h,.64)
    out=[]
    for j,f in enumerate(rigs):
        full,hand=f.world(i)
        q=meshes[j][i]
        c=blanket(room,q)
        shadow=cam.shadow.copy()
        for obj in [c,*full]:raster(cam,obj,cam.cache,shadow,1)
        im=paint(cam,[floor]+room.frame+room.person+[c]+full,shadow,True)
        pts=(q[SITES]@cam.cam[:2,:3].T+cam.cam[:2,3])/cam.aa
        assert pts.min()>9 and np.all(pts.max(axis=0)<np.array(S)-9)
        draw=ImageDraw.Draw(im)
        color=[GRN,GOLD][j]
        line=[tuple(x) for x in pts]
        draw.line(line,INK,6)
        draw.line(line,color,3)
        for x,y in line:
            draw.ellipse((x-7,y-7,x+7,y+7),fill=color,outline=INK,width=3)
        out.append(im)
    return out

def trace(d,u,i):
    vals=[u['mean_separation_mm'],u['vertical_mm']]
    high=10*math.ceil((max(q.max() for q in vals)+1)/10)
    low=10*math.floor((min(q.min() for q in vals)-1)/10)
    scale=10*max(1,round((high-low)/70))
    x=lambda j:int(round(625+j/(len(TICKS)-1)*1220))
    y=lambda v:int(round(990-(v-low)/(high-low)*210))
    d.rectangle((x(30),780,x(60),990),fill='#33505a')
    for v in range(int(low),int(high)+1,scale):
        d.line((625,y(v),1845,y(v)),'#6c8e97' if v==0 else '#34505f',1)
        text(d,607,y(v),str(v),17,DIM,False,'rm')
    for j in (0,30,60,90,150,210,270,330):
        text(d,x(j),1012,f'{(j-30)/120:g}',18,DIM,False,'mm')
    d.line((x(i),780,x(i),990),W,2)
    for data,col in zip(vals,(GOLD,GRN)):
        coords=[(x(j),y(q)) for j,q in enumerate(data[:i+1])]
        if len(coords)>1:d.line(coords,col,4)
        a,b=coords[-1]
        d.ellipse((a-6,b-6,a+6,b+6),fill=col)
    for t,word,col,val in [(623,'三维间距',GOLD,vals[0][i]),(993,'沿 Z 的有符号差',GRN,vals[1][i])]:
        d.line((t,744,t+40,744),col,6)
        text(d,t+55,743,word+f'   {val:.2f} mm',23,col,True)
    text(d,1846,743,'两条轨迹配对，六点分别计算后取均值',19,DIM,False,'rm')
    text(d,1848,1053,'相对施扰起点的仿真时间  /  s',19,FG,False,'rm')

def build(i):
    tick=int(TICKS[i]);dt=(tick-START)/120
    u=store[0]
    im=Image.new('RGB',(1920,1080),INK)
    d=ImageDraw.Draw(im)
    text(d,32,44,'M9-00    /    乙',29,GRN,True)
    text(d,290,44,'推面上移 50 mm，被边实际移动了多少？',34,W,True)
    text(d,1887,44,f'物理步 {tick}      {dt:+.3f} s       5 倍慢放',25,W,True,'rm')
    d.line((32,88,1887,88),'#547582',2)
    state='尚未施扰' if tick<=START else '推面上移中' if tick<=START+30 else '施扰已结束'
    for j,pic in enumerate(photos(i)):
        x=26+946*j
        im.paste(pic,(x,154))
        text(d,x+6,122,['无扰','受扰'][j],27,[GRN,GOLD][j],True)
        text(d,x+96,122,'脚端自由边 1863 至 1868 号材料点',21,FG)
        text(d,x+913,122,['正常执行',state][j],23,[GRN,GOLD][j],True,'rm')
    d.rounded_rectangle((26,709,522,1037),10,fill=INK2)
    text(d,52,746,'外部推面',25,W,True)
    text(d,490,746,'沿床坐标 +Z',21,DIM,False,'rm')
    text(d,52,808,'行程',23,FG)
    travel=u['surface_travel_mm'][i]
    text(d,490,808,f'{travel:.2f} mm' if START<tick<=START+30 else '未作用',28,GOLD,True,'rm')
    text(d,52,860,'合力',23,FG)
    text(d,490,860,f"{u['load_N'][i]:.4f} N",28,GOLD,True,'rm')
    d.line((52,904,491,904),'#466573',1)
    text(d,52,949,'推面只能向上托，不能拉住被子。',21,DIM)
    text(d,52,994,'推面行程与被边的上移量分别记录。',21,DIM)
    trace(d,u,i)
    text(d,623,1053,'仿真实际执行    /    同一时刻、同一相机    /    圆点标出材料点投影',18,DIM)
    return im.tobytes()

def main(preview,workers):
    OUT.mkdir(exist_ok=True,parents=True)
    receipt=OUT/(SUFFIX+'.json')
    movie=OUT/(SUFFIX+'.mp4')
    tmp=OUT/(SUFFIX+'.tmp.mp4')
    if receipt.exists():
        assert read(receipt)['video']['sha256']==sha(movie)
        return
    u=measure()
    if preview:
        setup(u)
        for t in (2160,2200,2410):
            Image.frombytes('RGB',(1920,1080),build(t-FIRST)).save(Z/f'dev/edge{t}.jpg',quality=94)
        return
    with mp.get_context('spawn').Pool(workers,initializer=setup,initargs=(u,)) as pool:
        ff=encoder(tmp,threads=3,crf=17)
        try:
            for i,data in enumerate(pool.imap(build,range(len(TICKS)),chunksize=2)):
                ff.stdin.write(data)
                if i%60==0:print('PUSHVIEW',i,len(TICKS),flush=True)
                if i in [0,60,len(TICKS)-1]:
                    Image.frombytes('RGB',(1920,1080),data).save(OUT/(SUFFIX+'_'+str(i+FIRST)+'.jpg'),quality=95,subsampling=0)
        finally:
            ff.stdin.close()
            assert ff.wait()==0
    meta=probe(tmp,len(TICKS))
    tmp.replace(movie)
    dump(receipt,dict(u,video=meta))
    print('PUSHVIEW_READY',meta,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--preview',action='store_true')
    p.add_argument('--workers',type=int,default=3)
    args=p.parse_args()
    with lock(Z/'locks/paired_push_movie.lock'):main(args.preview,args.workers)
