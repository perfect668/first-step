"""A 120 Hz replay at the paired M9.1/M9.2 fork. Read-only CPU renderer."""
from pathlib import Path
import os,sys,argparse,multiprocessing as mp
import numpy as np
from PIL import Image,ImageDraw
from common9 import read,load,sha,digest,dump,Z
from film9 import label,text,encoder,probe,INK,GRN,RED,GOLD,W,FG,DIM
from film7 import room_for
from appearance7 import Rig
from shots import raster,paint
from render import View,blanket,flat,ortho
from replay import box
from clock7 import unpack
from branch9 import path
from variant9 import V,root
from pinch import LINES
from queue9 import lock
PAPER='#f4f8f9';GRID='#d5e0e3';DARK='#173442';BLUE='#116d96';AMBER='#a65300';MINT='#c1eddd'
PANEL=604
HEIGHT=368
BEFORE=96
FREEZE=84
def samples(q,T,ids):
    a,b=(q[ids]-T[:3,3])@T[:3,:3]
    if max(a[0],b[0])<LINES[1] or min(a[0],b[0])>LINES[0]:return None
    p=(a+(b-a)*(LINES[:,None]-a[0])/(b[0]-a[0]))*1000
    return np.c_[-p[:,2],p[:,1]]

def dot(d,x,y,color,rhombus=False):
    if rhombus:d.polygon([(x,y-9),(x-9,y),(x,y+9),(x+9,y)],fill=color,outline=PAPER,width=2)
    else:d.ellipse((x-7,y-7,x+7,y+7),fill=color,outline=PAPER,width=2)

def chart(d,x,q,pred,gap):
    # Same millimetre scale in the two plotted directions.
    h=lambda u:x+312+18*u
    v=lambda u:722-18*u
    d.rounded_rectangle((x,527,x+PANEL-1,911),radius=10,fill=PAPER)
    text(d,x+20,553,'法向偏移  /  mm',19,DARK,True)
    dot(d,x+303,553,BLUE)
    text(d,x+317,553,'实际',18,DARK)
    dot(d,x+418,553,AMBER,True)
    text(d,x+435,553,'闭合帧估计',18,DARK)
    d.rectangle((h(0),v(2),h(12),v(-2)),fill=MINT)
    for a in range(-14,15,2):
        d.line((h(a),v(-7),h(a),v(7)),fill='#778d96' if not a else GRID,width=2 if not a else 1)
        if a%4==0:text(d,h(a),871,str(a),17,DARK,False,'mm')
    for a in range(-6,7,2):
        d.line((h(-14),v(a),h(14),v(a)),fill='#7d9097' if not a else GRID,width=1)
        text(d,h(-14)-12,v(a),str(a),17,DARK,False,'rm')
    for sign in [-1,1]:
        if gap<14:
            lo,hi=sorted([v(sign*gap/2),v(7*sign)])
            d.rectangle((h(0),lo,h(12),hi),'#617483')
    d.rectangle((h(0),v(2),h(12),v(-2)),outline='#208362',width=2)
    for pts,col,style in [(q,BLUE,False),(pred,AMBER,True)]:
        if pts is None:continue
        z=[(h(a),v(b))for a,b in pts if -14<=a<=14 and abs(b)<=7]
        if len(z)==2:d.line(z,fill=col,width=4)
        for a,b in z:dot(d,a,b,col,style)
    if q is None or (np.abs(q)>[14,7]).any():
        text(d,x+72,611,'样点未全部进入图内',18,DARK)
    text(d,x+566,892,'夹入深度  /  mm',18,DARK,True,'rm')

class Fork:
    def __init__(self,p,mode):
        self.p=p
        data=read(p/'complete.json')
        self.mode=mode
        self.title=['原版单帧','双线拟合','真值定位'][mode]
        self.tag=['M9','M9.2','仅开发诊断'][mode]
        self.gt=next(e for e in read(p/'events.json') if e['event']=='close')
        ctrl=read(p/'observer.json')
        self.est=next(e for e in ctrl if e['event']=='estimated_close')
        i=next(e for e in ctrl if e['event']=='scan')['selected']
        self.ids=[i,i+31]
        self.t=t=self.gt['tick']
        assert self.est['tick']==t
        obs=load(p/'estimate.npz')
        assert len(obs['rgb'][obs['tick']==t][0])==64
        s=slice(t-1440-BEFORE,t-1440+1)
        self.a=a={k:q[s].copy() for k,q in load(p/'motion.npz').items()}
        self.q=unpack(p/'q120.zst')[s].copy()
        assert a['tick'][-1]==t and len(self.q)==BEFORE+1
        self.guess=samples(obs['used'][obs['tick']==t][0],a['tip'][-1],self.ids)
        self.real=samples(self.q[-1],a['tip'][-1],self.ids)
        assert self.real is not None
        room=self.space=room_for(p)
        self.rig=Rig(room,a['j'],a['gap'])
        self.cam=View(room,(PANEL,HEIGHT),'grasp',override=dict(center=self.q[-1,self.ids].mean(0).tolist(),
              span=.148,eye=[-1.,-.35,.48]))
        self.floor=flat(box([0,0,-.07],[18,18,.14]),[222,230,234])
        self.origin=sha(p/'initial.json')
        self.proof=dict(mode=self.title,path=p.relative_to(Z).as_posix(),receipt=sha(p/'complete.json'),
              state=self.origin,t=t,ids=self.ids,q=sha(p/'q120.zst'),motion=sha(p/'motion.npz'),
              estimate=sha(p/'estimate.npz'),pred=self.guess,actual=self.real,held=self.gt['ids'],judged=self.est['ids'])
        for name,h in data['files'].items():
            if name in ('initial.json','q120.zst','motion.npz','estimate.npz','observer.json','events.json'):assert h==sha(p/name)

    def paint(self,im,d,x,j,cam_center):
        done=j==BEFORE
        color=[FG,GRN,GOLD][self.mode]
        text(d,x,117,self.title,29,color,True)
        text(d,x+602,117,self.tag,21,DIM,True,'rm')
        cam=self.cam
        q=self.q[j]
        hand=self.rig.world(j)
        cloth=blanket(self.space,q)
        shadow=cam.shadow.copy()
        for obj in [cloth,*hand[0]]:raster(cam,obj,cam.cache,shadow,1)
        cam.cam=ortho(np.array([-1.,-.35,.48]),cam_center,cam.w,cam.h,.148)
        shot=paint(cam,[self.floor]+self.space.frame+self.space.person+[cloth]+hand[1],shadow,True)
        im.paste(shot,(x,144))
        gap=1000*self.a['gap'][j]
        label(d,x+12,157,f'开度 {gap:.1f} mm',W,INK,18)
        if done:
            label(d,x+12,459,'实际绑定 '+str(len(self.gt['ids']))+' 点',INK,GRN if self.gt['ids'] else RED,20)
        actual=samples(q,self.a['tip'][j],self.ids)
        if actual is not None:
            msg=f"实际最浅 {np.min(actual[:,0]):+.2f} mm    最大偏离 {np.max(np.abs(actual[:,1])):.2f} mm"
            label(d,x+177,459,msg,FG,INK,18)
        chart(d,x,actual,self.guess if done else None,gap)
        if not done:
            text(d,x+3,947,'所选边段   '+str(self.ids[0])+' → '+str(self.ids[1]),21,FG,True)
        else:
            holding='实际夹住' if self.gt['ids'] else '实际夹空'
            estimated='单帧判断夹住' if self.est['ids'] else '单帧判断夹空'
            text(d,x+2,946,holding,25,GRN if self.gt['ids'] else RED,True)
            text(d,x+604,946,estimated,22,GOLD,True,'rm')

class Replay:
    def __init__(self,key):
        self.key=key
        self.cols=[Fork(p,j)for j,p in enumerate([path('first',key,'RGB'),root('development',key,'fit'),path('first',key,'oracle')])]
        assert len({a.origin for a in self.cols})==len({a.t for a in self.cols})==1
        self.tick=self.cols[0].t
        # A fixed, identical post-render view in all three columns.
        self.center=self.cols[0].q[0,self.cols[0].ids].mean(0).astype(float)+[0.,-.014,.004]
        self.proof=dict(key=key,first=self.tick-BEFORE,last=self.tick,hz=120,display_hz=24,hold_frames=FREEZE,
            display_center_m=self.center,cases=[r.proof for r in self.cols],source=sha(__file__))
    def frame(self,j):
        im=Image.new('RGB',(1920,1080),INK)
        d=ImageDraw.Draw(im)
        text(d,32,43,self.key.upper(),29,GRN,True)
        text(d,162,43,'同一初态的三次首抓',33,W,True)
        text(d,580,43,'H1 右臂     /     开发集    ·    夹口几何对照',22,DIM)
        t=self.tick-BEFORE+j
        hold=j==BEFORE
        text(d,1888,43,('闭合定格' if hold else '5 倍慢放')+f'      物理步 {t}     {(t-self.tick)/120:+.3f} s',23,W,True,'rm')
        d.line((32,80,1888,80),'#4e6876',3)
        d.line((32,80,32+1856*j/BEFORE,80),GRN,4)
        for k,col in enumerate(self.cols):col.paint(im,d,32+626*k,j,self.center)
        d.line((32,978,1888,978),'#53707b',2)
        text(d,32,1009,'绿色框为闭合窗口。被边的两个样点需同时进入，夹入 0 至 12 mm，法向偏移不超过 ±2 mm，并通过遮挡检查。',22,FG,True)
        text(d,32,1052,'上方按 120 Hz 执行世界补渲染。下方蓝点是实际位置，橙色菱形只在闭合帧出现。右列仅在选边和跟踪时使用真值，三列都用即时 RGB 判断夹持。',20,DIM)
        return im

def init(key):
    global replay
    os.nice(5)
    replay=Replay(key)
def frame(j):return replay.frame(j).tobytes()

def export(key,preview=False,workers=4):
    folder=V/'media'
    folder.mkdir(exist_ok=True,parents=True)
    base=key+'_first'
    with lock(V/(base+'.lock')):
        review=Replay(key)
        for j in (0,BEFORE-15,BEFORE):
            review.frame(j).save(folder/(base+'_'+str(review.tick-BEFORE+j)+'.jpg'),quality=95,subsampling=0)
        if preview:return
        temp=folder/(base+'.work.mp4')
        out=folder/(base+'.mp4')
        assert not out.exists()
        with mp.get_context('spawn').Pool(workers,initializer=init,initargs=(key,)) as pool:
            ff=encoder(temp,threads=2,crf=16)
            try:
                for j,img in enumerate(pool.imap(frame,range(BEFORE+1),chunksize=2)):
                    ff.stdin.write(img)
                    if not j%24:print('FRAME',j,flush=True)
                for _ in range(FREEZE):ff.stdin.write(img)
            finally:
                ff.stdin.close()
                assert ff.wait()==0
        check=probe(temp,BEFORE+1+FREEZE)
        temp.replace(out)
        dump(folder/(base+'.json'),dict(**review.proof,video=check))
        print('VERIFIED',check,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('key')
    p.add_argument('--preview',action='store_true')
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    export(a.key,a.preview,a.workers)
