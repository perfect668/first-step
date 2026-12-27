"""120 physical frames per second shown at 24 fps. Jaw geometry is read-only."""
from pathlib import Path
from functools import lru_cache
import argparse,subprocess,os,time
import multiprocessing as mp
from PIL import Image,ImageDraw
import numpy as np
from common9 import Z,read,dump,sha,load
from clock7 import unpack
from film9 import INK,DIM,FG,GRN,RED,GOLD,W,encoder,probe,text,label,CN
from film7 import room_for
from shots import raster,paint,DETAIL
from appearance7 import Rig
from render import View,flat,ortho,blanket
from replay import box
from pinch import LINES

BG='#102633'
LIGHT='#f5f8fa'
SILVER='#d6e3e8'
DARK='#173141'
MUTED='#476073'
OCEAN='#026b83'
RUST='#b43a25'
DARKGREEN='#007153'
GHOST='#a95b02'

def dots(v,T,ids):
    a,b=(v[ids]-T[:3,3])@T[:3,:3]
    if abs(b[0]-a[0])<1e-8:return None
    alpha=(LINES-a[0])/(b[0]-a[0])
    h=1000*(a+alpha[:,None]*(b-a))
    return np.c_[-h[:,2],h[:,1]]

def marker(d,x,y,col,style):
    if style=='rgb':
        d.polygon([(x,y-9),(x-9,y),(x,y+9),(x+9,y)],fill=col,outline=LIGHT,width=2)
    else:d.ellipse((x-7,y-7,x+7,y+7),fill=col,outline=LIGHT,width=2)

def chart(im,x,y,true,belief,width,done):
    d=ImageDraw.Draw(im)
    d.rounded_rectangle((x,y,x+912,y+301),radius=11,fill=LIGHT)
    text(d,x+20,y+26,'夹口截面',22,DARK,True)
    text(d,x+157,y+26,'闭合瞬间定格' if done else '实时位置',18,MUTED)
    marker(d,x+540,y+26,OCEAN,'real')
    text(d,x+557,y+26,'实际被边',18,DARK)
    if belief is not None:
        marker(d,x+713,y+26,GHOST,'rgb')
        text(d,x+731,y+26,'视觉估计',18,DARK)
    u=lambda z:x+65+(z+8.)*37
    v=lambda r:y+154-15*r
    clip=lambda a:np.clip(a,-6,6)
    # The green acceptance rectangle is the final 4 mm slot, fixed for
    # reference while the physical fingers are still closing.
    d.rectangle((u(0),v(2),u(12),v(-2)),fill='#d4efe6',outline=DARKGREEN,width=2)
    for i in (-8,-4,0,4,8,12,14):
        d.line((u(i),v(-5.4),u(i),v(5.4)),fill=('#2c575c' if not i else '#c2d4da'),width=2 if not i else 1)
        text(d,u(i),y+253,str(i),16,MUTED,False,'mm')
    for i in (-4,-2,0,2,4):
        d.line((u(-8),v(i),u(14),v(i)),fill='#c4d3da',width=1)
        text(d,u(-8)-10,v(i),str(i),16,MUTED,False,'rm')
    for sign in (-1,1):
        edge=width*.5*sign
        if abs(edge)<5.25:
            v0,v1=sorted((v(edge),v(5.25*sign)))
            d.rectangle((u(0),v0,u(12),v1),fill='#617482')
    for pts,col,code in [(true,OCEAN,'true'),(belief,GHOST,'rgb')]:
        if pts is None:continue
        xys=[(u(z),v(r)) for z,r in pts if -8<=z<=14 and -5.4<=r<=5.4]
        if len(xys)==2:d.line(xys,fill=col,width=3)
        for a,b in xys:marker(d,a,b,col,code)
    text(d,x+27,y+281,'法向偏移 ↑  /  mm',16,MUTED)
    text(d,x+878,y+281,'夹入深度 →  /  mm      负值在夹口之外',17,DARK,False,'rm')

class Close:
    def __init__(self,root,g,before,after,which=0):
        self.g=g
        p=root/g
        gt=[e for e in read(p/'events.json') if e['event']=='close'][which]
        ctrl=read(p/'observer.json')
        guess=[e for e in ctrl if e['event']=='estimated_close'][which]
        row=next(e for e in ctrl if e['event']==('rescan' if which else 'scan'))['selected']
        i=row['i'] if which else row
        self.ids=[i,i+(1 if which else 31)]
        self.t=gt['tick']
        self.gt=gt
        self.est=guess
        self.start=self.t-before
        a=self.start-1440
        b=self.t+after-1440+1
        self.q=unpack(p/'q120.zst')[a:b].copy()
        motion=load(p/'motion.npz')
        self.motion=m={k:motion[k][a:b].copy() for k in ('tick','j','gap','tip','count')}
        assert m['tick'][before]==self.t
        self.idx=before
        r=self.room=room_for(p)
        self.rig=Rig(r,m['j'],m['gap'])
        self.view=View(r,(912,444),'grasp',override=dict(DETAIL,center=[.46,-.3,.7],span=.31))
        self.floor=flat(box([0,0,-.07],[18,18,.14]),[222,230,234])
        self.pred=None
        if g in 'CD':
            a=load(p/'estimate.npz')
            k,=np.flatnonzero(a['tick']==self.t)
            self.pred=dots(a['used'][k],m['tip'][before],self.ids)
        self.real=dots(self.q[before],m['tip'][before],self.ids)
        self.end=m['tick'][-1]
        self.last=None
        self.caption='真值选边' if g in 'AB' else '单帧 RGB 选边'
        self.digest=sha(p/'q120.zst')

    def draw(self,im,d,x,j):
        done=j>=self.idx
        i=min(j,len(self.q)-1)
        g=self.g
        m=self.motion
        s=self.room
        v=self.view
        cloth=blanket(s,self.q[i])
        full,hand=self.rig.world(i)
        shadow=v.shadow.copy()
        for obj in [cloth,*full]:raster(v,obj,v.cache,shadow,1)
        T=m['tip'][i]
        # Camera follows a point slightly behind the fingertip, slowly
        # switching to the hem at final closure. It moves with the gripper.
        center=T[:3,3]-.024*T[:3,2]
        eye=np.array(DETAIL['eye'])
        dot=eye@T[:3,1]
        eye-=np.clip((abs(dot)-.75)*2.,0.,.60)*dot*T[:3,1]
        v.cam=ortho(eye,center,v.w,v.h,.29)
        detail=paint(v,[self.floor]+s.frame+s.person+[cloth]+hand,shadow,True)
        im.paste(detail,(x,148))
        text(d,x+3,116,f'{CN[g]}   {self.caption}',26,W,True)
        if done:
            guess='夹住' if self.est['ids'] else '空爪'
            got='夹住' if self.gt['ids'] else '夹空'
            text(d,x+910,116,'判断'+guess+'    /    实际'+got,24,GRN if self.gt['ids'] else RED,True,'rm')
        else:text(d,x+910,116,'正在接近被边',22,FG,False,'rm')
        label(d,x+13,161,f"开度 {m['gap'][i]*1000:.1f} mm",W,INK,20)
        if done:label(d,x+13,536,'实际绑定 '+str(int(m['count'][i]))+' 点',INK,GRN if m['count'][i] else RED,19)
        r=min(i,self.idx)
        true=self.real if done else dots(self.q[i],T,self.ids)
        pred=self.pred if done else None
        chart(im,x,609,true,pred,m['gap'][r]*1000,done)
        if done:
            lo,hi=self.real[:,0]
            msg=f'实际深度   {lo:+.2f}  /  {hi:+.2f} mm'
            text(d,x+5,945,msg,21,GRN if self.gt['ids'] else RED,True)
            if pred is not None:
                text(d,x+907,945,f'预测   {pred[0,0]:+.2f}  /  {pred[1,0]:+.2f} mm',21,GOLD,True,'rm')
        else:text(d,x+5,945,'同一被边上取两个样点，横向位置为 −8 mm 和 +8 mm。',21,FG)
        if i<j:label(d,x+739,160,'轨迹已结束',FG,INK,19)

class Duo:
    def __init__(self,root,groups,before,after):
        self.rows=[Close(root,g,before,after) for g in groups]
        self.key=root.name.upper().replace('_','-')
        self.start=self.rows[0].start
        self.t=self.rows[0].t
        assert self.t==self.rows[1].t
        self.n=max(v.end for v in self.rows)-self.start+1
        self.stop=self.start+self.n-1
        self.proof=dict(first=self.start,last=self.stop,close=self.t,source_hz=120,display_hz=24,
           groups=groups,sources=[v.digest for v in self.rows],actual=[r.real for r in self.rows],
           estimated=[r.pred for r in self.rows],hold=[r.end for r in self.rows])
    def frame(self,i):
        im=Image.new('RGB',(1920,1080),BG)
        d=ImageDraw.Draw(im)
        tick=self.start+i
        text(d,32,44,self.key,28,GRN,True)
        text(d,196,44,'首抓闭合瞬间',33,W,True)
        text(d,507,44,'5 倍慢放    /    120 Hz 仿真实际执行',23,FG)
        text(d,1890,44,f'物理步 {tick}       相对闭合 {(tick-self.t)/120:+.3f} s',24,W,True,'rm')
        d.line((33,79,1885,79),'#4e6876',3)
        scale=lambda k:33+1852*(k-self.start)/max(1,self.n-1)
        d.line((33,79,scale(tick),79),GRN,4)
        d.ellipse((scale(self.t)-6,73,scale(self.t)+6,85),fill=GOLD)
        for j,a in enumerate(self.rows):a.draw(im,d,32+944*j,i)
        d.line((31,980,1888,980),'#435f70',2)
        text(d,34,1022,'有效边抓取要求两个样点都进入夹口，夹入深度 0 至 12 mm，法向偏移不超过 ±2 mm，并通过遮挡检查。',23,FG)
        text(d,1885,1022,'下图为夹爪坐标系',19,DIM,False,'rm')
        return im

def init(*args):
    global duo
    os.nice(5)
    duo=Duo(*args)
def frame(i):return duo.frame(i).tobytes()

def run(src,groups,workers,preview):
    before=124;after=179
    d=Z/'media'/src.parent.name
    d.mkdir(exist_ok=True,parents=True)
    key=src.name+'_close'
    t=Duo(src,groups,before,after)
    for j in (before-20,before,min(t.n-1,before+88)):
        t.frame(j).save(d/(key+'_'+str(j+t.start)+'.jpg'),quality=95,subsampling=0)
    if preview:return
    out=d/(key+'.mp4')
    path=d/(key+'.tmp.mp4')
    with mp.get_context('spawn').Pool(workers,initializer=init,initargs=(src,groups,before,after)) as pool:
        ff=encoder(path,threads=2,crf=16)
        try:
            for i,pix in enumerate(pool.imap(frame,range(t.n),chunksize=3)):
                ff.stdin.write(pix)
                if i%60==0:print('SLOW',i,t.n,flush=True)
        finally:
            ff.stdin.close()
            assert ff.wait()==0
    check=probe(path,t.n)
    path.replace(out)
    dump(d/(key+'.json'),dict(case=src.name,video=check,**t.proof))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('src')
    p.add_argument('--groups',default='AC')
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--preview',action='store_true')
    a=p.parse_args()
    run(Z/a.src,a.groups,a.workers,a.preview)
