"""Actual 120 Hz regrasp in two visual trials. No extrapolation beyond the selected edge."""
import os,argparse,subprocess
import multiprocessing as mp
from PIL import Image,ImageDraw
import numpy as np
from slow9 import (Close,INK,DIM,FG,GRN,RED,GOLD,W,encoder,probe,text,label,CN,
    BG,LIGHT,DARK,MUTED,OCEAN,RUST,DARKGREEN,GHOST,raster,paint,blanket,ortho,marker)
from common9 import Z,read,dump,sha,load
from queue9 import lock

CASE='m9_17'
ROOT=Z/'normal'/CASE
OUT=Z/'media/normal'
KEY=CASE+'_reclose'
BEFORE=156
AFTER=126
TARGET=5420
N=BEFORE+AFTER+1
DISPLAY=[['夹入深度','负值在夹口外'],['法向偏移','仅允许 ±2 mm']]

def local(v,T,ids):
    xyz=(v[ids]-T[:3,3])@T[:3,:3]*1000
    return xyz[:,[0,2,1]]*np.array([1.,-1.,1.])

def section(im,d,X,Y,actual,estimate,k):
    d.rounded_rectangle((X,Y,X+444,Y+303),10,LIGHT)
    text(d,X+15,Y+24,DISPLAY[k][0]+'  /  mm',20,DARK,True)
    text(d,X+428,Y+24,DISPLAY[k][1],17,MUTED,False,'rm')
    lim=(0,12) if k==0 else (-2,2)
    low=(-19,-26)[k];high=(16,9)[k]
    x=lambda a:round(X+237+a*8.55)
    y=lambda a:round(Y+52+5.82*(high-a))
    d.rectangle((x(-21),y(lim[1]),x(21),y(lim[0])),fill='#c8ecdf')
    for v in range(-24,17,4):
        if not low<=v<=high:continue
        d.line((x(-21),y(v),x(21),y(v)),fill='#8a9fa8' if not v else '#c3d4dc',width=2 if v==0 else 1)
        text(d,X+44,y(v),str(v),15,MUTED,False,'rm')
    for j in (-16,-8,0,8,16):
        col=DARKGREEN if abs(j)==8 else '#bdcbd1'
        d.line((x(j),y(high),x(j),y(low)),col,2 if abs(j)==8 else 1)
        text(d,x(j),Y+276,str(j),16,DARKGREEN if abs(j)==8 else MUTED,abs(j)==8,'mm')
    text(d,X+419,Y+276,'x',16,MUTED,False,'rm')
    for seg,col,style in [(actual,OCEAN,'true'),(estimate,GHOST,'rgb')]:
        if seg is None:continue
        a,b=seg[:,[0,k+1]]
        ok=True
        s0,s1=0.,1.
        for i,m,n in [(0,-21,21),(1,low,high)]:
            diff=b[i]-a[i]
            if abs(diff)<1.e-10:ok=ok and m<=a[i]<=n
            else:
                u,v=sorted([(m-a[i])/diff,(n-a[i])/diff])
                s0=max(u,s0);s1=min(v,s1)
        if ok and s0<=s1:
            points=[a+w*(b-a) for w in (s0,s1)]
            d.line([(x(u),y(v)) for u,v in points],col,4)
        for u,v in (a,b):
            if -21<=u<=21 and low<=v<=high:d.rectangle((x(u)-4,y(v)-4,x(u)+4,y(v)+4),fill=col)
        for j in [-8,8]:
            if min(a[0],b[0])<=j<=max(a[0],b[0]) and abs(a[0]-b[0])>1.e-9:
                v=a[1]+(j-a[0])*(b[1]-a[1])/(b[0]-a[0])
                if low<=v<=high:marker(d,x(j),y(v),col,style)

class Visual(Close):
    def __init__(self,g):
        super().__init__(ROOT,g,BEFORE,AFTER,1)
        assert self.t==TARGET and self.ids==[1864,1865] and not self.gt['ids']
        p=ROOT/g
        a=load(p/'estimate.npz')
        i,=np.flatnonzero(a['tick']==TARGET)
        self.at=local(self.q[BEFORE],self.motion['tip'][BEFORE],self.ids)
        self.seen=local(a['used'][i],self.motion['tip'][BEFORE],self.ids)
        self.report=read(Z/'measures'/p.relative_to(Z)/'report.json')['grips'][1]
        self.proof=dict(g=g,real=self.at,used=self.seen,ids=self.ids,actual=self.gt['ids'],claim=self.est['ids'],
          held_at=int(self.end),files={name:sha(p/name) for name in ('motion.npz','q120.zst','estimate.npz','complete.json')})
        assert bool(self.est['ids'])==(g=='D')

    def panel(self,im,d,x,i):
        j=min(i,len(self.q)-1)
        if j<i and hasattr(self,'fixed'):
            im.paste(self.fixed,(x,90))
            return
        done=i>=BEFORE
        m=self.motion;s=self.room;v=self.view;T=m['tip'][j]
        cloth=blanket(s,self.q[j])
        full,hand=self.rig.world(j)
        shadow=v.shadow.copy()
        for obj in [cloth,*full]:raster(v,obj,v.cache,shadow,1)
        center=T[:3,3]-.006*T[:3,2]
        eye=np.array([1.28,-.55,.68])
        v.cam=ortho(eye,center,v.w,v.h,.235)
        pic=paint(v,[self.floor]+s.frame+s.person+[cloth]+hand,shadow,True)
        draw=ImageDraw.Draw(pic)
        pt=(self.q[j,self.ids]@v.cam[:2,:3].T+v.cam[:2,3])/v.aa
        if i==BEFORE:assert pt.min()>10 and np.all(pt.max(axis=0)<np.array(v.size)-10)
        draw.line([tuple(p) for p in pt],INK,8)
        draw.line([tuple(p) for p in pt],GRN,4)
        for a,b in pt:
            draw.ellipse((a-7,b-7,a+7,b+7),outline=INK,fill=GRN,width=3)
        im.paste(pic,(x,142))
        text(d,x,112,CN[self.g]+('   单帧 RGB + 网络' if self.g=='C' else '   单帧 RGB + 网络 + MPPI'),26,W,True)
        outcome='判断夹住' if self.est['ids'] else '判断为空'
        text(d,x+910,111,'实际夹空   /   '+outcome if done else '靠近与跟踪',23,RED if done else DIM,True,'rm')
        label(d,x+15,157,f"夹口 {m['gap'][j]*1000:.1f} mm")
        if done:label(d,x+15,528,'实际绑定 0 点',INK,RED,19)
        if j<i:label(d,x+745,157,'已停止  ·  定格')
        if done:
            text(d,x+2,611,'闭合时定格',20,GRN,True)
            marker(d,x+208,611,'#6ad3fa','true')
            text(d,x+227,611,'实际样点',19,W)
            marker(d,x+365,611,GOLD,'rgb')
            text(d,x+385,611,'估计样点',19,W)
            msg=f"中点误差 {self.report['close_mid_mm']:.2f} mm     法向误差 {self.report['close_normal_deg']:.1f}°"
            text(d,x+905,611,msg,18,FG,False,'rm')
        else:text(d,x+4,611,'实际被边在夹口坐标系中的位置，闭合时再叠加该帧视觉估计。',19,FG)
        p=local(self.q[j],T,self.ids) if not done else self.at
        for k in range(2):section(im,d,x+466*k,638,p,self.seen if done else None,k)
        if done:
            r=self.report
            if self.g=='C':
                assert self.at[:,0].max()<8 and not r['true_spans']
                msg=f"所选边的横向跨度只有 {r['true_span_mm']:.2f} mm，未跨过右侧取样线。"
            else:
                y0,y1=r['true_y_minus_mm'],r['true_y_plus_mm']
                assert abs(y0)>2 and abs(y1)>2
                msg=f'两处法向偏移为 {y0:+.2f} 和 {y1:+.2f} mm，都已越界。'
        else:msg='绿色竖线为横向取样位置，浅绿色区域为允许范围。'
        text(d,x,973,msg,22,RED if done else FG,True)
        if j<i:self.fixed=im.crop((x,90,x+914,1000))

def setup():
    global views
    os.nice(5)
    views=[Visual(g) for g in 'CD']

def frame(i):
    tick=TARGET-BEFORE+i
    im=Image.new('RGB',(1920,1080),BG)
    d=ImageDraw.Draw(im)
    text(d,32,42,'M9-17',28,GRN,True)
    text(d,199,42,'第二次夹取',32,W,True)
    text(d,461,42,'同一初态    /    120 Hz 仿真实际执行    /    5 倍慢放',23,DIM)
    text(d,1888,42,f'物理步 {tick}      相对闭合 {(tick-TARGET)/120:+.3f} s',23,W,True,'rm')
    d.line((32,77,1888,77),'#445e6a',3)
    d.line((32,77,32+1856*i/(N-1),77),GRN,4)
    for k,s in enumerate(views):s.panel(im,d,32+944*k,i)
    d.line((32,1010,1888,1010),'#54727b',2)
    text(d,32,1045,'上图绿点是 1864、1865 号材料点的投影。下图横轴为夹指横向坐标 x（mm），取样于 ±8 mm。',20,FG)
    text(d,1888,1045,'只画实际线段，不延长被边',20,DIM,False,'rm')
    return im.tobytes()

def main(preview,workers,resume):
    setup()
    OUT.mkdir(exist_ok=True,parents=True)
    movie=OUT/(KEY+'.mp4')
    receipt=movie.with_suffix('.json')
    if receipt.exists():
        assert read(receipt)['video']['sha256']==sha(movie)
        return
    for i in [BEFORE-36,BEFORE,BEFORE+98]:
        folder=Z/'dev' if preview else OUT
        Image.frombytes('RGB',(1920,1080),frame(i)).save(folder/(KEY+'_'+str(i+TARGET-BEFORE)+'.jpg'),quality=95,subsampling=0)
    if preview:return
    tmp=movie.with_suffix('.tmp.mp4')
    start=0
    if resume:
        assert tmp.is_file()
        start=int(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
          '-show_entries','stream=nb_frames','-of','csv=p=0',str(tmp)]))
        assert 0<start<N
        prefix=probe(tmp,start)
        print('RESUMING',start,prefix['sha256'],flush=True)
    part=tmp if start==0 else movie.with_suffix('.suffix.mp4')
    with mp.get_context('spawn').Pool(workers,initializer=setup) as pool:
        ff=encoder(part,threads=3,crf=17)
        try:
            for i,v in enumerate(pool.imap(frame,range(start,N),chunksize=3),start=start):
                ff.stdin.write(v)
                if i%60==0:print('RECLOSE',i,N,flush=True)
        finally:
            ff.stdin.close()
            assert ff.wait()==0
    pieces=[]
    if start:
        pieces=[prefix,probe(part,N-start)]
        child=Z/'dev'/('parts_'+KEY+'.txt')
        child.write_text("file '"+str(tmp)+"'\nfile '"+str(part)+"'\n",encoding='utf8')
        joined=movie.with_suffix('.all.mp4')
        subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-y','-f','concat','-safe','0',
             '-i',str(child),'-c','copy','-movflags','+faststart',str(joined)],check=True)
    else:joined=tmp
    meta=probe(joined,N)
    times=np.array(subprocess.check_output(['ffprobe','-loglevel','error','-select_streams','v:0',
           '-show_entries','frame=pts_time','-of','default=nokey=1:noprint_wrappers=1',str(joined)],
           text=True).split(),dtype=float)
    assert len(times)==N and np.max(np.abs(times-np.arange(N)/24))<1.e-5
    joined.replace(movie)
    if start:
        for src in [tmp,part]:
            src.replace(Z/'dev'/src.name)
    dump(receipt,dict(case=CASE,segments=pieces,first=TARGET-BEFORE,last=TARGET+AFTER,reclose=TARGET,
           step_hz=120,display_hz=24,video=meta,jaw=[s.proof for s in views]))
    print('RECLOSE_READY',meta,flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--workers',type=int,default=3)
    a.add_argument('--preview',action='store_true')
    a.add_argument('--resume-clip',action='store_true',help='verify and use intact encoded presentation frames after a render interruption')
    args=a.parse_args()
    with lock(Z/'locks/reclose_movie.lock'):main(args.preview,args.workers,args.resume_clip)
