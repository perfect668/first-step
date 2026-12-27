"""M9.2. First observed stock->fit capture, replay from the two saved worlds.
CPU only. 24 Hz outside the two approaches, 120 Hz inside them. No rerun.
"""
import argparse,multiprocessing as mp,os,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from common9 import Z,N,read,load,sha,dump
from variant9 import V,root,measurement
from queue9 import lock
from film9 import Track,label,encoder,probe,INK,INK2,FG,GRN,RED,DIM,W,GOLD,STAGE,text
from slow9 import Close,raster,paint,ortho,blanket,OCEAN,GHOST,LIGHT,DARK,MUTED,DARKGREEN,marker
from triptych9 import samples
from reclose9 import local

KEY='s92_0003'
PATH=V/'supplement'/KEY
START=1440
END=7975
CLOSE=(1815,5420)
BEFORE=95
PAUSE=72
MODES=('stock','fit')
STILLS=(1440,1815,2475,2695,4965,5420,7975)
def times():
    for t in range(START,END+1):
        if not (t-START)%5 or any(c-BEFORE<=t<=c for c in CLOSE):yield t

def graph(d,X,Y,real,seen,axis):
    # Local gripper coordinates. Samples are interpolated only on the selected segment.
    d.rounded_rectangle((X,Y,X+446,Y+304),10,LIGHT)
    text(d,X+14,Y+26,['夹入深度','法向偏移'][axis]+'  /  mm',20,DARK,True)
    text(d,X+429,Y+26,['允许 0 至 12','允许 −2 至 2'][axis],18,MUTED,False,'rm')
    x=lambda a:X+244+9.05*a
    y=lambda a:Y+155-6.38*a
    d.rectangle((x(-20),y([12,2][axis]),x(20),y([0,-2][axis])),fill='#c2ebdc')
    for i in range(-16,17,4):
        d.line((x(-20),y(i),x(20),y(i)),fill='#709199' if not i else '#c6d5dd',width=2 if not i else 1)
        text(d,X+46,y(i),str(i),15,DARK,False,'rm')
    for i in range(-16,17,8):
        col=DARKGREEN if abs(i)==8 else '#b7c6cf'
        d.line((x(i),y(-16),x(i),y(16)),col,2 if abs(i)==8 else 1)
        text(d,x(i),Y+278,str(i),16,DARKGREEN if abs(i)==8 else MUTED,abs(i)==8,'mm')
    text(d,X+427,Y+278,'x',16,MUTED,False,'rm')
    for arr,col,style in [(real,OCEAN,'actual'),(seen,GHOST,'rgb')]:
        if arr is None:continue
        p,q=arr[:,[0,1+axis]]
        a,b=0.,1.
        for k,lim in enumerate([20,16]):
            if abs(q[k]-p[k])<1e-10:
                if abs(p[k])>lim:a=2.
            else:
                r,s=sorted([(-lim-p[k])/(q[k]-p[k]),(lim-p[k])/(q[k]-p[k])])
                a=max(a,r);b=min(b,s)
        if a<=b:
            d.line([(x(v[0]),y(v[1])) for v in (p+a*(q-p),p+b*(q-p))],col,4)
        for h in (-8,8):
            if min(p[0],q[0])<=h<=max(p[0],q[0]) and abs(q[0]-p[0])>1e-10:
                v=p[1]+(q[1]-p[1])*(h-p[0])/(q[0]-p[0])
                if abs(v)<=16:marker(d,x(h),y(v),col,style)

class Pin(Close):
    def __init__(self,mode,which):
        super().__init__(PATH,mode,BEFORE,0,which)
        assert self.t==CLOSE[which]==self.est['tick']
        self.which=which
        obs=load(PATH/mode/'estimate.npz')
        k,=np.flatnonzero(obs['tick']==self.t)
        T=self.motion['tip'][-1]
        self.seen=local(obs['used'][k],T,self.ids)
        self.at=local(self.q[-1],T,self.ids)
        a=samples(self.q[-1],T,self.ids)
        b=samples(obs['used'][k],T,self.ids)
        assert a is not None and b is not None
        self.proof=dict(t=self.t,edge=self.ids,actual=a,estimated=b,bound=self.gt['ids'],
                        judged=self.est['ids'],rgb=str(obs['rgb'][k]),tip=T,
                        true_segment=self.q[-1,self.ids],estimated_segment=obs['used'][k,self.ids])
        assert self.est['ids']==self.ids
        assert bool(self.gt['ids'])==(mode=='fit' and not which)

    def panel(self,im,d,x,t):
        i=t-self.start
        done=t==self.t
        m=self.motion;s=self.room;v=self.view;T=m['tip'][i]
        assert m['tick'][i]==t
        cloth=blanket(s,self.q[i])
        full,hand=self.rig.world(i)
        shadow=v.shadow.copy()
        for obj in [cloth,*full]:raster(v,obj,v.cache,shadow,1)
        center=T[:3,3]-.009*T[:3,2]
        eye=np.array([1.28,-.55,.68] if self.which else [-1.,-.52,.55])
        v.cam=ortho(eye,center,v.w,v.h,.219)
        pic=paint(v,[self.floor]+s.frame+s.person+[cloth]+hand,shadow,True)
        draw=ImageDraw.Draw(pic)
        pt=(self.q[i,self.ids]@v.cam[:2,:3].T+v.cam[:2,3])/v.aa
        if done:assert pt.min()>8 and np.all(pt.max(axis=0)<np.array(v.size)-8)
        draw.line([tuple(p) for p in pt],INK,8)
        draw.line([tuple(p) for p in pt],GRN,4)
        for u,w in pt:
            draw.ellipse((u-7,w-7,u+7,w+7),outline=INK,fill=GRN,width=3)
        im.paste(pic,(x,144))
        label(d,x+15,159,f"开度 {1000*m['gap'][i]:.1f} mm")
        label(d,x+15,530,'所选边段   '+str(self.ids[0])+' → '+str(self.ids[1]))
        msg='靠近与闭合'
        if done:msg='实际夹住   /   判断夹住' if self.gt['ids'] else '实际夹空   /   判断夹住'
        text(d,x+910,112,msg,22,(GRN if self.gt['ids'] else RED) if done else FG,True,'rm')
        marker(d,x+14,616,'#7fd4ed','real')
        text(d,x+31,616,'实际被边',19,FG)
        if done:
            marker(d,x+169,616,GOLD,'rgb')
            text(d,x+187,616,'单帧预测',19,FG)
        text(d,x+908,616,'绿线为取样位置  ·  横向 x = ±8 mm',19,DIM,False,'rm')
        for axis in (0,1):
            graph(d,x+466*axis,641,local(self.q[i],T,self.ids),self.seen if done else None,axis)
        if done:
            a=self.proof['actual']
            caption=f"实际最浅 {a[:,0].min():+.2f} mm    最大偏离 {abs(a[:,1]).max():.2f} mm    绑定 {len(self.gt['ids'])} 点"
        else:caption='边段在两个截面上的样点都要落入浅绿色范围，并通过遮挡检查。'
        text(d,x+1,976,caption,21,(GRN if self.gt['ids'] else RED) if done else FG,True)

class Side(Track):
    def __init__(self,mode):
        super().__init__(PATH/mode,main=(912,514),detail=(450,272))
        self.mode=mode
        self.verified=y=read(measurement('supplement',KEY,mode))['row']
        assert y['passed']==0 and y['first']==int(mode=='fit')
        assert self.end==y['last_tick'] and y['receipt']==sha(self.path/'complete.json')
        self.zoom=[Pin(mode,i) for i in range(len(self.gt))]
        names=('initial.json','complete.json','frames.npz','motion.npz','estimate.npz','q120.zst',
               'observer.json','events.json','coverage.npz','intersections.npz','states.json','scores.json')
        self.proof=dict(mode=mode,path=self.path.relative_to(Z).as_posix(),
            files={k:sha(self.path/k) for k in names},last=self.end,closures=[p.proof for p in self.zoom],
            S1=y['S1_pct'],S2=y['S2_pct'],first_hit=y['first_hit'],passed=y['passed'])
        assert all(self.proof['files'][k]==read(measurement('supplement',KEY,mode))['files'][k]['sha256'] for k in names)

    def panel(self,im,d,x,t):
        fit=self.mode=='fit'
        text(d,x,112,'双线拟合' if fit else '原版单帧',28,GRN if fit else W,True)
        for z in self.zoom:
            if z.start<=t<=z.t:
                z.panel(im,d,x,t)
                return
        i=(min(t,self.end)-START)//5
        main,top,near=self.pics(i)
        im.paste(main,(x,144))
        im.paste(near,(x,672))
        im.paste(top.transpose(Image.Transpose.ROTATE_180),(x+462,672))
        label(d,x+14,158,'右小腿覆盖   '+f'{self.count[i]/94:.2f}%')
        label(d,x+14,686,f"绑定 {self.v['count'][i]} 点     开度 {1000*self.v['gap'][i]:.1f} mm")
        label(d,x+476,686,'顶视覆盖')
        phase=STAGE.get(self.v['phase'][i],self.v['phase'][i])
        status='脚本控制'
        if t in self.net:status='网络控制'
        color=FG
        if t>=self.end:
            phase='整轮未通过'
            status=('停于逆解失败  ·  第 2695 步' if not fit else 'S2 覆盖不足，未落稳')
            color=RED
        elif t in self.hit:status='检测到相交';color=RED
        elif t in self.net and not self.v['count'][i]:status='空爪下发网络动作';color=GOLD
        text(d,x+912,112,status,23,color,True,'rm')
        label(d,x+14,604,phase)
        if t>self.end:label(d,x+763,604,'已结束  ·  定格',INK,GOLD)
        y=self.verified
        if t<=CLOSE[0]:msg='从空爪开始，使用同一帧顶视 RGB 和相同的初态。'
        elif not fit:msg=f"首抓误报夹住，初次相交在第 {y['first_hit']} 步。"
        elif t<4965:msg=f"首抓实际绑定两点，初次相交在第 {y['first_hit']} 步。"
        elif t<CLOSE[1]:msg=f"S1 右小腿覆盖 {y['S1_pct']:.2f}%，从当前被面重新选边。"
        elif t<self.end:msg='重抓误报夹住，后续动作没有带动被边盖回。'
        else:msg=f"S2 右小腿覆盖 {y['S2_pct']:.2f}%，低于验收要求的 90%。"
        text(d,x,976,msg,21,FG,True)


class Pair:
    def __init__(self):
        self.cases=[Side(m) for m in MODES]
        b,f=(i.verified for i in self.cases)
        for name in ('initial','camera_start','mesh_start','seed'):assert b[name]==f[name]
        assert b['last_tick']==2695 and f['last_tick']==END
        assert f['second']==0 and f['est_second']==1 and f['S1_safe'] and not f['S2_safe']
        assert b['first_hit']<CLOSE[0] and f['first_hit']<CLOSE[0]
        assert 'unreachable' in b['failure'] and not f['S2_stable']
        self.proof=dict(key=KEY,first=START,last=END,hz=120,display_hz=24,slow_before=BEFORE,
            holds={str(c):PAUSE for c in (*CLOSE,END)},cases=[r.proof for r in self.cases],
            source={k:sha(N/k) for k in ('pairfilm9.py','slow9.py','reclose9.py','triptych9.py','film9.py')})
    def frame(self,t):
        slow=next((i for i,c in enumerate(CLOSE) if c-BEFORE<=t<=c),None)
        im=Image.new('RGB',(1920,1080),INK)
        d=ImageDraw.Draw(im)
        text(d,30,41,'s92_0003',28,GRN,True)
        text(d,228,41,'同一初态下的两次执行',31,W,True)
        text(d,677,41,'H1 右臂   /   补充验证   ·   首抓局部拟合',22,DIM)
        speed=('首抓','重抓')[slow]+('定格' if t in CLOSE else '  ·  5 倍慢放') if slow is not None else ('结束定格' if t==END else '原速')
        text(d,1888,41,f'{speed}     物理步 {t}      {(t-START)/120:05.2f} s',23,FG,True,'rm')
        d.line((32,78,1888,78),'#456572',2)
        for x,col in zip([32,976],self.cases):col.panel(im,d,x,t)
        d.line((32,1008,1888,1008),'#43606b',4)
        d.line((32,1008,32+1856*(t-START)/(END-START),1008),GRN,4)
        if slow is None:
            note='全景、夹口和顶视均由执行轨迹补渲染。蓝色表示右小腿被覆盖，绿色表示露出。两组都只用顶视 RGB 控制。'
        elif t==CLOSE[0]:note='原版最大偏离超过 2 mm，拟合后夹住。但两组在闭合前都已有相交记录，首抓改善仍不足以通过整轮。'
        elif t==CLOSE[1]:note='右侧重抓。一个真实样点在夹口外，另一个法向偏离超过 10 mm。视觉估计的两个样点都在窗口内。'
        else:note='慢放逐个显示 120 Hz 执行世界的物理步。薄荷色线段标出选中的被边，闭合帧才叠加同刻的视觉估计。'
        text(d,32,1040,note,20,DIM)
        text(d,1888,1040,'M9.2    /    无 MPPI',20,GRN,True,'rm')
        return im

def init():
    global scene
    os.nice(6)
    scene=Pair()
def frame(t):return scene.frame(t).tobytes()

def render(workers,preview):
    folder=V/('preview_pair' if preview else 'pair_media')
    folder.mkdir(exist_ok=True)
    with lock(V/'paired_movie.lock'):
        start=time.time()
        review=Pair()
        if preview:
            for t in (*STILLS,5325):
                review.frame(t).save(folder/f'{KEY}_{t}.jpg',quality=93,subsampling=0)
            print('Preview ready',len(STILLS)+1,flush=True)
            return
        video=folder/(KEY+'.mp4')
        temp=folder/(KEY+'.tmp.mp4')
        assert not video.exists()
        ticks=list(times())
        count=0
        with mp.get_context('spawn').Pool(workers,initializer=init) as pool:
            ff=encoder(temp,threads=2,crf=17)
            try:
                for j,raw in enumerate(pool.imap(frame,ticks,chunksize=2)):
                    t=ticks[j]
                    if t in STILLS:
                        Image.frombytes('RGB',(1920,1080),raw).save(folder/f'{KEY}_{t}.jpg',quality=94,subsampling=0)
                    for _ in range(1+(PAUSE if t in (*CLOSE,END) else 0)):
                        ff.stdin.write(raw)
                        count+=1
                    if not j%96:print(KEY,j,len(ticks),round(time.time()-start,2),flush=True)
            finally:
                ff.stdin.close()
                assert ff.wait()==0
        check=probe(temp,count)
        temp.replace(video)
        dump(folder/(KEY+'.json'),dict(**review.proof,video=check,
            stills={k.name:sha(k) for k in sorted(folder.glob(KEY+'_*.jpg'))}))
        print('VERIFIED',check,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--preview',action='store_true')
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    render(a.workers,a.preview)
