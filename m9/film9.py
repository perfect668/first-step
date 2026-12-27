"""Synchronized review of executed 3D states. No feedback to either controller."""
import os,sys,subprocess,argparse,time
import multiprocessing as mp
from pathlib import Path
from functools import lru_cache
import numpy as np
from PIL import Image,ImageDraw
from common9 import *
from progress9 import basic,CN
from film7 import room_for,Views,project,SCENE,encoder,probe,hit_map
from shots import TOP as BIRD,DETAIL
from replay import text,font
from quad7 import ACTION
from queue9 import atomic,lock,HALT

INK='#102532';INK2='#1d3645';W='#f9fbfb';FG='#e4eef1';DIM='#afc5cb'
GRN='#87e3c2';RED='#ff987f';GOLD='#ffcf80'
GROUPS=dict(zip(ARMS,('真值  /  网络','真值  /  网络 + MPPI','单帧 RGB  /  网络','单帧 RGB  /  网络 + MPPI')))
COLOR=dict(zip(ARMS,('#73c3ff','#91b1ff','#80dcca','#f1c889')))
STAGE=dict(ACTION,S0='初态落稳')
WIDE=(626,408)
SMALL=(296,185)
CAMERA=dict(SCENE,center=[-.06,-.27,.70],span=3.02)

def label(d,x,y,val,fg=W,bg=INK,px=18):
    w=int(d.textlength(val,font=font(px,True)))+22
    d.rounded_rectangle((x,y,x+w,y+px+13),radius=5,fill=bg)
    text(d,x+11,y+(px+11)/2,val,px,fg,True)

def why(r):
    if r['passed']:return '整轮通过'
    if r['first']==0:return '首抓夹空'
    if r['first'] is None:return '未完成首抓'
    if not r['est_first']:return '首抓误判为空'
    if r['rescan']==0:return '没有可行重抓点'
    if r['second']==0:return '重抓夹空'
    if r['second'] and not r['est_second']:return '重抓误判为空'
    if r['hit_pairs']:return '相交未过验收'
    if r['penetration']:return '被面穿透'
    if 'infeasible' in r['failure']:return '推演首步不可行'
    if 'speed' in r['failure']:return '速度超限'
    if 'unreachable' in r['failure']:return '逆解失败'
    if 'settling' in r['failure']:return '落稳超时'
    if 'exposure' in r['failure']:return '误露超限'
    if not r['S1_target']:return '掀开未达标'
    if not r['S2_target']:return '盖回未达标'
    return '整轮未通过'

class Track:
    def __init__(self,p,main=WIDE,detail=SMALL,camera=CAMERA):
        self.path=p
        self.group=g=p.name
        self.row=basic(p)
        self.end=self.row['last_tick']
        self.info=read(p/'condition.json')
        self.states=read(p/'states.json')
        self.gt=[e for e in read(p/'events.json') if e['event']=='close']
        self.est=[e for e in read(p/'observer.json') if e['event']=='estimated_close']
        self.hit=hit_map(p)
        self.ctrl={t['tick']+5:t for t in read(p/'timing.json') if t['cycle_ms'] is not None}
        self.net={}
        self.embedded={}
        if (p/'network.npz').is_file():
            n=load(p/'network.npz')
            for t,u,v in zip(n['tick'],n['action'],n['issued']):
                if np.isfinite(v).all():self.net[t+5]=np.linalg.norm(u-v)*1000.
        if (p/'decisions.npz').is_file():
            with np.load(p/'decisions.npz') as z:
                self.embedded={t+5:r for t,r in zip(z['tick'],z['reason'])}
        with np.load(p/'frames.npz') as z:
            self.v=d={k:z[k] for k in ('q','j','gap','tip','tick','phase','count')}
        np.testing.assert_array_equal(d['tick'],np.arange(1440,self.end+1,5))
        room=room_for(p)
        self.cam=Views(room,d,main,detail,camera)
        self.xy,self.count,self.mask=project(room,d)
        np.testing.assert_array_equal(self.count,load(p/'coverage.npz')['count'][::5])
        self.last=-1
        self.img=None

    def pics(self,i):
        if self.last!=i:
            self.img=self.cam.render(i,self.v['q'][i],self.xy,self.mask[i])
            self.last=i
        return self.img

    def heading(self,tick):
        g=self.group
        if tick>=self.end:
            return why(self.row)+('  ·  定格' if tick>self.end else ''),(GRN if self.row['passed'] else RED)
        if tick in self.hit:return '检测到相交',RED
        for j,e in enumerate(self.gt):
            if e['tick']<=tick<e['tick']+95:
                r='首抓' if not j else '重抓'
                actual,guess=bool(e['ids']),bool(self.est[j]['ids'])
                if actual==guess:return r+('夹住' if actual else '夹空'),GRN if actual else RED
                return ('实际夹住，判断为空' if actual else '实际夹空，判断夹住'),RED
        if tick in self.net:
            if g in 'AC':return '网络直接执行',W
            elif self.embedded[tick]:return '回退至网络动作',GOLD
            return f'推演修正 {self.net[tick]:.2f} mm',COLOR[g]
        return '脚本阶段',DIM

    def paint(self,im,d,x,y,tick):
        g=self.group
        tick0=min(tick,self.end)
        i=(tick0-1440)//5
        phase=STAGE.get(self.v['phase'][i],self.v['phase'][i])
        main,top,near=self.pics(i)
        d.rounded_rectangle((x,y,x+934,y+470),10,INK2)
        text(d,x+14,y+27,CN[g],27,COLOR[g],True)
        text(d,x+62,y+27,GROUPS[g],23,W,True)
        text(d,x+497,y+27,phase,21,FG,False,'mm')
        a,col=self.heading(tick)
        text(d,x+918,y+27,a,22,col,True,'rm')
        X,Y=x+5,y+55
        im.paste(main,(X,Y))
        im.paste(near,(X+632,Y))
        im.paste(top.transpose(Image.Transpose.ROTATE_180),(X+632,Y+223))
        if tick0 in self.hit:d.rectangle((X+632,Y,X+927,Y+184),outline=RED,width=4)
        label(d,X+10,Y+10,f'右小腿覆盖   {self.count[i]/94:.1f}%')
        if tick0>1440:
            stage='S0'
            for name in ('S1','S2'):
                if name in self.states and tick0>=self.states[name]['tick']:stage=name
            if stage!='S0':label(d,X+550,Y+10,stage,INK,'#d7e7e9')
        if tick>self.end:
            label(d,X+10,Y+366,f'结束于 {(self.end-1440)/120:.2f} s',FG,INK,17)
        elif tick0 in self.net:
            label(d,X+10,Y+366,f"本步 {self.ctrl[tick0]['cycle_ms']:.0f} ms",FG,INK,17)
        grip=int(self.v['count'][i])
        info=f"开度 {self.v['gap'][i]*1000:.1f} mm"
        text(d,X+640,Y+203,info,17,FG)
        text(d,X+919,Y+203,f'绑定 {grip} 点',18,GRN if grip else DIM,True,'rm')

class Four:
    def __init__(self,base):
        self.case=base.name.upper().replace('_','-')
        self.items=[Track(base/g) for g in ARMS]
        self.scene=self.items[0].info['scene']
        assert all(x.info['scene']==self.scene and x.row['test']==self.items[0].row['test'] for x in self.items)
        assert len({sha(x.path/'initial.json') for x in self.items})==1
        self.last=max(x.end for x in self.items)
        self.test='受扰' if self.items[0].info['disturb'] else '正常'

    def frame(self,tick):
        im=Image.new('RGB',(1920,1080),INK)
        d=ImageDraw.Draw(im)
        text(d,22,36,self.case,29,GRN,True)
        text(d,177,35,'H1 右臂掀被与盖回',31,W,True)
        text(d,538,36,f'同一初态   /   {self.test}组     ·     仿真实际执行     ·     24 Hz',22,DIM)
        text(d,1900,36,f'物理步 {tick}       {(tick-1440)/120:05.2f}  /  {(self.last-1440)/120:05.2f} s',23,W,True,'rm')
        for i,a in enumerate(self.items):a.paint(im,d,18+949*(i%2),74+481*(i//2),tick)
        t=(tick-1440)/max(1,self.last-1440)
        d.line((23,1038,1898,1038),'#43606b',4)
        d.line((23,1038,23+1875*t,1038),GRN,4)
        text(d,23,1058,'左侧为执行全景，右侧为夹爪和被面。推演只下发首步。',18,FG)
        text(d,1899,1058,'右小腿   蓝色为覆盖，绿色为露出     /     标注只用于复盘',18,DIM,False,'rm')
        return im

def init(base):
    global film
    os.nice(5)
    film=Four(base)
def frame(tick):return film.frame(tick).tobytes()

def render(base,dest,workers=5):
    dest.mkdir(parents=True,exist_ok=True)
    key=base.name
    times=[read(base/g/'result.json')['last'] for g in ARMS]
    assert len({sha(base/g/'initial.json') for g in ARMS})==1
    ticks=list(range(1440,max(times)+1,5))
    if len(ticks)==1:ticks=ticks*48
    start=time.time()
    out=dest/(key+'.mp4')
    temp=out.with_name(key+'.tmp.mp4')
    receipt=dest/(key+'.json')
    if receipt.exists():
        assert read(receipt)['video']['sha256']==sha(out)
        return
    stills=set([1440,max(times),*times])
    for g in ARMS:
        for r in read(base/g/'events.json'):
            if r['event'] in ('close','release','state'):stills.add(r['tick'])
    with mp.get_context('spawn').Pool(workers,initializer=init,initargs=(base,)) as pool:
        ff=encoder(temp,threads=3,crf=17)
        try:
            for i,pix in enumerate(pool.imap(frame,ticks,chunksize=2)):
                ff.stdin.write(pix)
                if ticks[i] in stills:
                    Image.frombytes('RGB',(1920,1080),pix).save(dest/(key+'_'+str(ticks[i])+'.jpg'),
                                                              quality=94,subsampling=0)
                if i%120==0:print('QUAD',key,i,len(ticks),round(time.time()-start,1),flush=True)
        finally:
            ff.stdin.close()
            assert ff.wait()==0
    check=probe(temp,len(ticks))
    temp.replace(out)
    dump(receipt,dict(video=check,source=[sha(base/g/'frames.npz') for g in ARMS],
         case=key,condition=base.parent.name,first=ticks[0],last=ticks[-1],stride=5,end_ticks=times,
         held_after_end=True,still_only=ticks[0]==ticks[-1],top_rotated_deg=180,camera=CAMERA,top=BIRD,grip=DETAIL,real_seconds=time.time()-start))
    print('REVIEW_READY',out,check,flush=True)

def preview(p,ticks):
    dest=Z/'dev/film'
    dest.mkdir(parents=True,exist_ok=True)
    s=Track(p)
    for t in ticks:
        im=Image.new('RGB',(954,490),INK)
        s.paint(im,ImageDraw.Draw(im),10,10,int(t))
        im.save(dest/(p.name+'_'+str(t)+'.jpg'),quality=95,subsampling=0)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('src')
    a.add_argument('--workers',type=int,default=5)
    a.add_argument('--preview',nargs='+',type=int)
    a.add_argument('--wait',action='store_true')
    opt=a.parse_args()
    base=Z/opt.src
    if opt.preview:preview(base,opt.preview)
    else:
        if opt.wait:
            while not all((base/g/'complete.json').is_file() for g in ARMS):
                if time.time()>HALT-500:raise SystemExit(75)
                time.sleep(10)
        with lock(Z/'locks'/('film-'+base.parent.name+'-'+base.name)):
            render(base,Z/'media'/base.parent.name,opt.workers)
