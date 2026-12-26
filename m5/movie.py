"""Continuous 24 fps video. Every panel and statistic uses the same measured physics tick."""
import json
import subprocess
import sys
import os
import multiprocessing as mp
import time
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np
from replay import Movie,text,INK,WHITE,MUTED
from shots import Shots,COVER,OPENED,MAIN,DETAIL,TOP
from assess import save
from score import Rays,regions

TEAL = '#056e68'
SOFT = '#e5eff1'
BG = '#f6f9fa'
PHASE = {
 'S0':'停驻 / 初始覆盖', 'lower':'降低肩位', 'approach':'接近近侧被边','align':'对准被边',
 'narrow':'收拢夹指','close':'闭合夹指','lift_edge':'提起被边','clear_rim':'越过床沿',
 'to_knee':'向膝侧掀起','turn':'向床内翻折','place':'放低被边','let_go':'松开夹指',
 'clear_fold':'移开右手','return':'撤回右臂','withdraw':'撤离被面','stand_by':'等待复测',
 'settle_S1':'松爪后落稳','reorient':'重新选点','reach_fold':'接近外露被边','insert':'对准新抓点',
 'refine':'跟随被边微调','reclose':'再次闭合','free_fold':'提起折层','spread':'向脚侧展开',
 'to_foot':'盖回右小腿','drape':'放低被边','release':'松开夹指','clear_foot':'移开右手',
 'park':'回到停驻位','settle_S2':'松爪后落稳','lift':'抬升 5 cm','hold':'短暂停留',
 'open':'张开夹爪','settle_end':'自由落稳'
}
TITLE = dict(main='右臂掀被与盖回',plus20='初始偏移 +20 mm',minus20='初始偏移 −20 mm',miss='被边外抓空',short='短提放  /  5 cm',failed='未通过的掀被试验')


def tag(d,x,y,label):
    w = len(label)*22+34
    d.rounded_rectangle((x,y,x+w,y+42),7,INK)
    text(d,x+w*.5,y+21,label,21,WHITE,True,'mm')


def lineplot(d,hist,j,marks):
    x0,x1 = 365,1450
    yy = 1035
    y0 = 974
    def at(i):
        return x0+(x1-x0)*i/(len(hist)-1)
    d.rounded_rectangle((x0-8,y0-9,x1+8,yy+9),8,'#eaf0f3')
    for f in (.2,.9):
        y = round(yy-(yy-y0)*f)
        d.line((x0,y,x1,y),fill='#bfd0da',width=1)
    pts = [(at(i),yy-(yy-y0)*float(hist[i])) for i in range(j+1)]
    if len(pts)>1:
        d.line(pts,fill=TEAL,width=4,joint='curve')
    x,y = pts[-1]
    d.ellipse((x-6,y-6,x+6,y+6),fill=TEAL,outline=WHITE,width=2)
    for i,n in marks.items():
        if i<=j:
            u = at(i)
            d.line((u,y0-2,u,yy+2),fill=TEAL,width=2)
            text(d,u,1057,n,16,TEAL,True,'mm')


class Playback:
    def __init__(self,out,mode,lib,aa=2):
        self.out,self.mode = out,mode
        self.states = json.loads((out/'states.json').read_text())
        self.events = json.loads((out/'events.json').read_text())
        d = np.load(out/'raw.npz')
        self.d = {k:d[k] for k in ('tick','phase','gap','count','tip')}
        self.cam = Shots(out,d,aa=aa)
        self.select = np.arange(0,len(d['tick']),5)
        self.ticks = d['tick'][self.select]
        self.q = d['q'][self.select]
        assert self.ticks[-1]==d['tick'][-1] and (np.diff(self.ticks)==5).all()
        self.marks = {(v['tick']-int(self.ticks[0]))//5:k for k,v in self.states.items()}
        c = self.cam.s.cfg
        r = regions(c)['right_calf']
        self.xy = r.xy
        count,dist = Rays(lib).project(self.q,self.cam.s.faces,r,True)
        self.mask = np.isfinite(dist)
        self.fraction = count/len(r.xy)
        for i,name in self.marks.items():
            assert count[i]==self.states[name]['target']['covered']
        self.scan = [e for e in self.events if e['event']=='close']

    def frame(self,j):
        idx,t = self.select[j],int(self.ticks[j])
        mode = self.mode
        d = self.d
        a,b,c = self.cam.render(idx,self.q[j],self.xy,self.mask[j])
        im = Image.new('RGB',(1920,1080),BG)
        im.paste(a,(36,105))
        im.paste(b,(1136,105))
        im.paste(c,(1136,533))
        p = ImageDraw.Draw(im)
        p.rounded_rectangle((36,25,44,80),4,TEAL)
        text(p,64,51,'H1  /  '+TITLE[mode],39,INK,True)
        phase = d['phase'][idx]
        second = t>self.states.get('S1',dict(tick=10**9))['tick']
        section = ('02   盖回' if second else '01   掀开') if mode in ('main','minus20','plus20','failed') else '调试'
        text(p,617,54,section,26,TEAL,True)
        text(p,785,53,PHASE[phase],29,INK,True)
        text(p,1310,56,'右小腿覆盖',25,MUTED)
        text(p,1670,52,f'{self.fraction[j]:.2%}',42,TEAL,True,'rm')
        text(p,1884,54,'M5    /    SILR',23,MUTED,True,'rm')
        tag(p,52,121,'床边全景')
        tag(p,1152,121,'俯视投影')
        for x,col,name in ((1584,COVER,'已覆盖'),(1735,OPENED,'已露出')):
            p.ellipse((x,135,x+16,151),fill=col,outline=WHITE,width=1)
            text(p,x+27,143,name,21,INK,True)
        tag(p,1152,549,'夹爪随动')
        if mode in ('main','minus20','plus20'):
            for u,(n,rec) in enumerate(self.states.items()):
                if rec['tick']>t:
                    continue
                left = 52+u*193
                p.rounded_rectangle((left,887,left+182,929),7,INK if n!='S1' else TEAL)
                text(p,left+91,908,f"{n}    {rec['target']['fraction']:.2%}",22,WHITE,True,'mm')
        count = int(d['count'][idx])
        p.rounded_rectangle((1512,549,1867,591),7,TEAL if count else INK)
        text(p,1690,570,f"开口 {d['gap'][idx]*1000:4.1f} mm    /    绑定 {count} 点",21,WHITE,True,'mm')
        if count:
            grip = next(e for e in reversed(self.scan) if e['tick']<=t)
            mat = '  ·  '.join(map(str,grip['ids']))
            p.rounded_rectangle((1152,887,1436,929),7,INK)
            text(p,1294,908,'材料点    '+mat,21,WHITE,True,'mm')
        text(p,36,984,f"{(t-self.ticks[0])/120:05.2f} s",33,INK,True)
        text(p,36,1031,f"物理步  {t}   /   {self.ticks[-1]}",22,MUTED)
        text(p,319,981,'覆盖率',19,TEAL,True,'rm')
        text(p,319,1024,'0%',18,MUTED,False,'rm')
        lineplot(p,self.fraction,j,self.marks)
        text(p,1884,985,'EnJade   /   120 Hz   ·   控制 24 Hz',22,INK,True,'rm')
        text(p,1884,1028,'局部几何夹持    ·    仿真连续回放',22,MUTED,False,'rm')
        return im


def initialize_worker(out,mode,lib):
    global player
    player = Playback(out,mode,lib)


def frame_bytes(i):
    return player.frame(i).tobytes()


def render(out,mode,lib,preview=False):
    start = time.monotonic()
    folder = out/'media'
    folder.mkdir(exist_ok=True)
    if preview:
        m = Playback(out,mode,lib)
        for tick in sys.argv[5:]:
            i = (int(tick)-int(m.ticks[0]))//5
            m.frame(i).save(folder/(tick+'.jpg'),quality=94)
            print(tick,round(time.monotonic()-start,2),flush=True)
        return
    path = folder/(mode+'.mp4')
    ticks = np.load(out/'raw.npz')['tick'][::5]
    marks = {v['tick']:key for key,v in json.loads((out/'states.json').read_text()).items()}
    workers = max(1,int(os.getenv('M5_RENDER_WORKERS','5')))
    # Workers only render. Ordered imap feeds a single encoder, one frame per control interval.
    with mp.get_context('spawn').Pool(workers,initializer=initialize_worker,initargs=(out,mode,lib)) as pool:
        film = Movie(path,1920,1080,24)
        for j,pixels in enumerate(pool.imap(frame_bytes,range(len(ticks)))):
            film.p.stdin.write(pixels)
            if j%48==0:
                print(mode,j,len(ticks),round(time.monotonic()-start,2),flush=True)
            if ticks[j] in marks:
                im = Image.frombytes('RGB',(1920,1080),pixels)
                im.save(folder/('video_'+marks[ticks[j]]+'.jpg'),quality=96)
        film.finish()
    res = json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
                  '-show_entries','stream=width,height,nb_frames,codec_name,duration,r_frame_rate',
                  '-of','json',str(path)]))['streams'][0]
    assert int(res['nb_frames'])==len(ticks) and res['r_frame_rate']=='24/1'
    subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(path),'-f','null','-'],check=True)
    save(folder/(mode+'.json'),dict(**res,physics_ticks=ticks,overview=MAIN,top=TOP,
                                    detail=DETAIL,render_seconds=time.monotonic()-start))
    print(mode,'verified',res,flush=True)


if __name__=='__main__':
    render(Path(sys.argv[1]),sys.argv[2],sys.argv[3],len(sys.argv)>4)
