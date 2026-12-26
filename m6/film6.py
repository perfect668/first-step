"""Synchronized A/B video from the same elapsed physics tick, plus event-aligned overlays."""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import time
import numpy as np
from PIL import Image,ImageDraw
from render import Room,View,flat
from replay import box,text,INK,WHITE,MUTED
from shots import Shots,Rig,paint_mask,DETAIL,TOP,COVER,OPENED
from movie import PHASE
from score import Rays,regions,PROTECTED
from lock6 import read,keep
from paired import NAMES

COLORS = ('#315b9a','#04736a')
WARNING = '#b23c2e'
BG = '#f5f8fa'
MAIN6 = dict(eye=[2.85,3.14,3.52],center=[-.087,-.253,.755],span=3.46)
HEADS = ('M5 规则','规则 + MPPI')
STAGES = ('S0','S1','S2')


def badge(d,x,y,label,color=INK,px=20):
    from replay import font
    w = round(d.textlength(label,font=font(px,True)))+28
    d.rounded_rectangle((x,y,x+w,y+px+18),7,fill=color)
    text(d,x+w/2,y+px/2+9,label,px,WHITE,True,'mm')


def shift_label(y):
    return '标准初态' if not y else ('初始 Y 偏移  '+format(y,'+d')+' mm').replace('-','−')


def maximum(data):
    return max((data[k]['exposed'] or 0 for k in PROTECTED))


class Cameras(Shots):
    def __init__(self,room,record):
        self.s = s = room
        self.rig = Rig(s,record['j'],record['gap'])
        self.tip = record['tip']
        self.main = View(s,(920,568),'overview',override=MAIN6)
        self.top = View(s,(456,238),'top',override=TOP)
        self.close = View(s,(456,238),'grasp',override=dict(DETAIL,center=[.45,-.28,.93]))
        self.floor = flat(box([0,0,-.07],[18,18,.14]),[222,230,234])


class Track:
    def __init__(self,src,lib):
        self.room = room = Room(src)
        self.states = read(src/'states.json')
        self.scores = read(src/'scores.json')
        self.result = read(src/'result.json')
        self.timing = {x['tick']+5:x for x in read(src/'timing.json')} if (src/'timing.json').exists() else {}
        self.ok = self.states['S0']['stable']
        self.releases = [z['tick'] for z in read(src/'events.json') if z['event']=='release']
        self.edge = next((z['selected'] for z in read(src/'events.json') if z['event']=='rescan'),None)
        self.hits = self.hit_series(src)
        self.first_hit = min(self.hits,default=10**10)
        with np.load(src/'raw.npz') as d:
            self.d = {k:d[k][::5].copy() for k in ('tick','phase','gap','tip','j','count','ids','q')}
            self.ticks = self.d['tick']
            assert self.ticks[-1]==d['tick'][-1]
        self.cam = Cameras(room,self.d)
        region = regions(room.cfg)['right_calf']
        self.xy = region.xy
        self.count,dist = Rays(lib).project(self.d['q'],room.faces,region,True)
        self.masks = np.isfinite(dist)
        np.testing.assert_array_equal(self.count,np.load(src/'coverage.npz')['count'][::5])
        self.actions = {}
        if (src/'decisions.npz').is_file():
            with np.load(src/'decisions.npz') as z:
                self.actions = {t+5:(float(1000*np.linalg.norm(cmd-prior)),str(why))
                                for t,cmd,prior,why in zip(z['tick'],z['proposed'],z['prior'],z['reason'])}

    def hit_series(self,src):
        with np.load(src/'intersections.npz') as z:
            hits = z['first_face']>=0
            ticks,pairs = z['tick'],z['pairs']
            return {int(ticks[i]):set(pairs[hits[i]].ravel()) for i in np.flatnonzero(hits.any(1))}

    def draw(self,im,d,j,u):
        i = min(j,len(self.ticks)-1)
        t = int(self.ticks[i])
        x = 28+944*u
        col = COLORS[u]
        tinted = []
        if t in self.hits:
            for key,vertices,mesh in self.cam.rig.links:
                if key in self.hits[t]:
                    color = mesh[0][:,8:11]
                    tinted.append((color,color[0].copy()))
                    color[:] = [232,82,51]
        a,b,c = self.cam.render(i,self.d['q'][i],self.xy,self.masks[i])
        for color,original in tinted:
            color[:] = original
        im.paste(a,(x,147))
        im.paste(b,(x,723))
        im.paste(c,(x+464,723))
        d.rounded_rectangle((x,87,x+48,133),9,fill=col)
        text(d,x+24,109,'AB'[u],29,WHITE,True,'mm')
        text(d,x+65,109,HEADS[u],30,INK,True)
        if not self.result['passed']:
            reasons = self.result['reasons']
            if not self.ok:
                reason = '初态超时'
            elif 'no exposed foot edge' in reasons:
                reason = '无二次抓点'
            elif 'empty second pinch' in reasons:
                reason = '二次夹空'
            elif self.hits:
                reason = '连杆相交'
            elif any(v.startswith('unreachable pose') for v in reasons):
                reason = '逆解失败'
            else:
                reason = '验收未通过'
            badge(d,x+309,91,'结果 · '+reason,WARNING,18)
        text(d,x+685,109,'右小腿覆盖',22,MUTED,False,'rm')
        text(d,x+915,106,format(self.count[i]/9400,'.2%'),43,col,True,'rm')
        phase = PHASE.get(self.d['phase'][i],self.d['phase'][i])
        if not self.ok:
            phase = '初态未落稳 · 未启动'
        elif i<j:
            phase = '已结束 · 保留末帧'
        if i==len(self.ticks)-1 and 'no exposed foot edge' in self.result['reasons']:
            phase = '无可行二次抓点' + (' · 保留末帧' if i<j else '')
        elif i==len(self.ticks)-1 and 'empty second pinch' in self.result['reasons']:
            phase = '二次夹空' + (' · 保留末帧' if i<j else '')
            if self.edge:
                from capture6 import details
                e = self.edge['i']
                state = details(self.d['q'][i],self.d['tip'][i],e)
                if state.get('margin_mm',0)<0:
                    label = f"被边 {e}–{e+1}   ·   采样点越界 {-state['margin_mm']:.3f} mm"
                    badge(d,x+14,661,label,WARNING,19)
        elif t in self.hits and i==j:
            phase += '  /  红色连杆相交'
        failed_end = i==len(self.ticks)-1 and not self.result['passed']
        badge(d,x+14,162,phase,WARNING if not self.ok or t in self.hits or failed_end else INK,21)
        text(d,x+900,183,f'第 {t} 步',20,INK,True,'rm')
        if i==j and any(0<=t-r<=45 for r in self.releases):
            elapsed = min(t-r for r in self.releases if t>=r)
            badge(d,x+14,211,'松爪' if not elapsed else f'松爪后 {elapsed} 步',col,18)
        if t in self.timing:
            ms = self.timing[t]['total_ms']
            detail = f'决策 {ms:.1f} ms'
            if t in self.actions:
                change,why = self.actions[t]
                detail += '   ·   '+('规则回退' if why else f'修正 {change:.2f} mm')
            badge(d,x+14,661,detail,col,19)
        if t>=self.first_hit and t not in self.hits and i<len(self.ticks)-1:
            badge(d,x+731,660,'已检出相交',WARNING,19)
        if i==len(self.ticks)-1:
            label = ('初态超时' if not self.ok else ('通过' if self.result['passed'] else '未通过'))
            label = '未通过 · 连杆相交' if self.hits else label
            badge(d,x+711,660,label,col if self.result['passed'] else WARNING,21)
        badge(d,x+9,732,'覆盖投影',INK,17)
        n = self.d['count'][i]
        badge(d,x+473,732,'绑定 '+str(n)+' 点',col if n else INK,17)
        if n:
            badge(d,x+473,917,' · '.join(map(str,self.d['ids'][i,:n])),INK,16)
        for m,key in enumerate(STAGES):
            state = self.states.get(key)
            reached = state and state['tick']<=t
            xx = x+m*211
            val = format(state['target']['fraction'],'.2%') if reached else '—'
            text(d,xx,1002,key+('!' if reached and not state['stable'] else ''),22,MUTED,True)
            text(d,xx+49,1000,val,29,col if reached else '#8ca0a5',True)
        loss = [maximum(self.scores[k]) for k in STAGES[1:] if k in self.states and self.states[k]['stable'] and self.states[k]['tick']<=t]
        text(d,x+916,1002,'最大误露   '+(format(max(loss),'.2%') if loss else '—'),23,INK,True,'rm')


class Pair:
    def __init__(self,a,b,lib):
        self.tracks = [Track(a,lib),Track(b,lib)]
        self.n = max(len(z.ticks) for z in self.tracks)
        self.shift = self.tracks[0].result['shift_mm']

    def frame(self,j):
        im = Image.new('RGB',(1920,1080),BG)
        d = ImageDraw.Draw(im)
        text(d,28,39,'H1  /  右臂掀被与盖回',33,INK,True)
        text(d,550,39,shift_label(self.shift),25,INK,True)
        text(d,1055,39,'M6     ·     EnJade     /     120 Hz',21,MUTED,True)
        text(d,1892,39,f'{j/24:05.2f}  /  {(self.n-1)/24:05.2f} s',28,INK,True,'rm')
        d.line((28,70,1892,70),fill='#c9d8de',width=3)
        d.line((28,70,28+1864*j/max(1,self.n-1),70),fill='#14746e',width=4)
        for u,track in enumerate(self.tracks):
            track.draw(im,d,j,u)
        for x,c,label in [(28,COVER,'覆盖'),(160,OPENED,'露出')]:
            d.ellipse((x,1040,x+17,1057),fill=c)
            text(d,x+30,1049,label,20,MUTED,True)
        text(d,956,1049,'按仿真时间同步   /   每帧 5 个物理步   /   决策耗时按实际计算时间记录',20,MUTED,False,'mm')
        text(d,1892,1049,'局部几何夹持   ·   2 mm 投影',20,MUTED,False,'rm')
        return im

def paint_exposure(im,cam,xyz,lost):
    if not np.any(lost):
        return
    from scipy.ndimage import maximum_filter
    pix = np.rint(cam.xy(xyz[lost])*2).astype(int)
    mask = np.zeros((2*im.height,2*im.width),np.uint8)
    mask[pix[:,1],pix[:,0]] = 225
    layer = Image.new('RGBA',(im.width*2,im.height*2),WARNING)
    layer.putalpha(Image.fromarray(maximum_filter(mask,2)))
    im.alpha_composite(layer.resize(im.size,Image.Resampling.LANCZOS))


def stage_card(src,cam,im,d,y,u):
    s = read(src/'states.json')
    scores = read(src/'scores.json')
    result = read(src/'result.json')
    color = COLORS[u]
    m = np.load(src/'masks.npz')
    badge(d,33,y,'AB'[u]+'    '+HEADS[u],color,22)
    label = ('初态超时 · 未启动' if not s['S0']['stable'] else
             ('通过' if result['passed'] else '未通过'))
    text(d,1881,y+20,label,24,color if result['passed'] else WARNING,True,'rm')
    for i,name in enumerate(STAGES):
        x = 33+i*623
        d.rounded_rectangle((x,y+52,x+605,y+462),11,WHITE)
        text(d,x+15,y+87,name+('   初始','   掀开后','   盖回后')[i],24,INK,True)
        if name not in s:
            desc = '未取得落稳结果'
            if 'empty second pinch' in result['reasons']:
                desc = '二次夹空，未盖回'
            elif 'no exposed foot edge' in result['reasons']:
                desc = '无可行二次抓点'
            elif not s['S0']['stable']:
                desc = '初态未稳，未启动'
            elif any(r.startswith('unreachable pose') for r in result['reasons']):
                desc = '逆解失败，未取得落稳结果'
            text(d,x+303,y+257,desc,26,MUTED,True,'mm')
            continue
        assert m['names'][i]==name
        score = scores[name]
        a = score['right_calf']
        t = s[name]['tick']
        text(d,x+589,y+87,f"右小腿  {a['fraction']:.2%}",29,color,True,'rm')
        image = cam.render(m['q'][i])
        paint_mask(image,cam,m['right_calf_xyz'][:,:2],m['right_calf_covered'][i])
        image = image.convert('RGBA')
        for reg in PROTECTED:
            masks = m[reg+'_covered']
            paint_exposure(image,cam,m[reg+'_xyz'],masks[0]&~masks[i])
        if not s[name]['stable'] and name=='S0':
            extent = np.load(src/'windows.npz')['S0_extent']
            pos = m['q'][i,extent.argmax()]
            px,py = cam.xy(pos)
            pen = ImageDraw.Draw(image)
            pen.ellipse((px-10,py-10,px+10,py+10),outline=WHITE,width=6)
            pen.ellipse((px-10,py-10,px+10,py+10),outline=WARNING,width=3)
        im.paste(image,(x+8,y+116))
        detail = '已落稳' if s[name]['stable'] else '未落稳'
        text(d,x+13,y+393,f'第 {t} 步  ·  '+detail,19,INK if s[name]['stable'] else WARNING,True)
        text(d,x+589,y+393,f"{a['covered']:,}  /  9,400 点",19,INK,False,'rm')
        if i:
            text(d,x+13,y+434,f"右大腿误露  {score['right_thigh']['exposed']:.2%}",19,MUTED,True)
            text(d,x+589,y+434,f"四区最大  {maximum(score):.2%}",19,MUTED,True,'rm')
        elif s[name]['stable']:
            text(d,x+13,y+434,'以各区初始已覆盖点为分母',19,MUTED)
        else:
            win = s[name]['window']
            text(d,x+13,y+434,f"最大位移范围  {win['max_extent_mm']:.2f} mm   /   阈值 7.5 mm",19,WARNING,True)


def overlays(base,media,shift):
    im = Image.new('RGB',(1920,1130),BG)
    d = ImageDraw.Draw(im)
    heading = '落稳覆盖图' if read(base/'pair.json')['comparable'] else '初态检查'
    text(d,33,45,heading+'   /   '+shift_label(shift),34,INK,True)
    for x,c,label in [(940,COVER,'右小腿已盖'),(1150,OPENED,'右小腿露出'),(1360,WARNING,'其余四区新增误露')]:
        d.ellipse((x,34,x+20,54),fill=c)
        text(d,x+31,44,label,21,MUTED,True)
    text(d,1882,44,'2 mm 投影',21,MUTED,True,'rm')
    for i,group in enumerate('AB'):
        src = base/group
        room = Room(src)
        cam = View(room,(590,251),'top',override=TOP)
        stage_card(src,cam,im,d,92+484*i,i)
    if read(base/'pair.json')['comparable']:
        label = '各图按本组事件取帧，松爪后继续撤手并检查落稳。视频则按物理步同步。'
    else:
        label = '未形成可比配对。红圈标出最后 60 步内位移范围最大的材料点。'
    text(d,33,1087,label,22,MUTED)
    text(d,1882,1087,'M6     /     H1   +   EnJade',21,MUTED,True,'rm')
    im.save(media/(base.name+'_stages.png'),optimize=True)


def start_worker(root,lib):
    global player
    player = Pair(root/'A',root/'B',lib)


def make_frame(j):
    return player.frame(j).tobytes()


def render(root,shift,case,images_only=False):
    start = time.monotonic()
    lib = root/'lib/vertical.so'
    base = root/case
    media = root/'media'
    media.mkdir(exist_ok=True)
    overlays(base,media,shift)
    print(case,'overlays',round(time.monotonic()-start,2),flush=True)
    if images_only:
        return
    ends = []
    for group in 'AB':
        z = np.load(base/group/'raw.npz')
        ticks = z['tick']
        assert ticks[0]==1440 and np.all(np.diff(ticks)==1) and (len(ticks)-1)%5==0
        ends.append(int(ticks[-1]))
    ticks = list(range(1440,max(ends)+1,5))
    meta = dict(physics_ticks=ticks,stop_ticks=ends,overview=MAIN6,top=TOP,detail=DETAIL,
                case=case,shift_mm=shift)
    if len(ticks)==1:
        im = Pair(base/'A',base/'B',lib).frame(0)
        im.save(media/(case+'_timeout.png'),optimize=True)
        keep(media/(case+'.json'),dict(**meta,nb_frames=1,codec_name='png'))
        print(case,'no manipulation',flush=True)
        return
    path = media/(case+'.mp4')
    workers = max(1,int(os.getenv('M6_RENDER_WORKERS','5')))
    with mp.get_context('spawn').Pool(workers,initializer=start_worker,initargs=(base,lib)) as pool:
        ff = subprocess.Popen(['ffmpeg','-loglevel','error','-nostdin','-y','-f','rawvideo',
               '-pix_fmt','rgb24','-video_size','1920x1080','-framerate','24','-i','-',
               '-c:v','libx264','-pix_fmt','yuv420p','-threads','4','-crf','19','-movflags',
               '+faststart',str(path)],stdin=subprocess.PIPE)
        try:
            for i,pixels in enumerate(pool.imap(make_frame,range(len(ticks)))):
                ff.stdin.write(pixels)
                if not i%72:
                    print(case,i,len(ticks),round(time.monotonic()-start,2),flush=True)
        finally:
            ff.stdin.close()
            rc = ff.wait()
        if rc:
            raise RuntimeError('encoding error '+str(rc))
    info = json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
                 '-show_entries','stream=width,height,nb_frames,codec_name,duration,r_frame_rate',
                 '-of','json',str(path)]))['streams'][0]
    assert int(info['nb_frames'])==len(ticks) and info['r_frame_rate']=='24/1'
    subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(path),'-f','null','-'],check=True)
    keep(media/(case+'.json'),dict(**meta,**info,render_seconds=time.monotonic()-start))
    print(case,'decoded',info,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('cases',nargs='*')
    parser.add_argument('--images-only',action='store_true')
    args = parser.parse_args()
    assert set(args.cases)<=set(NAMES.values())
    for y,name in NAMES.items():
        if not args.cases or name in args.cases:
            render(args.root,y,name,args.images_only)
