"""Matched 24 Hz three-way playback. No state interpolation, crossfades or phase warping."""
import argparse,json,multiprocessing as mp,os,subprocess,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from common7 import root,read,load,dump,sha,STAGES,PROTECT,spec,table
from measure7 import outcomes
from render import Room,View,flat
from replay import box,text,font,WHITE
from appearance7 import Rig
from shots import Shots,paint_mask,DETAIL,TOP,COVER,OPENED
from film6 import paint_exposure
from movie import PHASE
from score import Rays,regions

SIZE = (1920,1080)
COLORS = ('#395f94','#057565','#7149a5')
INK,DIM,PALE,BG = '#132a3e','#496072','#d4dfe5','#f3f6f8'
RED,AMBER = '#ad382b','#f3b949'
TITLE = ('M5 规则','动作网络','网络 + MPPI')
SCENE = dict(eye=[2.85,3.14,3.52],center=[-.052,-.24,.77],span=2.79)
PHASE.update(rescan='寻找重抓点')
FAIL = dict(no_regrasp='无可行重抓点',no_grasp='没有可达抓点',robot_collision='机器人相交',
            static_penetration='被面穿入支撑体',ik='逆解失败',empty1='首次夹空',empty2='二次夹空',
            predicted_infeasible='预测首步不可执行',speed_or_limit='速度或限位超限',stopped='执行中止')
for k,name in zip(('S0','S1','S2'),('初态','掀开','盖回')):
    for code,word in [('coverage','覆盖未达标'),('timeout','落稳超时'),('face','遮脸'),('exposure','误露超限')]:
        FAIL[k+'_'+code] = name+word


def pill(d,x,y,s,color=INK,px=18,fg=WHITE,right=False):
    w = int(d.textlength(s,font=font(px,True)))+24
    if right:
        x -= w
    d.rounded_rectangle((x,y,x+w,y+px+15),radius=6,fill=color)
    text(d,x+w*.5,y+px*.5+6,s,px,fg,True,'mm')


def drawtop(d,rec,j,n,tag=''):
    d.rectangle((0,0,1919,79),fill=INK)
    text(d,28,38,'M7',29,'#7ce2d3',True)
    text(d,122,37,'H1  右臂掀被与盖回',32,WHITE,True)
    x,y,a = (rec[k] for k in ('x_mm','y_mm','yaw_deg'))
    text(d,588,38,tag or rec['id'].upper(),26,'#99e2dd',True)
    text(d,816,38,f'X  {x:+.2f} mm      Y  {y:+.2f} mm      偏航  {a:+.3f}°',22,'#d7e5ee')
    text(d,1890,37,f'{j/24:05.2f}   /   {(n-1)/24:05.2f} s',28,WHITE,True,'rm')
    d.line((0,81,1919,81),fill=PALE,width=5)
    d.line((0,81,1919*j/max(1,n-1),81),fill='#26a199',width=5)


def room_for(src):
    room = Room(src)
    room.uv = np.indices((61,31)).reshape(2,-1).T*.03
    return room


class Views(Shots):
    def __init__(self,room,data,main=(608,487),small=(300,174),camera=SCENE):
        self.s = room
        self.rig = Rig(room,data['j'],data['gap'])
        self.tip = data['tip']
        self.main = View(room,main,'overview',override=camera)
        self.top = View(room,small,'top',override=TOP)
        self.close = View(room,small,'grasp',override=dict(DETAIL,center=[.45,-.28,.93]))
        self.floor = flat(box([0,0,-.07],[18,18,.14]),[222,230,234])


def hit_map(src):
    z = load(src/'intersections.npz')
    t,bad = z['tick'],z['first_face']>=0
    return {int(t[i]):set(z['pairs'][bad[i]].ravel()) for i in np.flatnonzero(bad.any(1))}


def views(cam,data,i,xy,masks,hits):
    a,b,c = cam.render(i,data['q'][i],xy,masks[i])
    if hits:
        # Flag contact on the debug frame, keep the CAD finish unchanged.
        ImageDraw.Draw(c).rectangle((0,0,c.width-1,c.height-1),outline=RED,width=4)
    return a,b,c


def project(room,data):
    lib = Path(os.environ['M5_LIB'])/'vertical.so'
    target = regions(room.cfg)['right_calf']
    count,d = Rays(lib).project(data['q'],room.faces,target,True)
    return target.xy,count,np.isfinite(d)


def timeline(d,x,y,values,i,n,col,events,failed):
    w,h = 598,43
    scale = lambda j:x+round(w*j/max(n-1,1))
    d.rounded_rectangle((x-4,y-5,x+w+4,y+h+4),5,'#e3ebef')
    for t in (.2,.9):
        v = y+round((1.-t)*h)
        d.line((x,v,x+w,v),fill='#c4d1da',width=1)
    coords = [(scale(j),y+h-round(f*h)) for j,f in enumerate(values[:i+1])]
    if len(coords)>1:
        d.line(coords,fill=col,width=3,joint='curve')
    for t in events:
        if t-1440<=5*i:
            pos = scale((t-1440)/5)
            d.line((pos,y-3,pos,y+h+3),fill='#b37415',width=2)
    if failed and failed-1440<=5*i:
        pos = scale((failed-1440)/5)
        d.line((pos,y-4,pos,y+h+4),fill=RED,width=3)
    xx,yy = coords[-1]
    d.ellipse((xx-4,yy-4,xx+4,yy+4),fill=col)


class Track:
    def __init__(self,src):
        r = self.row = outcomes(src)
        self.room = room = room_for(src)
        self.info = read(src/'condition.json')
        self.controls = {a['tick']+5:a['total_ms'] for a in read(src/'timing.json')}
        self.hits = hit_map(src)
        self.events = events = read(src/'events.json')
        self.releases = [e['tick'] for e in events if e['event']=='release']
        self.closes = [e['tick'] for e in events if e['event']=='close']
        self.states = read(src/'states.json')
        with np.load(src/'frames.npz') as z:
            self.d = data = {k:z[k] for k in ('j','tick','tip','gap','q','count','phase','ids')}
        self.ticks = data['tick']
        np.testing.assert_array_equal(self.ticks,np.arange(1440,r['last']+1,5))
        self.cam = Views(room,data)
        self.xy,count,self.mask = project(room,data)
        self.values = count/9400.
        np.testing.assert_array_equal(count,load(src/'coverage.npz')['count'][::5])
        self.actions = {}
        if (src/'decisions.npz').is_file():
            a = load(src/'decisions.npz')
            for t,u,v,w,fatal in zip(a['tick'],a['issued'],a['ref_action'][:,0],a['reason'],a['fatal']):
                if not fatal:
                    self.actions[t+5] = ('网络回退' if w else f'修正 {1000*np.linalg.norm(u-v):.2f} mm')
        self.cache = self.cache_index = None

    def draw(self,im,d,j,u,n,header):
        r = self.row
        i = min(j,len(self.ticks)-1)
        t = int(self.ticks[i])
        x = 24+632*u
        col = COLORS[u]
        freeze = j>i
        last = i==len(self.ticks)-1
        phase = PHASE.get(str(self.d['phase'][i]),str(self.d['phase'][i]))
        first = r.get('first_tick')
        failed = first is not None and t>=first
        if self.cache_index!=i:
            self.cache_index = i
            self.cache = views(self.cam,self.d,i,self.xy,self.mask,self.hits.get(t,set()))
        a,b,c = self.cache
        im.paste(a,(x,161))
        im.paste(b,(x,657))
        im.paste(c,(x+308,657))
        d.rounded_rectangle((x,99,x+47,146),9,col)
        text(d,x+23,121,'ABC'[u],29,WHITE,True,'mm')
        text(d,x+61,121,header,27,INK,True)
        text(d,x+410,124,'右小腿覆盖',19,DIM,False,'rm')
        text(d,x+606,119,f'{self.values[i]:.2%}',39,col,True,'rm')
        tag = '初态未落稳' if r['timeout_s0'] else ('结束 · 保留末帧' if freeze else phase)
        pill(d,x+11,173,tag,INK,19)
        text(d,x+594,190,f'第 {t} 步',17,INK,True,'rm')
        if failed:
            pill(d,x+11,217,FAIL[r['first_failure']]+f'  ·  {first}',RED,18)
        if not freeze and any(0<=t-v<42 for v in self.releases):
            pill(d,x+597,216,'已松爪',col,17,right=True)
        if last:
            label = '通过' if r['passed'] else '未通过'
            if r['margin_mm'] is not None:
                label += f"    二次捕获余量 {r['margin_mm']:+.3f} mm"
            pill(d,x+11,601,label,col if r['passed'] else RED,19)
        elif t in self.controls:
            label = f'决策 {self.controls[t]:.2f} ms'
            if t in self.actions:
                label += '    '+self.actions[t]
            pill(d,x+11,601,label,col,18)
        elif t in self.hits:
            pill(d,x+11,601,'检测到表面相交',RED,18)
        elif len(self.closes)>1 and 0<=t-self.closes[1]<60 and r['margin_mm'] is not None:
            pill(d,x+11,601,f"二次捕获余量 {r['margin_mm']:+.3f} mm",col,18)
        pill(d,x+6,662,'覆盖投影',INK,15)
        held = int(self.d['count'][i])
        pill(d,x+314,662,'夹持 '+str(held)+' 点',col if held else INK,15)
        if held:
            label = ' / '.join(map(str,self.d['ids'][i,:held]))
            pill(d,x+314,797,label,INK,14)
        for k,key in enumerate(('S0','S1','S2')):
            st = self.states.get(key)
            seen = st is not None and t>=st['tick']
            name = ('初始','掀开','盖回')[k]
            xk = x+206*k
            text(d,xk,866,name,19,DIM,True)
            val = format(r[key],'.2%') if seen else '—'
            if seen and not st['stable']:
                val = '超时'
            text(d,xk+183,864,val,27,(col if r.get(key+'_ok') else RED) if seen else '#92a3ac',True,'rm')
        loss = [r.get(k+'_max_loss') for k in ('S1','S2') if r.get(k+'_tick',10**8)<=t and r[k+'_stable']]
        label = (format(max(loss),'.2%') if loss else '—')
        text(d,x,913,'其余四区最大误露   '+label,19,DIM)
        text(d,x+604,913,f"夹爪开度   {self.d['gap'][i]*1000:.1f} mm",19,DIM,False,'rm')
        timeline(d,x+5,947,self.values,i,n,col,self.releases,first)


class Three:
    def __init__(self,dirs,tag=''):
        self.parts = [Track(p) for p in dirs]
        self.n = max(len(v.ticks) for v in self.parts)
        self.tag = tag
        self.scene = self.parts[0].info['scene']
        if not tag:
            for i,p in enumerate(self.parts):
                assert p.info['scene']==self.scene and p.info['group']=='ABC'[i]

    def frame(self,j):
        im = Image.new('RGB',SIZE,BG)
        d = ImageDraw.Draw(im)
        drawtop(d,self.scene,j,self.n,self.tag)
        for i,v in enumerate(self.parts):
            v.draw(im,d,j,i,self.n,TITLE[i] if not self.tag else ('原始规则','开发回放 1','开发回放 2')[i])
        for x,c,label in [(25,COVER,'已盖'),(141,OPENED,'露出')]:
            d.ellipse((x,1032,x+16,1048),fill=c)
            text(d,x+27,1040,label,19,DIM,True)
        text(d,293,1040,'曲线为右小腿覆盖率，金线为松爪，红线为首次失败。',19,DIM)
        text(d,1893,1040,'EnJade    /    仿真 120 Hz    ·    画面 24 fps    ·    同一物理步对齐',20,INK,True,'rm')
        return im



def stages(dirs,out,tag=''):
    image = Image.new('RGB',(1920,1300),BG)
    d = ImageDraw.Draw(image)
    rec = read(dirs[0]/'condition.json')['scene']
    text(d,32,47,'落稳检查    /    '+(tag or rec['id'].upper()),34,INK,True)
    for x,c,label in [(929,COVER,'右小腿已盖'),(1145,OPENED,'右小腿露出'),(1370,RED,'其他四区新增误露')]:
        d.ellipse((x,38,x+18,56),fill=c)
        text(d,x+31,47,label,20,DIM,True)
    text(d,1886,47,'2 mm 投影',20,DIM,True,'rm')
    for index,(key,label) in enumerate(zip(('S0','S1','S2'),('初始覆盖','掀开放手后','盖回放手后'))):
        text(d,327+529*index,114,key+'      '+label,24,INK,True)
    for u,folder in enumerate(dirs):
        r = outcomes(folder)
        color = COLORS[u]
        y = 150+363*u
        d.rounded_rectangle((24,y,1896,y+345),13,WHITE)
        pill(d,42,y+24,'ABC'[u],color,24)
        text(d,42,y+99,TITLE[u] if not tag else ('原始规则','开发回放 1','开发回放 2')[u],27,INK,True)
        text(d,42,y+163,'通过' if r['passed'] else '未通过',23,color if r['passed'] else RED,True)
        if not r['passed']:
            text(d,42,y+204,FAIL[r['first_failure']],21,RED,True)
            text(d,42,y+238,f"第 {r['first_tick']} 个物理步",19,DIM)
        if r.get('margin_mm') is not None:
            text(d,42,y+297,f"二次余量  {r['margin_mm']:+.3f} mm",19,INK,True)
        cam = View(room_for(folder),(501,222),'top',override=TOP)
        m = load(folder/'masks.npz')
        for j,k in enumerate(('S0','S1','S2')):
            x = 325+529*j
            if k not in r:
                d.rounded_rectangle((x,y+23,x+498,y+323),8,fill='#edf2f5')
                text(d,x+249,y+152,'未取得 '+k,25,DIM,True,'mm')
                text(d,x+249,y+200,'本回合已停止',19,DIM,False,'mm')
                continue
            assert m['names'][j]==k
            text(d,x,y+32,f"右小腿   {r[k]:.2%}",25,color if r[k+'_ok'] else RED,True)
            good = r[k+'_stable']
            text(d,x+498,y+32,f"第 {r[k+'_tick']} 步   "+('已落稳' if good else '超时'),19,
                 DIM if good else RED,True,'rm')
            pic = cam.render(m['q'][j])
            paint_mask(pic,cam,m['right_calf_xyz'][:,:2],m['right_calf_covered'][j])
            pic = pic.convert('RGBA')
            for reg in PROTECT:
                covered = m[reg+'_covered']
                paint_exposure(pic,cam,m[reg+'_xyz'],covered[0]&~covered[j])
            image.paste(pic,(x,y+65))
            desc = ('以初始已覆盖点为基准' if j==0 else f"四区最大误露   {r[k+'_max_loss']:.2%}")
            if not good:
                desc = '超时诊断帧'
            text(d,x,y+312,desc,19,DIM)
            text(d,x+498,y+312,f"头面遮挡   {r[k+'_head_points']} 点",19,DIM,False,'rm')
    text(d,32,1261,'每格取本组自己的落稳时刻。未得到盖回结果的回合保留空缺。',21,DIM)
    text(d,1888,1261,'M7   /   H1   +   EnJade',22,INK,True,'rm')
    image.save(out,optimize=True)


def encoder(path,threads=4,crf=19,rate=24):
    return subprocess.Popen(['ffmpeg','-nostdin','-loglevel','error','-y','-f','rawvideo',
          '-pix_fmt','rgb24','-video_size','1920x1080','-framerate',str(rate),'-i','-',
          '-an','-c:v','libx264','-vf','scale=out_color_matrix=bt709','-pix_fmt','yuv420p',
          '-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709',
          '-threads',str(threads),'-crf',str(crf),'-movflags','+faststart',str(path)],
          stdin=subprocess.PIPE)


def probe(path,frames,rate=24):
    info = json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
        '-show_entries','stream=width,height,nb_frames,codec_name,duration,r_frame_rate',
        '-of','json',str(path)]))['streams'][0]
    assert int(info['nb_frames'])==frames and info['r_frame_rate']==str(rate)+'/1'
    assert (info['width'],info['height'])==SIZE and info['codec_name']=='h264'
    subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(path),'-f','null','-'],check=True)
    return dict(**info,sha256=sha(path))


def worker(dirs,tag):
    global triplet
    triplet = Three(dirs,tag)


def pixels(i):
    return triplet.frame(i).tobytes()


def render(dirs,dest,key,tag=''):
    start = time.perf_counter()
    dest.mkdir(parents=True,exist_ok=True)
    ends = [read(p/'result.json')['last'] for p in dirs]
    assert all(t>=1440 and (t-1440)%5==0 for t in ends)
    steps = list(range(1440,max(ends)+1,5))
    static = len(steps)==1
    meta = dict(case=key,scene=read(dirs[0]/'condition.json')['scene'],label=tag,
             ticks=steps if not static else steps*72,hold_only=static,stop=ends,overview=SCENE,
             top=TOP,hand=DETAIL,sources=[sha(p/'frames.npz') for p in dirs])
    stages(dirs,dest/(key+'_stages.png'),tag)
    path = dest/(key+'.mp4')
    if static:
        im = Three(dirs,tag).frame(0)
        im.save(dest/(key+'_timeout.png'))
        ff = encoder(path)
        for i in range(72):
            ff.stdin.write(im.tobytes())
        ff.stdin.close()
        assert ff.wait()==0
    else:
        workers = int(os.getenv('M7_RENDER_WORKERS','5'))
        with mp.get_context('spawn').Pool(workers,initializer=worker,initargs=(dirs,tag)) as pool:
            ff = encoder(path)
            try:
                for i,pix in enumerate(pool.imap(pixels,range(len(steps)))):
                    ff.stdin.write(pix)
                    if i==min(188,len(steps)-1):
                        Image.frombytes('RGB',SIZE,pix).save(dest/(key+'_poster.jpg'),quality=93)
                    if i%96==0:
                        print(key,i,len(steps),round(time.perf_counter()-start,1),flush=True)
            finally:
                ff.stdin.close()
                rc = ff.wait()
            if rc:
                raise RuntimeError('ffmpeg error '+str(rc))
    info = probe(path,len(meta['ticks']))
    dump(dest/(key+'.json'),dict(**meta,**info,render_seconds=time.perf_counter()-start))
    print(key,'DECODED',info,flush=True)


if __name__=='__main__':
    arg = argparse.ArgumentParser()
    arg.add_argument('cases',nargs='*')
    opt = arg.parse_args()
    o = root()
    for key in opt.cases or read(o/'freeze.json')['keys']:
        assert spec(key)['split']=='comparison'
        src = o/'formal'/key
        assert (src/'pair.json').is_file()
        render([src/g for g in 'ABC'],o/'media',key)
