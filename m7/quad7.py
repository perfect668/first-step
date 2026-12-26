"""Synchronized review only. The archive has unannotated RGB and independent raw Z."""
import argparse,subprocess
from pathlib import Path
from functools import lru_cache
import numpy as np
from PIL import Image,ImageDraw
from common7 import load,read,dump,sha,root,teacher
from streams7 import DepthReader,rawreader,ffmpeg
from sample7 import directory,Sample
from camera_check7 import TICKS,TITLES,DEVICES
from replay import text

W,H = 1920,1200
BG = '#0c1821'
PANEL = '#152733'
SOFT = '#a3bac6'
PAPER = '#f3f7fa'
GOLD = '#ffc65f'
MINT = '#6ee3d0'
EVENTS = [(1440,'S0   初始落稳'),(1815,'首次闭合'),(2130,'越过床沿'),(2775,'首次松爪'),
          (3720,'S1   掀开落稳'),(4175,'二次闭合'),(4735,'盖回松爪'),(5230,'S2   盖回落稳')]
LIMITS = [(1.15,2.30),(.30,1.65)]
ACTION = dict(lower='降低手臂',approach='接近被边',align='夹爪对准',narrow='收窄夹口',
     close='首次夹取',lift_edge='起提被边',clear_rim='越过床沿',to_knee='拉向膝部',
     turn='转向',place='放下被角',let_go='张开夹爪',clear_fold='避开褶皱',
     return_='撤回手臂',withdraw='撤离床面',stand_by='返回待机',settle_S1='等待掀开落稳',
     reorient='调整朝向',reach_fold='接近折边',insert='插入夹指',refine='调整抓点',
     reclose='二次夹取',free_fold='提起折边',spread='铺展被面',to_foot='拉向脚端',
     drape='盖回小腿',release='松开夹爪',clear_foot='离开床尾',park='手臂归位',
     settle_S2='等待盖回落稳')
ACTION['return'] = ACTION.pop('return_')
PALETTE = [[255,213,113],[235,121,59],[184,77,94],[103,68,133],
           [47,93,148],[22,155,163],[88,206,178],[198,239,194]][::-1]
INVALID = [9,17,25]


@lru_cache(None)
def palette(index,unit,invalid):
    a,b = LIMITS[index]
    x = np.linspace(a,b,len(PALETTE))
    ramp = np.arange(65536)*unit
    lut = np.stack([np.interp(ramp,x,y) for y in np.array(PALETTE).T],axis=1).astype('u1')
    lut[invalid] = INVALID
    return lut


def grid(config,data,tick,phase,i,n):
    pic = Image.new('RGB',(W,H),BG)
    d = ImageDraw.Draw(pic)
    text(d,34,39,'H1    /    双相机同步回放',34,PAPER,True)
    text(d,465,42,'M7     ·     TR00     ·     规则示范',21,SOFT)
    title = ACTION.get(phase,phase)
    if tick in TICKS:
        title = TITLES[TICKS.index(tick)]
    text(d,1040,39,title,29,GOLD,True,'mm')
    text(d,1885,39,f'{i+1:03d} / {n}      ·      物理步 {tick}      ·      {tick/120:06.3f} s',23,PAPER,True,'rm')
    for row,name in enumerate(DEVICES):
        model = config['devices'][name]
        y = 80+row*519
        for col,(ch,x) in enumerate([('rgb',32),('depth',962)]):
            end = 948 if not col else 1888
            d.rounded_rectangle((x,y,end,y+504),13,fill=PANEL)
            op = model[ch]
            label = ['床上方   /   Kinect V2','头部   /   Gemini 335L'][row]
            text(d,x+22,y+27,label,23,PAPER,True)
            kind = 'RGB 彩色' if not col else 'Z 深度'
            text(d,end-22,y+27,kind+f"    {op['width']} × {op['height']}",21,SOFT,False,'rm')
            frame = data[name+'_'+ch]
            if not col:
                resized = Image.fromarray(frame).resize((784,441),Image.Resampling.LANCZOS)
                pic.paste(resized,(x+(end-x-784)//2,y+52))
            else:
                lut = palette(row,op['unit_m'],op['invalid'])
                width = round(441*op['width']/op['height'])
                small = Image.fromarray(frame).resize((width,441),Image.Resampling.NEAREST)
                pic.paste(Image.fromarray(lut[np.asarray(small)]),(x+(758-width)//2,y+52))
                x0,y0,width = end-139,y+91,18
                a,b = LIMITS[row]
                gradient = np.repeat(lut[np.rint(np.linspace(a,b,310)/op['unit_m']).astype(int)][:,None],width,1)
                pic.paste(Image.fromarray(gradient),(x0,y0))
                for k,v in enumerate(np.linspace(a,b,4)):
                    y1 = y0+round(k*309/3)
                    d.line((x0+width+1,y1,x0+width+6,y1),SOFT,2)
                    text(d,x0+width+12,y1,f'{v:.2f} m',18,PAPER)
                text(d,x0-1,y+56,'近',17,SOFT)
                text(d,x0-1,y+430,'远',17,SOFT)
                d.rectangle((x0,y+457,x0+18,y+475),tuple(INVALID))
                text(d,x0+28,y+466,'无效',17,SOFT)
    start,end = 394,1784
    text(d,36,1137,'24 Hz    /    控制步对齐',23,PAPER,True)
    text(d,36,1170,'仿真临时参数    ·    深度仅作伪彩预览',17,SOFT)
    locate = lambda t:round(start+(t-1440)*(end-start)/(5230-1440))
    d.line((start,1134,end,1134),'#334753',5)
    d.line((start,1134,locate(tick),1134),MINT,5)
    for t,s in EVENTS:
        x = locate(t)
        fill = MINT if t<=tick else SOFT
        d.ellipse((x-5,1129,x+5,1139),fill=fill)
        text(d,x,1167,s,18,fill,t<=tick,'mm')
    x = locate(tick)
    d.ellipse((x-8,1126,x+8,1142),fill=GOLD,outline=BG,width=2)
    return pic


def trial(dest,tick=2130):
    from optics7 import Render,settings
    p = teacher('tr00')
    f = load(p/'frames.npz')
    i = int(np.searchsorted(f['tick'],tick))
    assert f['tick'][i]==tick
    m = {k:v[i:i+1] for k,v in f.items()}
    model = Render(p,settings(),m)
    img = {k:a for k,(a,_) in model.frame(0,tick,m['q'][0]).items()}
    grid(model.config,img,tick,m['phase'][0],i,len(f['tick'])).save(dest,quality=94)


def movie(media,report):
    p = directory('teacher/tr00')
    s = Sample(p)
    cfg = s.cfg
    reader = {}
    dep = {}
    n = len(s.index['tick'])
    assert n==759
    media.mkdir(parents=True,exist_ok=True)
    report.mkdir(parents=True,exist_ok=True)
    dest = media/'rgbd.mp4'
    for k,meta in s.info['streams'].items():
        assert meta['fps']==24 and meta['decoded']==meta['frames']==n
        np.testing.assert_array_equal(s.index['tick'],s.index[k+'_tick'])
        q = p/meta['file']
        if k.endswith('_rgb'):
            reader[k] = subprocess.Popen(rawreader(q),stdout=subprocess.PIPE)
        else:
            dep[k] = DepthReader(q)
    cmd = [ffmpeg(),'-nostdin','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24',
           '-video_size',f'{W}x{H}','-framerate','24','-i','pipe:0','-an','-c:v','libx264',
           '-threads','3','-preset','fast','-crf','18','-filter_threads','1','-g','24',
           '-vf','scale=out_color_matrix=bt709','-colorspace','bt709','-color_primaries','bt709',
           '-color_trc','bt709','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)]
    enc = subprocess.Popen(cmd,stdin=subprocess.PIPE)
    for i,tick in enumerate(s.index['tick']):
        data = {}
        for key,rd in reader.items():
            h,w = s.info['streams'][key]['shape']
            data[key] = np.frombuffer(rd.stdout.read(h*w*3),np.uint8).reshape(h,w,3)
        for key,rd in dep.items():
            data[key] = rd.at(i)
        pic = grid(cfg,data,tick,s.state['phase'][i],i,n)
        if tick in TICKS:
            pic.save(report/f'frame-{tick}.jpg',quality=92,subsampling=0,optimize=True)
            for key in reader:
                np.testing.assert_array_equal(s.picture(key,i),data[key])
        enc.stdin.write(pic.tobytes())
        if i%120==0:
            print('VIDEO',i,tick,flush=True)
    enc.stdin.close()
    for rd in reader.values():
        assert rd.stdout.read()==b'' and rd.wait()==0
    assert enc.wait()==0
    dump(report/'review.json',dict(source=sha(p/'capture_complete.json'),episode=s.info['episode'],
         frames=n,fps=24,dimensions=[W,H],duration_s=n/24,limits=LIMITS,palette=PALETTE,
         invalid=INVALID,sha256=sha(dest),keyframes=[dict(tick=t,event=e,frame=(t-1440)//5,
         time_s=(t-1440)/120) for t,e in zip(TICKS,TITLES)]))
    print('QUAD_READY',sha(dest),n,dest.stat().st_size,flush=True)


if __name__=='__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--trial',type=Path)
    a.add_argument('--tick',type=int,default=2130)
    z = a.parse_args()
    if z.trial:
        trial(z.trial,z.tick)
    else:
        movie(root()/'media',root()/'bundle/m7/evidence/cameras/keyframes')
