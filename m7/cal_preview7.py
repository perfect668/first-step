"""Debug-only registration and changed-focal previews, separate from raw observations."""
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from common7 import load,read,dump,root,sha
from sample7 import Sample,directory
from exercise7 import SERIES,TRIAL
from quad7 import text,palette,DEVICES,BG,PANEL,MINT,GOLD,PAPER,SOFT


def put(pic,image,x,y,w=760,h=428):
    im = Image.fromarray(image)
    r = min(w/im.width,h/im.height)
    z = im.resize((round(im.width*r),round(im.height*r)),Image.Resampling.LANCZOS)
    rect = (x+(w-z.width)//2,y+(h-z.height)//2)
    pic.paste(z,rect)
    return dict(offset=list(rect),size=list(z.size))


def replacement(dest):
    old = Sample(directory(TRIAL,series=SERIES))
    new = Sample(directory(TRIAL,version='head-focal-105-v2',series=SERIES))
    tick = 2132
    states = [s.at(tick,registration=False)[0] for s in [old,new]]
    for k in ['q','j','tip','gap','kinect_top_rgb','kinect_top_depth','orbbec_head_depth']:
        np.testing.assert_array_equal(states[0][k],states[1][k])
    assert not np.array_equal(states[0]['orbbec_head_rgb'],states[1]['orbbec_head_rgb'])
    f = read(dest/'replacement.json')
    pic = Image.new('RGB',(1600,1140),BG)
    d = ImageDraw.Draw(pic)
    text(d,34,45,'只替换头部彩色相机的焦距',36,PAPER,True)
    text(d,1564,45,f'同一物理步 {tick}    /    TR00    /    30 Hz',23,SOFT,False,'rm')
    meta = []
    for i,s in enumerate(states):
        x = 32+784*i
        text(d,x,110,['原始临时值','焦距增加 5%'][i],26,[MINT,GOLD][i],True)
        k = s['orbbec_head_rgb_K']
        text(d,x+755,110,f'fx  {k[0,0]:.2f}     fy  {k[1,1]:.2f}',21,SOFT,False,'rm')
        meta.append(put(pic,s['orbbec_head_rgb'],x,140,752,423))
    d.line((34,599,1566,599),'#37505b',2)
    text(d,34,638,'顶视彩色逐字节相同',25,MINT,True)
    text(d,818,638,'头部彩色变化幅度',25,GOLD,True)
    meta.append(put(pic,states[0]['kinect_top_rgb'],32,675,752,423))
    a,b = [s['orbbec_head_rgb'].astype('i2') for s in states]
    diff = np.max(np.abs(a-b),axis=2)
    color = np.minimum(1.,diff/48.)[...,None]
    im = np.rint([12,25,36]*(1-color)+[255,183,65]*color).astype('u1')
    meta.append(put(pic,im,816,675,752,423))
    text(d,1567,638,'亮度表示 RGB 三通道中的最大绝对差',18,SOFT,False,'rm')
    text(d,800,1118,f"共 {f['frames']} 帧    ·    两路原始 Z、顶视彩色、全部位姿、被面和动作标签完全相同",19,SOFT,False,'mm')
    pic.save(dest/'focal.jpg',quality=94,subsampling=0)
    return dict(tick=tick,pictures=meta,difference='clip(max_channel(abs(a-b))/48,0,1)')


def registered(dest):
    p = dest/'sample'
    s,c = load(p/'sample.npz'),read(p/'cameras.json')
    pic = Image.new('RGB',(1600,1140),BG)
    d = ImageDraw.Draw(pic)
    text(d,34,45,'把原始深度投影到彩色画面',36,PAPER,True)
    text(d,1564,45,'物理步 2130    /    TR00    /    24 Hz',23,SOFT,False,'rm')
    debug = {}
    for i,name in enumerate(DEVICES):
        op = c['devices'][name]['depth']
        top = 97+i*506
        depth = s[name+'_depth_in_rgb_m']
        rgb = s[name+'_rgb']
        text(d,34,top+12,['Kinect V2    /    床上方','Gemini 335L    /    头部'][i],24,MINT,True)
        text(d,818,top+12,'配准到 RGB    /    Z 伪彩叠加',23,GOLD,True)
        valid = np.isfinite(depth)
        text(d,1566,top+12,f'{valid.sum():,} 个有效投影像素',19,SOFT,False,'rm')
        lut = palette(i,op['unit_m'],op['invalid'])
        blend = rgb.copy().astype(float)
        blend[valid] = .19*rgb[valid]+.81*lut[np.rint(depth[valid]/op['unit_m']).astype(int)]
        debug[name] = dict(rgb=put(pic,rgb,32,top+49,752,423),
                     overlay=put(pic,blend.astype('u1'),816,top+49,752,423),valid=int(valid.sum()))
    text(d,800,1114,'只为有效像素着色。多个深度点落在同一像素时取最近的 Z，空洞保留原色。',20,SOFT,False,'mm')
    pic.save(dest/'registered.jpg',quality=94,subsampling=0)
    return debug


if __name__=='__main__':
    p = root()/'bundle/m7/evidence/cameras'
    dump(p/'preview_transforms.json',dict(focal=replacement(p),registered=registered(p)))
    print('CALIBRATION_PREVIEWS_READY')
