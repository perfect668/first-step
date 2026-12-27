"""Two archived, self-contained, same-clock sensor and material examples."""
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from common9 import Z,TOP,FILES,read,load,sha,dump,array_sha
from optics7 import Render,settings
from streams7 import DepthReader,read_rgb
from perception9 import crop
from replay import text
from features7 import IDS
from queue9 import lock

def false_color(z):
    # Common mm colour scale for both depth cameras, 0 means no return.
    pal=np.array([[32,42,84],[26,92,142],[28,141,148],[72,181,123],
                  [164,209,81],[255,227,95]])
    fx=np.linspace(250,3000,len(pal))
    im=np.stack([np.interp(z,fx,pal[:,j]) for j in range(3)],-1).astype('u1')
    im[z==0]=[15,29,40]
    return Image.fromarray(im)

def make_board(values,tick,out):
    im=Image.new('RGB',(1880,1240),'#112937')
    d=ImageDraw.Draw(im)
    text(d,34,49,'M9-00   /   丙',29,'#83dec1',True)
    text(d,318,49,'四路同步图像',35,'#ffffff',True)
    text(d,1845,49,f'物理步 {tick}    ·    {(tick-1440)/120:.3f} s    ·    rig-v2',25,'#dfedf0',True,'rm')
    d.line((35,96,1845,96),'#4f7480',width=2)
    for i,(key,label) in enumerate([(TOP,'Kinect V2   顶视 RGB'),('orbbec_head_rgb','Gemini 335L   头部 RGB'),
                      ('kinect_top_depth','Kinect V2   顶视光轴深度'),('orbbec_head_depth','Gemini 335L   头部光轴深度')]):
        a=values[key]
        pic=Image.fromarray(a) if i<2 else false_color(a)
        x=34+(i%2)*918;y=133+(i//2)*513
        text(d,x,y,label,25,'#f4f8f9',True)
        text(d,x+883,y,'唯一视觉输入' if not i else '仅诊断',22,'#83dec1' if not i else '#b4cbd3',True,'rm')
        d.rectangle((x,y+29,x+886,y+470),fill='#0e1c28')
        ratio=min(886/pic.width,441/pic.height)
        pic=pic.resize((round(pic.width*ratio),round(pic.height*ratio)),Image.Resampling.LANCZOS)
        im.paste(pic,(x+(886-pic.width)//2,y+29+(441-pic.height)//2))
    text(d,34,1177,'深度 / mm',23,'#ffffff',True)
    scale=np.tile(np.linspace(250,3000,590),(22,1))
    im.paste(false_color(scale),(208,1167))
    for j in [250,1000,2000,3000]:
        text(d,208+589*(j-250)/2750,1208,str(j),19,'#ffffff',False,'mm')
    text(d,1840,1185,'黑色为无效深度。此图按原画幅缩放，顶视 RGB 输入前的裁剪另存。',21,'#ccdde2',False,'rm')
    im.save(out,quality=94,subsampling=0)

def make():
    p=Z/'normal/m9_00/C'
    root=Z/'cameras'
    info=read(p/'complete.json')
    idx=read(root/'normal/m9_00/C/capture.json')
    assert idx['source']==info['files']['frames.npz']==sha(p/'frames.npz')
    f=load(p/'frames.npz')
    obs=load(p/'estimate.npz')
    net=load(p/'network.npz')
    mesh=load(p/'mesh.npz')
    cfg=settings()
    sensor=Render(p,cfg,f)
    dest=Z/'samples'
    dest.mkdir(parents=True,exist_ok=True)
    out=[]
    for tick in [1815,2510]:
        i,=np.flatnonzero(f['tick']==tick)
        j,=np.flatnonzero(obs['tick']==tick)
        part=next(b for b in idx['blocks'] if b['first']<=i<=b['last'])
        k=int(i-part['first'])
        folder=root/'blocks'/part['id']
        proof=read(folder/'proof.json')
        assert proof['ticks'][k]==tick
        values={name:row[0] for name,row in sensor.frame(i,tick,f['q'][i]).items()}
        assert array_sha(values[TOP])==proof['top'][k]==obs['rgb'][j]
        values['input392']=crop(values[TOP])
        assert array_sha(values['input392'])==obs['crop'][j]
        report=dict(tick=tick,source=sha(p/'complete.json'),block=part['id'],local_index=k,
            visuals=[TOP],diagnostic_only=['orbbec_head_rgb','kinect_top_depth','orbbec_head_depth'],streams={})
        group=dest/str(tick)
        group.mkdir(exist_ok=True)
        for name,a in values.items():
            path=group/(name+'.png')
            assert a.dtype==('uint16' if name.endswith('_depth') else 'uint8')
            Image.fromarray(a).save(path)
            assert np.array_equal(np.asarray(Image.open(path)),a)
            rec=dict(shape=a.shape,pixel_hash=array_sha(a),file_hash=sha(path))
            if name.endswith('_depth'):
                dev=cfg['devices'][name[:-6]]['depth']
                assert dev['unit_m']==.001 and dev['invalid']==0
                assert np.array_equal(a,DepthReader(folder/(name+'.zst')).at(k))
                rec.update(lossless=True,unit='mm',invalid=0)
            elif name.endswith('_rgb'):
                rec['archive_mae']=np.abs(read_rgb(folder/(name+'.mp4'),24,k,a.shape[:2]).astype(int)-a).mean()
            report['streams'][name]=rec
        make_board(values,tick,group/'sensors.jpg')
        geo=dict(tick=tick,faces=mesh['faces'],j=f['j'][i],gap=f['gap'][i],tip=f['tip'][i],
              actual=f['q'][i],raw=obs['raw'][j],used=obs['used'][j],ids=IDS)
        k=np.flatnonzero(net['tick']==tick)
        if len(k):
            j=k[0]
            geo.update(observation=net['obs'][j],prior=net['action'][j],issued=net['issued'][j])
            np.testing.assert_array_equal(geo['observation'][:192],geo['used'][IDS].ravel())
        np.savez_compressed(group/'surface.npz',**geo)
        report.update(geometry=sha(group/'surface.npz'),board=sha(group/'sensors.jpg'))
        out.append(report)
    dump(dest/'receipt.json',out)
    print('SAMPLES: two RGB8 and crop hashes, four lossless depths, 2 mesh witnesses verified',flush=True)

if __name__=='__main__':
    with lock(Z/'locks/sample.lock'):make()
