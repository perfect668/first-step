"""Synchronized orthographic views. All surfaces come from the recorded time step."""
import json
import time,sys
import subprocess
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from render import Room,View
from replay import Movie,text,INK,MUTED,WHITE
from assess import save,roof,cross_section
from scipy.spatial import ConvexHull

TEAL="#05766d"
GOLD="#b16808"
GREY="#516a77"
BG="#f4f7f9"
BLUE="#266294"
HZ=120
FPS=24


def header(title,sub,code):
    im=Image.new('RGB',(1920,1080),BG)
    p=ImageDraw.Draw(im)
    p.rounded_rectangle((42,29,50,93),3,TEAL)
    text(p,69,60,title,42,INK,True)
    text(p,580,64,sub,25,MUTED)
    text(p,1876,62,code,24,TEAL,True,"rm")
    return im


def label(im,x,y,title):
    d=ImageDraw.Draw(im)
    d.rounded_rectangle((x+14,y+13,x+203,y+55),8,INK)
    text(d,x+108,y+34,title,22,WHITE,True,'mm')


def footer(im,t,extra):
    d=ImageDraw.Draw(im)
    d.rounded_rectangle((43,1002,1876,1011),4,"#d2dee3")
    d.rounded_rectangle((43,1002,44+1832*t/1440,1011),4,TEAL)
    text(d,43,1046,f"仿真  {t/HZ:05.2f} s    /    12.00 s",24,INK,True)
    text(d,520,1046,extra,23,TEAL,True)
    text(d,1876,1046,"EnJade  ·  简化碰撞几何  ·  轨迹离线回放",23,MUTED,False,"rm")


def sequence():
    # 0.4x during the fall, 1x afterwards. No geometry interpolation.
    return list(range(0,120,2))+list(range(120,1441,5))


def report(dst,mode,start,ticks,cameras):
    path=dst/(mode+".mp4")
    runtime=time.monotonic()-start
    cmd=["ffprobe","-v","error","-select_streams","v:0","-show_entries","stream=width,height,nb_frames,codec_name,duration","-of","json",str(path)]
    probe=json.loads(subprocess.check_output(cmd))["streams"][0]
    assert len(ticks)==int(probe["nb_frames"])
    subprocess.run(["ffmpeg","-v","error","-xerror","-i",str(path),"-f","null","-"],check=True)
    save(dst/(mode+".json"),dict(**probe,render_seconds=runtime,fps=FPS,ticks=ticks,cameras=cameras))
    print(mode,runtime,len(ticks),flush=True)


def main_movie(out):
    start=time.monotonic()
    dst=out/"media"
    dst.mkdir(exist_ok=True)
    s=Room(out)
    q=np.load(out/"on.npz")["q"]
    assert len(q)==1441
    stats=json.loads((out/"on.json").read_text())
    assert stats["passing"] and stats["head"]["covered"]==0
    base=View(s,(1128,854),"overview",arm=True)
    top=View(s,(682,417),"top")
    side=View(s,(682,417),"side")
    gown=View(s,(1832,854),"gown",override=dict(center=[-.17,0,.88],eye=[-.18,-.65,3.5],span=2.49))
    views=dict(overview=base.info(),top=top.info(),side=side.info(),gown=gown.info())
    movie=Movie(dst/"settle.mp4",1920,1080,FPS)
    im=header("照护床  /  仰卧初姿","灰白格病号服    ·    双臂置于身侧    ·    双脚自然外转","M4    /    01")
    im.paste(gown.render(),(44,122))
    d=ImageDraw.Draw(im)
    text(d,44,1032,"姿态预览    仅隐藏悬空的被子与 H1",26,INK,True)
    text(d,1876,1032,"CareSpace  ·  XYY.00    /    固定假人    /    仿真视角",23,MUTED,False,"rm")
    im.save(dst/"gown.png")
    movie.add(im,50)
    ticks=[None]*50
    del gown
    template=header("照护床  /  重力铺被","H1 右臂停驻    ·    1.80 × 0.90 m    ·    材料点全部自由","M4    /    02")
    for t in sequence():
        im=template.copy()
        for v,x,y,name in [(base,43,122,"床边全景"),(top,1194,122,"俯视 · 隐去 H1"),(side,1194,559,"侧视 · 隐去 H1")]:
            im.paste(v.render(q[t]),(x,y))
            label(im,x,y,name)
        state=f"释放前  ·  最小高度差 {stats['start_clearance_m']*100:.1f} cm" if t==0 else ("慢放 0.4×    自由下落与接触" if t<120 else
              ("原速    床沿下垂与余振" if t<1380 else ("落稳检查    最后 0.5 s" if t<1440 else f"S0    近侧小腿覆盖 {stats['target']['fraction']:.0%}    ·    面部露出")))
        footer(im,t,state)
        repeat=22 if t==0 else (42 if t==1440 else 1)
        movie.add(im,repeat)
        ticks.extend([t]*repeat)
        if t in (0,30,1440):
            im.save(dst/("S0.png" if t==1440 else f"step{t}.png"))
        if t%240==0:
            print("settle",t,round(time.monotonic()-start,1),flush=True)
    movie.finish()
    report(dst,"settle",start,ticks,views)

if __name__=="__main__":
    main_movie(Path(sys.argv[1]))
