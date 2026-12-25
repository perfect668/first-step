"""Matched side views, with a true YZ slice through the nearer shin."""
import time,sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from movie4 import Room,View,Movie,sequence,report,header,footer,TEAL,BLUE,INK,MUTED,WHITE,text,roof,cross_section,ConvexHull
from assess import write

X=.416
Y=-.106
AMBER="#bb6400"


def profile(room,kind):
    pic=Image.new('RGB',(890,363),WHITE)
    p=ImageDraw.Draw(pic)
    def plot(v):
        return (np.atleast_2d(v)*[727,-535]+[459,674]).ravel().tolist()
    for z in [.7,.8,.9,1.,1.1,1.2]:
        y=plot([0,z])[1]
        p.line([57,y,856,y],"#dfebee",1)
        text(p,44,y,f"{z:.1f}",17,MUTED,False,'rm')
    for k,v in room.bed.items():
        if k=='pad':
            m=room.cfg['bed']['top']
            p.rectangle(plot([[-.3,m],[.3,m-room.cfg["bed"]["mattress_size"][2]]]),"#a9c7d5",outline="#668599")
    if kind:
        for key,points in room.body.items():
            if not points[:,0].min()<X<points[:,0].max():
                continue
            seg=cross_section(points,ConvexHull(points).simplices,X).reshape(-1,2)
            p.polygon(plot(seg[ConvexHull(seg).vertices]),"#73b9ad" if key=="9" else "#cad7df",outline=TEAL,width=2)
    for y in [-.45,-.30,-.15,0,.15,.30,.45]:
        text(p,plot([y,0])[0],327,f"{y:+.2f}" if y else "0",17,MUTED,False,"mm")
    text(p,846,347,"Y / m",16,MUTED,True,"rm")
    text(p,40,13,"Z / m",16,MUTED,True,"mm")
    text(p,68,348,"近侧   ←",17,TEAL,True)
    return pic,plot


def run(out):
    start=time.monotonic()
    dst=out/'media'
    dst.mkdir(exist_ok=True)
    room=Room(out)
    tracks=[np.load(out/(k+'.npz'))["q"] for k in ("on","off")]
    assert np.array_equal(tracks[0][0],tracks[1][0])
    view=[View(room,(890,327),"side",person=i==0,override=dict(eye=[0,-1,0],center=[-.05,0,.846],span=2.54)) for i in (0,1)]
    base=header("碰撞对照  /  小腿截面","床垫、护栏和初始被面一致    ·    只切换假人碰撞","M4    /    A")
    d=ImageDraw.Draw(base)
    clips=[]
    for i,l in enumerate((48,982)):
        text(d,l,148,("开启假人碰撞","关闭假人碰撞")[i],34,TEAL if not i else BLUE,True)
        text(d,l+890,148,("主场景","诊断对照")[i],23,MUTED,True,"rm")
        text(d,l,554,"小腿中部    X = 0.416 m",25,INK,True)
        a,plot=profile(room,i==0)
        base.paste(a,(l,593))
        clips.append(plot)
    frames=sequence()
    ticks=[]
    records=[]
    movie=Movie(dst/'support.mp4',1920,1080,24)
    for t in frames:
        im=base.copy()
        p=ImageDraw.Draw(im)
        z=[]
        for i,l in enumerate((48,982)):
            q=tracks[i][t]
            im.paste(view[i].render(q),(l,186))
            line=int(l+view[i].xy([X,0,0])[0])
            for h in range(194,505,14):
                p.line([line,h,line,h+8],TEAL,3)
            def image_xy(v):
                return (np.array(clips[i](v)).reshape(-1,2)+[l,593]).ravel().tolist()
            for seg in cross_section(q,room.faces,X):
                p.line(image_xy(seg),AMBER,5)
            ab=roof(q,room.faces,np.array([[X,Y],[.245,Y]]))
            z.append(ab)
            x,y=image_xy([Y,ab[0]])
            p.line([x,y,x,image_xy([Y,.69])[1]],INK,2)
            p.ellipse((x-7,y-7,x+7,y+7),INK,WHITE,2)
            text(p,l+890,554,f"被面高 {ab[0]*1000:.1f} mm",26,AMBER,True,"rm")
        records.append(dict(tick=t,calf_on=z[0][0],calf_off=z[1][0],knee_on=z[0][1],knee_off=z[1][1]))
        footer(im,t,f"小腿测点高度差   {(z[0][0]-z[1][0])*1000:+.1f} mm    ·    橙线为被面，纵横比例不同")
        repeat=42 if t==frames[-1] else (22 if t==0 else 1)
        movie.add(im,repeat)
        ticks.extend([t]*repeat)
        if t==frames[-1]:im.save(dst/'support.png')
        if t%240==0:print("contrast",t,round(time.monotonic()-start,1),flush=True)
    movie.finish()
    write(out/"section.csv",records)
    report(dst,"support",start,ticks,[v.info() for v in view])


if __name__=="__main__":
    run(Path(sys.argv[1]))
