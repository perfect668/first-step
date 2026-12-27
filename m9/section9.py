"""Two exact sections through the gripper and the blanket on a nearly complete round."""
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np
from contact9 import validate
from common9 import read,load,Z
from clock7 import unpack
from film7 import room_for
from appearance7 import Rig
from shots import raster,paint
from render import View,blanket,ortho,flat
from replay import text,box

INK='#112a37';TINT='#bacecf';TEAL='#87dfc2';WHITE='#f8faf9'
LIGHT='#f3f7f6';GRID='#d8e1e0';CLOTH='#a85d02';JAW='#175e81';HIT='#bc3125'

def plot(element):
    r=element['record']
    x,y=r['depth_mm'],r['normal_mm']
    scale=31
    im=Image.new('RGB',(970,438),LIGHT)
    d=ImageDraw.Draw(im)
    xx=lambda a:int(round(514+(a-x)*scale))
    yy=lambda a:int(round(193-(a-y)*scale))
    # Gripper local axes (u = -local Z, v = local Y), equal scales.
    for u in np.arange(np.floor(x-14),x+15):
        if xx(u)<82 or xx(u)>933:continue
        d.line((xx(u),36,xx(u),352),GRID if u else '#9db1b7',1 if u else 2)
        if u%2==0:text(d,xx(u),372,str(int(u)),17,INK,False,'mm')
    for v in np.arange(np.floor(y-6),y+7):
        if yy(v)<32 or yy(v)>351:continue
        d.line((80,yy(v),947,yy(v)),GRID if v else '#9db1b7',1 if v else 2)
        if v%2==0:text(d,64,yy(v),str(int(v)),17,INK,False,'rm')
    lines=Image.new('RGBA',(872,320),(0,0,0,0))
    dl=ImageDraw.Draw(lines)
    for key,col in [('link_slice',JAW),('cloth_slice',CLOTH)]:
        for pts in element[key]:
            points=[(xx(a)-78,yy(b)-32) for a,b in pts]
            dl.line(points,col,5)
            for a,b in points:dl.ellipse((a-2,b-2,a+2,b+2),fill=col)
    im.paste(lines,(78,32),lines)
    d.ellipse((xx(x)-13,yy(y)-13,xx(x)+13,yy(y)+13),outline=HIT,width=4)
    d.ellipse((xx(x)-3,yy(y)-3,xx(x)+3,yy(y)+3),fill=HIT)
    d.rectangle((20,10,270,37),LIGHT)
    text(d,24,22,'夹口法向  /  mm',18,INK)
    text(d,25,411,f"横向切片 x = {r['slice_x_mm']:+.3f} mm",21,INK,True)
    text(d,940,411,'夹入方向  /  mm',20,INK,True,'rm')
    return im

def render():
    path=Z/'normal/m9_10/B'
    info=validate(Z/'contact')
    stats={u['record']['tick']:u for u in info['samples']}
    qs=unpack(path/'q120.zst')
    a=load(path/'motion.npz')
    ticks=[5385,5951]
    ix=[t-1440 for t in ticks]
    room=room_for(path)
    rig=Rig(room,a['j'][ix],a['gap'][ix])
    cam=View(room,(816,438),'grasp',override=dict(center=[0.,0.,.8],span=.21,eye=[-1.,-.2,.7]))
    bottom=flat(box([0,0,-.07],[18,18,.14]),[222,230,234])
    im=Image.new('RGB',(1880,1328),INK)
    d=ImageDraw.Draw(im)
    text(d,32,48,'M9-10    /    乙',30,TEAL,True)
    text(d,287,48,'两次相交发生在哪里',38,WHITE,True)
    text(d,1840,48,'右小腿覆盖   100%   →   12.09%   →   100%       ·       三次落稳均通过',25,TINT,True,'rm')
    d.line((36,94,1840,94),'#4f737f',2)
    for j,t in enumerate(ticks):
        y=177+j*541
        el=stats[t]
        r=el['record']
        T=a['tip'][t-1440]
        full,hand=rig.world(j)
        q=qs[t-1440]
        cloth=blanket(room,q)
        shadow=cam.shadow.copy()
        for obj in [cloth,*full]:raster(cam,obj,cam.cache,shadow,1)
        pos=el['midpoint_bed_m']
        eye=1.*T[:3,0]+.08*T[:3,1]+.31*T[:3,2]
        if eye[2]<0:eye=-eye
        eye[2]+=.25
        cam.cam=ortho(eye,np.array(pos),cam.w,cam.h,.20)
        image=paint(cam,[bottom]+room.frame+room.person+[cloth]+hand,shadow,True)
        im.paste(image,(32,y))
        im.paste(plot(el),(873,y))
        for color,w in [(WHITE,6),(HIT,3)]:
            d.ellipse((416,y+195,464,y+243),outline=color,width=w)
        text(d,34,y-40,['插入被褶','盖回松手'][j],28,TEAL,True)
        text(d,212,y-40,f"物理步 {t}     ·     夹口 {r['gap_mm']:.2f} mm",23,TINT)
        text(d,846,y-40,['共 9 步相交','共 2 步相交'][j],23,WHITE,True,'rm')
        text(d,875,y-40,f"{r['link']}   ×   被面三角形 {r['shell_face']}",24,WHITE,True)
        for k,(word,col) in enumerate([('夹指','#79c8ee'),('被面','#f4b258'),('交点','#ff927a')]):
            l=1450+134*k
            d.line((l,y-40,l+30,y-40),col,6)
            text(d,l+42,y-40,word,21,WHITE,True)
    d.line((35,1200,1845,1200),'#4f737f',2)
    text(d,35,1241,'左图红圈是交点在相机中的投影。右图沿交线中点作夹口横向切片，横纵坐标同尺度。',24,WHITE,True)
    text(d,35,1290,'按 120 Hz 的执行网格和关节正解复算。每行选取一个相交时刻，截线表示几何位置，不能推断接触力或损伤。',21,TINT)
    im.save(Z/'contact/section.jpg',quality=96,subsampling=0)

if __name__=='__main__':render()
