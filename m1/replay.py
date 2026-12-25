"""Read-only rendering. Uses the URDF visual STLs and the recorded EnJade vertices."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import csv
import json
import subprocess
import sys
import tempfile
import time
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from h1 import H1, tf, origin, vec

INK, MUTED, WHITE = "#132943", "#486079", "#ffffff"
PALETTE = ["#1268a6","#6150ae","#007a66","#be4b22"]
NAMES = ["保持夹持","保持夹持 · 重复对照","持布左移","立即松开"]
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-"


@lru_cache(None)
def font(px,b):
    return ImageFont.truetype(FONT+("Bold" if b else "Regular")+".ttc",px,index=2)


def text(d,x,y,s,px=24,color=INK,b=False,anchor="lm"):
    d.text((x,y),s,font=font(px,b),fill=color,anchor=anchor)


def unit(x):
    return np.array(x)/np.linalg.norm(x)


def box(center,size):
    p = np.array(list(np.ndindex(2,2,2)))*size+center-np.array(size)*.5
    return p[[[0,1,3],[0,2,3],[4,5,7],[4,6,7],[0,1,5],[0,4,5],
              [2,3,7],[2,6,7],[0,2,6],[0,4,6],[1,3,7],[1,5,7]]]


def paint(link,f):
    if "R_gripper_link" in link:
        return [255,158,46]
    if "gripper" in link or "tyre" in link or "adapter" in link or "panel" in f:
        return [57,77,101]
    if link.startswith("AR5-5_07R"):
        return [54,138,188] if link[-1] in "246" else [175,202,223]
    if link.startswith("AR5-5_07L") or link in ("Waist_link","Neck_link"):
        return [103,125,150]
    return [190,204,217]


class Camera:
    def __init__(self,scene,size,center,eye,span,full=False):
        self.scene,self.size,self.full=scene,size,full
        w,h=self.w,self.h=(size[0]*2,size[1]*2)
        eye=unit(eye)
        right=unit(np.cross([0,0,1],eye))
        self.mat=tf([w/2,h/2,0],np.array([right,np.cross(right,eye),eye])*w/span) @ tf(-np.array(center))
        base=Image.new("RGB",(w,h),"#eaf0f5")
        d=ImageDraw.Draw(base)
        for j in range(-32,33):
            step=.10 if full else .02
            z=-scene.height if full else 0.
            for edge in [[[step*j,-2,z],[step*j,2,z]],[[-2,step*j,z],[2,step*j,z]]]:
                d.line((self.xy(edge)*2).ravel().tolist(),"#d4e0ea" if j%5==0 else "#dee7ef",2)
        self.base=base

    def xy(self,p):
        return (np.asarray(p)@self.mat[:2,:3].T+self.mat[:2,3])*.5

    def add(self,mesh,col,pose=np.eye(4)):
        t=np.ascontiguousarray(self.mat@pose,dtype="f")
        m=np.ascontiguousarray(mesh,dtype="f")
        color=np.ascontiguousarray(col,dtype="f")
        assert m.shape[1:]==(3,3) and color.shape in ((3,), (len(m),3))
        self.scene.draw(self.w,self.h,len(m),self.pix.ctypes.data,self.z.ctypes.data,
                        m.ctypes.data,t.ctypes.data,color.ctypes.data,int(color.ndim==2))

    def render(self,q,poses,detail=False):
        base=self.base.copy()
        if not self.full:
            # Project a soft shadow onto the table. No modification of the vertices.
            flat=q.copy()
            flat[:,:2]+=flat[:,2:]*[.23,-.16]
            flat[:,2]=0.
            mask=Image.new("L",(self.w,self.h))
            d=ImageDraw.Draw(mask)
            for poly in (self.xy(flat)*2)[self.scene.faces]:
                d.polygon(poly.ravel().tolist(),fill=58)
            base.paste(INK,(0,0,self.w,self.h),mask.filter(ImageFilter.GaussianBlur(self.w*.009)))
        self.pix=np.array(base,copy=True)
        self.z=np.full((self.h,self.w),-1.e12,dtype="f")
        if self.full:
            self.add(box([.45,-.24,-.024],[.56,.65,.048]),[191,166,127])
            for x in (.34,.69):
                for y in (-.52,.04):
                    self.add(box([x,y,-.61],[.037,.037,1.13]),[98,119,137])
        self.add(q[self.scene.faces],self.scene.colors)
        for link,mesh,color,offset in self.scene.parts:
            if self.full or (not detail and link.startswith(("AR5-5_07R","R_adapter"))) or link.startswith("R_gripper"):
                self.add(mesh,color,poses[link]@offset)
        return Image.fromarray(self.pix).resize(self.size,Image.Resampling.LANCZOS)

    def marker(self,im,p,name,dx,dy,color):
        x,y=self.xy(p)
        d=ImageDraw.Draw(im)
        dy=np.clip(y+dy,19,im.height-20)-y
        d.line([x,y,x+dx,y+dy],INK,3)
        d.ellipse((x-7,y-7,x+7,y+7),color,outline=WHITE,width=2)
        x+=dx
        y+=dy
        d.ellipse((x-15,y-15,x+15,y+15),INK,outline=WHITE,width=1)
        text(d,x,y-1,name,18,WHITE,True,"mm")


class Scene:
    def __init__(self,out,lib):
        self.draw=ct.CDLL(str(lib)).draw
        self.draw.argtypes=[ct.c_int]*3+[ct.c_void_p]*5+[ct.c_int]
        self.draw.restype=None
        self.cfg=cfg=json.loads((out/"scene.json").read_text())
        self.height=cfg["table_z_m"]
        self.robot=r=H1(cfg["h1_assets"],cfg["base_z_m"],cfg["tip_extension_m"])
        self.parts=[]
        for link in r.tree.findall("link"):
            key=link.get("name")
            for v in link.findall("visual"):
                geom=v.find("geometry/mesh")
                f=geom.get("filename")
                raw=np.fromfile(r.asset/f,dtype="(3,)f4,(3,3)f4,u2",offset=84)
                tris=np.ascontiguousarray(raw["f1"]*vec(geom,"scale","1 1 1"),dtype="f")
                self.parts.append((key,tris,paint(key,f),origin(v)))
        with np.load(out/"mesh.npz") as z:
            self.faces=f=z["faces"]
        n=cfg["n"]
        self.colors=np.tile([38,127,205],(len(f),1))
        edge=((f%n==0)|(f%n==n-1)|(f//n==0)|(f//n==n-1)).any(1)
        self.colors[edge]=[116,203,235]
        self.colors[(f==0).any(1)]=[255,191,71]
        self.colors[(f==n*n-1).any(1)]=[54,211,164]

    def jaws(self,T,gap):
        # Visual geometry only. The simulator imposes local vertex constraints.
        base=T@tf([0,0,-(.120+self.cfg["tip_extension_m"])])
        poses={"R_gripper_base":base}
        for i in (1,2):
            name=f"R_gripper_link{i}"
            _,_,_,offset,axis=self.robot.joints[name]
            poses[name]=base@offset@tf(axis*gap/2)
        return poses


class Movie:
    def __init__(self,path,w,h,fps):
        self.p=subprocess.Popen(["ffmpeg","-loglevel","error","-nostdin","-y","-f","rawvideo",
            "-pix_fmt","rgb24","-video_size",f"{w}x{h}","-framerate",str(fps),"-i","-",
            "-c:v","libx264","-pix_fmt","yuv420p","-threads","4","-crf","16","-movflags",
            "+faststart",str(path)],stdin=subprocess.PIPE)

    def add(self,im,n=1):
        pixels=im.tobytes()
        for _ in range(n):
            self.p.stdin.write(pixels)

    def finish(self):
        self.p.stdin.close()
        if self.p.wait():
            raise RuntimeError("ffmpeg")

def split(s,out,preview):
    size=(1600,1000)
    if not preview:
        film=Movie(out/"four_worlds.mp4",*size,24)
    cam=Camera(s,(756,308),[.25,-.355,.031],[-1,-.53,.55],.345)
    for obs in ("low","high"):
        with np.load(out/f"{obs}_normal.npz") as z:
            q,T,gap,pins=z["q"],z["T"],z["gap"],z["bound"]
        for k in ([0,25] if preview else range(len(q))):
            im=Image.new("RGB",size,WHITE)
            d=ImageDraw.Draw(im)
            text(d,34,45,"同一悬空状态下的四路推演",38,INK,True)
            text(d,588,48,f"抬升 {round(s.cfg["lift_m"][int(obs=="high")]*1000)} mm    /    A 角跟踪",24,MUTED)
            text(d,1566,46,f"物理步 {k:02d} / 25     {k/120*1000:5.1f} ms",26,INK,True,"rm")
            for i in range(4):
                x,y=34+(i%2)*776,102+(i//2)*418
                c=PALETTE[i]
                d.rounded_rectangle((x,y,x+43,y+36),6,fill=c)
                text(d,x+22,y+17,f"{i+1:02d}",20,WHITE,True,"mm")
                text(d,x+58,y+16,NAMES[i],26,INK,True)
                count=int(pins[k,i].sum())
                text(d,x+756,y+17,f"绑定 {count} 点" if count else "已释放",22,c,True,"rm")
                view=cam.render(q[k,i],s.jaws(T[k,i],gap[k,i]),True)
                if k and i>=2:
                    path=cam.xy(q[:k+1,i,0]).ravel().tolist()
                    ink=ImageDraw.Draw(view)
                    ink.line(path,WHITE,6)
                    ink.line(path,c,3)
                cam.marker(view,q[k,i,0],"A",43,24,"#ffb23e")
                im.paste(view,(x,y+48))
                left=(q[k,i,0,1]-q[0,i,0,1])*1000
                z=q[k,i,0,2]*1000
                text(d,x,y+381,f"向左位移  {left:+.2f} mm",22,c,True)
                text(d,x+322,y+381,f"离桌高度  {z:.2f} mm",22,INK)
                text(d,x+756,y+381,f"开度  {gap[k,i]*1000:.0f} mm",21,MUTED,False,"rm")
            d.line((34,933,1566,933),"#d6e0ea",2)
            text(d,34,965,"EnJade    /    120 Hz    /    20 倍慢放    /    每个控制步含 5 个物理步",21,MUTED)
            text(d,1180,965,"控制步",21,MUTED)
            for j in range(5):
                x=1260+j*62
                d.rounded_rectangle((x,959,x+54,973),5,fill="#dae3ed")
                f=np.clip(k/5-j,0,1)
                if f>0:
                    d.rounded_rectangle((x,959,x+54*f,973),5,fill=INK)
            if k==25 or (preview and k==0):
                im.save(out/f"{obs}_{k}.png")
            if not preview:
                film.add(im,18 if k==0 else (30 if k==25 else 4))
    if not preview:
        film.finish()


def overview(s,out,preview):
    size=(1600,960)
    if not preview:
        film=Movie(out/"H1.mp4",*size,24)
    wide=Camera(s,(680,806),[.10,-.08,-.19],[.92,-1,.40],1.85,True)
    work=Camera(s,(830,500),[.39,-.24,.06],[.96,-1,1.0],.65)
    detail=Camera(s,(436,246),[.24,-.39,.048],[-.41,-1,.35],.24)
    with np.load(out/"source.npz") as z:
        q, T, joint, gap, bound, phase=[z[f] for f in ["q","tip","joint","gap","pinned","phase"]]
    names=["空爪 A → B","空爪返回","抓空对照 · 接近","抓空对照 · 闭合","抓空对照 · 抬手",
           "张开并回到 A","接近 A","闭合","抬起","悬停 · 第一次同步","继续抬升","悬停 · 第二次同步"]
    phases=dict(zip(dict.fromkeys(phase),["起始"]+names,strict=True))
    for k in ([240,612,888,996] if preview else range(0,len(q),5)):
        poses={a:tf([0,0,-s.height])@v for a,v in s.robot.poses(joint[k],gap[k]).items()}
        im=Image.new("RGB",size,WHITE)
        d=ImageDraw.Draw(im)
        text(d,30,42,"ROKAE H1    /    右臂抓取与抬升",36,INK,True)
        text(d,1570,43,f"{phases[phase[k]]}       {k/120:.2f} s",31,PALETTE[0],True,"rm")
        im.paste(wide.render(q[k],poses),(30,90))
        top=work.render(q[k],poses)
        work.marker(top,q[k,0],"A",-31,29,"#ffb23e")
        work.marker(top,q[k,-1],"B",25,-31,"#35dfa1")
        im.paste(top,(740,90))
        im.paste(detail.render(q[k],poses,True),(740,650))
        text(d,740,618,"工作区    /    方巾 300 × 300 mm",22,MUTED)
        text(d,1212,678,"A 角状态",28,INK,True)
        for j,(name,val) in enumerate([("离桌高度",f"{q[k,0,2]*1000:.2f} mm"),
            ("夹爪开度",f"{gap[k]*1000:.1f} mm"),("绑定顶点",str(int(bound[k].sum())))]):
            text(d,1212,742+j*55,name,23,MUTED)
            text(d,1568,742+j*55,val,25,INK,True,"rm")
        text(d,30,925,"H1 运动学    /    固定底盘、躯干与左臂",21,MUTED)
        text(d,740,925,"A 角局部    /    闭合区域约束    /    EnJade 布料仿真",21,MUTED)
        if preview or k==995:
            im.save(out/f"h1_{k}.png")
        if not preview:
            film.add(im)
    if not preview:
        film.finish()

def charts(out):
    im=Image.new("RGB",(1600,1000),WHITE)
    d=ImageDraw.Draw(im)
    text(d,48,45,"四路推演  /  A 角位移与高度",38,INK,True)
    text(d,1550,45,"每条曲线记录 26 个状态，含起点",22,MUTED,False,"rm")
    for i,name in enumerate(NAMES):
        x=48+i*377
        d.line((x,108,x+42,108),PALETTE[i],5)
        text(d,x+60,107,str(i+1)+"  "+name,22,PALETTE[i],True)
    for r,label in enumerate(("low","high")):
        with (out/f"{label}_physics.csv").open() as f:
            rows=[e for e in csv.DictReader(f) if e["variant"]=="normal"]
        for j,key in enumerate(["A_left_mm","A_z_mm"]):
            x0=100+j*780
            y0=204+r*387
            w,h=635,246
            lo,hi=(-20,60) if not j else (0,90)
            title="向左位移" if not j else "离桌高度"
            text(d,x0,y0-36,f"抬升 {50+30*r} mm    /    {title}（mm）",23,INK,True)
            y=lambda val:y0+h*(hi-val)/(hi-lo)
            for val in range(lo,hi+1,20 if j==0 else 15):
                d.line((x0,y(val),x0+w,y(val)),"#aabccc" if val==0 else "#dce7ed",2)
                text(d,x0-16,y(val),str(val),20,MUTED,False,"rm")
            for t in range(6):
                x=x0+w*t/5
                d.line((x,y0,x,y0+h),"#e0e8ef",1)
                text(d,x,y0+h+23,str(t),20,MUTED,False,"mm")
            text(d,x0+w/2,y0+h+55,"控制步",19,MUTED,False,"mm")
            for i in [3,2,0,1]:
                curve=[(x0+int(e["tick"])*w/25,y(float(e[key]))) for e in rows if int(e["world"])==i]
                c=PALETTE[i]
                if i!=1:
                    d.line(curve,c,5)
                for u,v in curve[::5]:
                    if i==1:
                        d.ellipse((u-9,v-9,u+9,v+9),outline=c,width=3)
                    else:
                        d.ellipse((u-5,v-5,u+5,v+5),c)
    d.line((48,935,1550,935),"#d6e0ea",2)
    text(d,48,966,"同值曲线重合    /    空心圆为第 2 路    /    第 3 路与两条保持曲线等高",21,MUTED)
    text(d,1550,966,"5 个控制步 = 208.33 ms",21,MUTED,False,"rm")
    im.save(out/"corner.png")

if __name__=="__main__":
    out=Path(sys.argv[1])
    preview="--preview" in sys.argv
    with tempfile.TemporaryDirectory() as tmp:
        so=Path(tmp)/"mesh.so"
        t=time.perf_counter()
        subprocess.run(["g++","-O3","-shared","-fPIC",str(Path(__file__).with_name("mesh.cc")),
                        "-o",str(so)],check=True)
        scene=Scene(out,so)
        t1=time.perf_counter()
        split(scene,out,preview)
        t2=time.perf_counter()
        overview(scene,out,preview)
        t3=time.perf_counter()
        if not preview:
            charts(out)
            (out/"render_time.json").write_text(json.dumps(dict(setup_s=t1-t,
                split_render_encode_s=t2-t1, H1_render_encode_s=t3-t2,
                charts_s=time.perf_counter()-t3), indent=2)+"\n")
