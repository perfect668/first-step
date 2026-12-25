"""Render synchronized M2 / MPPI comparisons exclusively from the two recorded episodes."""
from pathlib import Path
import csv
import argparse
import time
import tempfile
import subprocess
import json
import numpy as np
from PIL import Image, ImageDraw
from replay import Camera, Scene, Movie, text, tf, WHITE, INK, MUTED
from movie import PHASE, material, overhead
from score import pairs, measure

COLORS=["#235daa","#047969"]
ORANGE="#c74b22"
SIZE=(1920,1080)
LEFT=44
PANEL=893


class Panel:
    def __init__(self,s,path,idx,pr):
        self.s,self.idx,self.case=s,idx,path
        with np.load(path/"trajectory.npz") as arrays:
            self.z=dict(arrays)
        self.r=json.loads((path/"result.json").read_text())
        self.top=Camera(s,(582,582),[.39,-.215,0.],[0,-1.e-10,1],.482)
        self.wide=Camera(s,(295,358),[.10,-.08,-.28],[.92,-1,.40],1.96,True)
        q=self.z["q"].astype(float)
        self.corner,self.mse=measure(q,pr)
        self.bad=(np.linalg.norm(q[:,pr[0],:2]-q[:,pr[1],:2],axis=2)>.02).sum(1)
        self.last=len(q)-1
        self.cached=None
        self.seen=-1
        with (path/"physics.csv").open() as f:
            rows=list(csv.DictReader(f))
        np.testing.assert_allclose(self.corner,[float(r["corner_cm"]) for r in rows],atol=1.e-7)
        np.testing.assert_allclose(self.mse,[float(r["cloth_cm2"]) for r in rows],atol=1.e-7)

    def paste(self,im,x,tick):
        d=ImageDraw.Draw(im)
        i=self.idx
        c=COLORS[i]
        t=min(self.last,tick)
        label=["M2  规则直出","M3  规则 + MPPI"][i]
        d.rounded_rectangle((x,122,x+9,165),4,c)
        text(d,x+24,141,label,33,c,True)
        phase=PHASE[self.z["phase"][t]]
        if t==self.last:
            phase="落稳通过" if self.r["success"] else "本回合未通过"
            if tick>t:
                phase+="  ·  末帧保持"
        text(d,x+PANEL,143,phase,26,INK if self.r["success"] or t<self.last else ORANGE,True,"rm")
        q,T=self.z["q"][t],self.z["T"][t]
        if self.seen!=t:
            poses={l:tf([0,0,-self.s.height])@v for l,v in self.s.robot.poses(
                       self.z["joint"][t],self.z["gap_m"][t]).items()}
            np.testing.assert_allclose(poses[self.s.robot.flange]@self.s.robot.tool,T,atol=1.e-8)
            material(self.s,q)
            wide=self.wide.render(q,poses)
            top=overhead(self.top,q,self.z["q"][:t+1,0],T)
            if self.r["condition"]=="push" and 175<=t<=310:
                points=self.z["q"][175:t+1,483]
                pix=self.top.xy(points)
                dd=ImageDraw.Draw(top)
                if len(points)>1:
                    dd.line(pix.ravel().tolist(),WHITE,9)
                    dd.line(pix.ravel().tolist(),ORANGE,5)
                ax,ay=pix[0]
                dd.ellipse((ax-7,ay-7,ax+7,ay+7),outline=ORANGE,width=3)
                for k in [460,461,482,483]:
                    a,b=self.top.xy(q[k])
                    dd.ellipse((a-4,b-4,a+4,b+4),ORANGE,outline=WHITE,width=1)
                mm=np.linalg.norm(points[-1,:2]-points[0,:2])*1000
                dd.rounded_rectangle((12,12,258,56),6,WHITE)
                text(dd,25,33,f"B 角移动   {mm:.1f} mm",21,ORANGE,True)
            self.cached=(wide,top)
            self.seen=t
        wide,top=self.cached
        im.paste(top,(x,191))
        im.paste(wide,(x+598,191))
        nums=[("两角距离",f"{self.corner[t]:.3f} cm"),("整布误差",f"{self.mse[t]:.3f} cm²"),
              ("错位 > 20 mm",f"{int(self.bad[t])} 对")]
        for j,(key,val) in enumerate(nums):
            y=598+j*72
            text(d,x+601,y,key,21,MUTED)
            text(d,x+PANEL,y,val,24,c if j==0 else INK,True,"rm")
        hand="已夹住 A" if self.z["bound"][t,0] else "无绑定"
        text(d,x,807,f"{hand}     /     A 角高度  {q[0,2]*1000:.1f} mm",21,MUTED)
        text(d,x+PANEL,807,f"物理步  {t}   ·   {t/120:.3f} s",21,MUTED,False,"rm")


def timeline(last,push):
    ticks=[]
    t=0
    while t<=last:
        slow=(push and 165<=t<215) or (560<=t<595)
        ticks.append((t,2 if 175<=t<190 and push else 1,slow))
        t+=1 if slow else 5
    if ticks[-1][0]!=last:
        ticks.append((last,1,False))
    return ticks


def frame(panels,t,last,push,slow):
    im=Image.new("RGB",SIZE,WHITE)
    d=ImageDraw.Draw(im)
    title="抓持后横向推移 6 cm" if push else "正常折叠"
    text(d,LEFT,56,"H1  对角折叠    /    "+title,39,INK,True)
    if push and 175<=t<=190:
        note="正在推移 B 角区域   ·   10 倍慢放" if t<190 else "外力解除   ·   5 倍慢放"
    elif slow:
        note="5 倍慢放    /    观察"+("扰动" if t<300 else "松开")
    else:
        note="标准摆法    /    同一仿真时刻"
    text(d,1876,58,note,27,ORANGE if slow else MUTED,True,"rm")
    d.line((44,100,1876,100),"#c9d9e6",2)
    d.line((960,122,960,825),"#d1dde8",2)
    for i,p in enumerate(panels):
        p.paste(im,LEFT+i*939,t)
    d.line((44,851,1876,851),"#d1dde8",2)
    stages=[(0,"空爪"),(135,"抓住"),(335,"搬运"),(565,"松开"),(675,"撤手")]
    if push:
        stages[1:2]=[(175,"第 35 步后推移")]
    x=lambda k:72+1776*k/last
    d.rounded_rectangle((72,915,1848,923),4,"#d9e4ec")
    d.rounded_rectangle((72,915,x(t)+1,923),4,INK)
    for k,name in stages:
        if k<=last:
            col=ORANGE if k==175 else INK
            d.ellipse((x(k)-6,913,x(k)+6,925),col)
            text(d,x(k),888,name,21,col,True,"mm")
    d.ellipse((x(t)-11,908,x(t)+11,930),INK,outline=WHITE,width=2)
    note="未到达落稳条件的回合不计末帧角距" if not all(p.r["success"] for p in panels) else "落稳后两角水平距离 ≤ 2 cm 为通过"
    text(d,44,988,note,24,INK,True)
    text(d,1876,988,"231 对镜像点    /    32 条候选    /    每条 5 步",23,MUTED,False,"rm")
    text(d,44,1035,"橙线为 A 角轨迹，十字为夹爪中心投影。蓝色与绿色分别表示方巾正反面。",20,MUTED)
    text(d,1876,1035,"仿真 120 Hz    ·    控制 24 Hz    ·    非计算耗时",20,MUTED,False,"rm")
    return im


def movie(root,scenario,preview):
    start=time.perf_counter()
    dest=root/"media"
    dest.mkdir(exist_ok=True)
    push=scenario=="push"
    with tempfile.TemporaryDirectory() as tmp:
        temp=Path(tmp)
        m1=Path(__file__).resolve().parents[1]/"m1"
        m2=m1.parent/"m2"
        from cloth import mesh
        rest,faces,mirror=mesh(json.loads((root/"scene.json").read_text()))
        np.savez(temp/"mesh.npz",faces=faces)
        (temp/"scene.json").write_bytes((root/"scene.json").read_bytes())
        so=temp/"mesh.so"
        subprocess.run(["g++","-shared","-fPIC","-O3",str(m1/"mesh.cc"),"-o",str(so)],check=True)
        s=Scene(temp,so)
        panels=[Panel(s,root/scenario/"standard"/mode,i,pairs(mirror)) for i,mode in enumerate(["direct","mppi"])]
        last=max(p.last for p in panels)
        seq=timeline(last,push)
        marks={last,190 if push else 340}
        path=dest/(scenario+".mp4")
        if not preview:
            stream=Movie(path,*SIZE,24)
        written=[]
        for t,reps,slow in seq:
            if preview and t not in marks:
                continue
            im=frame(panels,t,last,push,slow)
            if t in marks:
                im.save(dest/f"{scenario}_{t}.png")
            if not preview:
                count=reps+(12 if t==0 else 42 if t==last else 0)
                stream.add(im,count)
                written.extend([t]*count)
        if not preview:
            stream.finish()
            subprocess.run(["ffmpeg","-v","error","-xerror","-i",str(path),"-f","null","-"],check=True)
            data=json.loads(subprocess.check_output(["ffprobe","-v","error","-of","json",
                "-show_entries","stream=codec_name,width,height,nb_frames,duration",str(path)]))["streams"][0]
            assert int(data["nb_frames"])==len(written)
            data.update(wall_s=time.perf_counter()-start,ticks=written,final_ticks=[p.last for p in panels])
            (dest/f"{scenario}.json").write_text(json.dumps(data,indent=2)+"\n")
            print(scenario,len(written),"frames",data["wall_s"],flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("root",type=Path)
    ap.add_argument("scenario", choices=["normal","push"])
    ap.add_argument("--preview",action="store_true")
    args=ap.parse_args()
    movie(args.root,args.scenario,args.preview)
