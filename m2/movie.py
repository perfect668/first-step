"""Draw recorded vertices and full H1 forward kinematics without running the controller."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import tempfile
import time
import numpy as np
from PIL import Image, ImageDraw
from replay import Scene, Camera, Movie, tf, text, INK, MUTED, WHITE

MAIN, GREEN, GOLD, RED = "#165caa", "#007662", "#ffb135", "#b4432c"
LABELS = {"standard":"标准摆法","x_plus":"X +2 cm","x_minus":"X −2 cm",
          "rot_plus":"旋转 +5°","rot_minus":"旋转 −5°"}
PHASE = dict(start="空爪起点", approach="接近 A", close="闭合夹爪", lift="提起 A",
             carry="跨过折痕", lower="下降", align="对准 B", open="松开", withdraw="撤手",
             settle="等待落稳")
SIZE = (1800,1040)


def overhead(cam, points, path, tip):
    # Omit the arm in this view only. A thin cross projects the FK tool centre.
    parts = cam.scene.parts
    cam.scene.parts = []
    image = cam.render(points, {}, True)
    cam.scene.parts = parts
    d = ImageDraw.Draw(image)
    line = cam.xy(path).ravel().tolist()
    if len(line) >= 4:
        d.line(line, WHITE, 5)
        d.line(line, "#e18b1d", 3)
    crease = cam.xy(points[np.arange(21,463,21)])
    for a,b in zip(crease[:-1],crease[1:]):
        d.line([*a, *(a*.38+b*.62)], "#f8fafc", 2)
    x,y=cam.xy(tip[:3,3])
    for col,w in [(WHITE,5),(INK,2)]:
        d.line((x-9,y,x+9,y),col,w)
        d.line((x,y-9,x,y+9),col,w)
    cam.marker(image,points[0],"A",max(-39.,20.-cam.xy(points[0])[0]),31,GOLD)
    cam.marker(image,points[-1],"B",min(33.,image.width-20.-cam.xy(points[-1])[0]),-34,"#0ec9a2")
    return image


def material(s, q):
    # The reverse side has a distinct colour. It is selected by the actual face normals.
    f = s.faces
    tri = q[f]
    normal = np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0])
    reverse = normal[:,2]<0
    edge = ((f%22==0)|(f%22==21)|(f//22==0)|(f//22==21)).any(1)
    s.colors[:] = [37,122,197]
    s.colors[edge] = [111,192,232]
    s.colors[reverse] = [28,167,155]
    s.colors[reverse & edge] = [106,225,199]
    s.colors[(f==0).any(1)] = [255,182,48]
    s.colors[(f==483).any(1)] = [85,224,161]


def compose(s, wide, top, arrays, stats, k, result, title, pilot):
    q, gap = arrays["q"][k], arrays["gap_m"][k]
    phase, T = arrays["phase"][k], arrays["T"][k]
    poses = {l:tf([0,0,-s.height])@v for l,v in s.robot.poses(arrays["joint"][k],gap).items()}
    np.testing.assert_allclose(poses[s.robot.flange]@s.robot.tool,T,rtol=0,atol=1.e-8)
    last = k == len(arrays["q"])-1
    state = PHASE[phase]
    if phase=="close" and arrays["bound"][k].any():
        state = "已夹住 A"
    if last:
        state = ("落稳  /  通过" if result["success"] else
                 "失败  /  未达到落稳条件" if result["failure"]=="settle_timeout" else
                 "失败  /  下降时逆解未收敛" if "unreachable" in str(result["failure"]) else "未通过")
    material(s,q)
    im=Image.new("RGB",SIZE,WHITE)
    d=ImageDraw.Draw(im)
    text(d,38,51,"ROKAE H1    /    方巾对角折叠",39,INK,True)
    text(d,670,54,title,26,MUTED)
    text(d,1760,52,state,34,RED if last and not result["success"] else GREEN,True,"rm")
    x1,x2,x3 = 38,730,1414
    for x, name in [(x1,"H1 右臂全景"),(x2,"桌面俯视"),(x3,"夹爪近景")]:
        text(d,x,127,name,25,INK,True)
    text(d,1380,128,"十字为夹爪中心投影",19,MUTED,False,"rm")
    d.line((38,94,1762,94),"#cddae5",2)
    im.paste(wide.render(q,poses),(x1,159))
    im.paste(overhead(top,q,arrays["q"][:k+1,0],T),(x2,159))
    # Side detail follows the midpoint between A and the actual tool centre.
    center=(T[:3,3]+q[0])*.5+[0,0,.012]
    detail=Camera(s,(348,253),center,[-.50,-1,.45],.206)
    im.paste(detail.render(q,poses,True),(x3,159))
    text(d,x3,462,"A、B 水平距离",23,MUTED)
    text(d,x3,526,f"{float(stats[k]['corner_cm']):.3f} cm",44,INK,True)
    d.line((x3,571,1762,571),"#d4dfe8",2)
    entries=[("整布误差",f"{float(stats[k]['cloth_cm2']):.3f} cm²"),
             ("A 角高度",f"{q[0,2]*1000:.1f} mm"),
             ("夹爪开度",f"{gap*1000:.1f} mm"),
             ("绑定布点",str(int(arrays['bound'][k].sum()))+" 个")]
    for i,(key,val) in enumerate(entries):
        y=618+i*63
        text(d,x3,y,key,22,MUTED)
        text(d,1762,y,val,24,INK,True,"rm")
    for j,(name,col) in enumerate([("正面","#257ac5"),("背面","#18a799"),("A 角轨迹","#dd891c")]):
        x=x2+j*145
        d.rounded_rectangle((x,836,x+24,853),4,col)
        text(d,x+34,844,name,20,MUTED)
    text(d,1380,844,"方巾边长 30 cm",20,MUTED,False,"rm")
    text(d,x2,899,"按 231 对镜像布点计算整布误差",21,MUTED)
    text(d,1762,898,f"仿真时间   {k/120:.3f} s      /      第 {k} 物理步",23,INK,True,"rm")
    d.line((38,948,1762,948),"#d4dfe8",2)
    text(d,38,992,"EnJade   /   物理 120 Hz    ·    控制 24 Hz",21,MUTED)
    if pilot:
        text(d,1762,992,"开发调试样例    /    不计入五组固定参数结果",22,RED,True,"rm")
    else:
        text(d,1762,992,"松开并落稳后，两角水平距离 ≤ 2 cm 为通过",22,GREEN,True,"rm")
    return im


def produce(root, name, preview=False, pilot=""):
    src=root/name
    result=json.loads((src/"result.json").read_text())
    title=pilot or LABELS[name]
    begin=time.perf_counter()
    with np.load(src/"trajectory.npz") as z:
        arr=dict(z)
    with (src/"physics.csv").open() as f:
        stats=list(csv.DictReader(f))
    n=len(arr["q"])
    assert len(stats)==n and result["ticks"]==n-1
    ticks=list(range(0,n,5))
    if ticks[-1]!=n-1:
        ticks.append(n-1)
    prefix="fold" if not pilot else "pilot"
    movie=src/(prefix+".mp4")
    with tempfile.TemporaryDirectory() as tmp:
        lib=Path(tmp)/"mesh.so"
        m1=Path(__file__).resolve().parent.parent/"m1"
        subprocess.run(["g++","-O3","-shared","-fPIC",str(m1/"mesh.cc"),"-o",str(lib)],check=True)
        s=Scene(root,lib)
        wide=Camera(s,(658,770),[.10,-.08,-.28],[.92,-1,.40],1.97,True)
        center=(arr["q"][0,0]+arr["q"][0,-1])*.5
        top=Camera(s,(650,650),center,[0,-1.e-10,1],.425)
        if not preview:
            film=Movie(movie,*SIZE,24)
        marks={0, result["events"].get("grasp",{}).get("tick",0), n-1}
        if "pre_release" in result["events"]:
            e=result["events"]
            marks.update([(e["grasp"]["tick"]+e["pre_release"]["tick"])//10*5, e["pre_release"]["tick"]])
        for k in ticks:
            if preview and k not in marks:
                continue
            frame=compose(s,wide,top,arr,stats,k,result,title,bool(pilot))
            if k in marks:
                frame.save(src/f"{prefix}_{k}.png")
            if not preview:
                film.add(frame, 13 if k==0 else 37 if k==n-1 else 1)
        if not preview:
            film.finish()
            subprocess.run(["ffmpeg","-v","error","-xerror","-i",str(movie),"-f","null","-"], check=True)
            stream=json.loads(subprocess.check_output(["ffprobe","-v","error","-of","json",
              "-show_entries","stream=codec_name,width,height,nb_frames,duration",str(movie)]))["streams"][0]
            assert int(stream["nb_frames"])==len(ticks)+48
            (src/"movie.json").write_text(json.dumps(dict(source="trajectory.npz", video=movie.name,
                output=stream, fps=24, ticks=ticks, opening_extra=12, closing_extra=36,
                time_render_encode_verify_s=time.perf_counter()-begin),indent=2)+"\n")
            print(movie,stream,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--case", default="standard")
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--pilot", default="")
    args=ap.parse_args()
    produce(args.root,args.case,args.preview,args.pilot)
