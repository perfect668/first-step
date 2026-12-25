"""Static audit plates for projection, support outlines and endpoint clearance."""
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image,ImageDraw
from scipy.spatial import ConvexHull
from movie4 import INK,WHITE,BLUE,MUTED,TEAL,GOLD,text,header
from render import Room,View
from assess import save


def mark(pic,x,y,col,size=8):
    pen=ImageDraw.Draw(pic)
    pen.ellipse((x-size,y-size,x+size,y+size),col,WHITE,3)


def reach(out,s):
    im=header("小腿覆盖  /  右臂预抓位","固定姿态逆解    ·    张开夹爪    ·    未执行抓取","M4    /    C")
    q=np.load(out/"S0.npz")["q"]
    roi=np.load(out/'projection.npz')
    reach=json.loads((out/"reach.json").read_text())
    w=reach["preferred"]
    v=w["vertex"]
    p=np.array(w["target"])[:3,3]
    top=View(s,(1120,558),"top",override=dict(eye=[0,0,1],center=[-.082,0,.85],span=2.288))
    zoom=View(s,(684,558),"grasp",arm=w["q"],override=dict(center=[.415,-.340,.892],eye=[1.3,-1.15,.7],span=.552))
    layer=top.render(q)
    overlay=Image.new("RGBA",layer.size)
    d=ImageDraw.Draw(overlay)
    pts=top.xy(np.c_[roi["xy"],roi["z"]])
    for (x,y),on in zip(pts,roi["covered"]):
        d.rectangle((x-.6,y-.6,x+.6,y+.6),(0,133,116,170) if on else (212,42,32,210))
    poly=pts[ConvexHull(pts).vertices]
    d.line(np.vstack((poly,poly[0])).ravel().tolist(),TEAL,3)
    layer.paste(overlay,(0,0),overlay)
    d=ImageDraw.Draw(layer)
    path=top.xy(q[s.near])
    d.line(path.ravel().tolist(),WHITE,7)
    d.line(path.ravel().tolist(),BLUE,4)
    for r in reach['valid']:
        mark(layer,*top.xy(q[r['vertex']]),BLUE,8)
    x,y=top.xy(q[v])
    mark(layer,x,y,INK,12)
    d.line([x,y+11,x,y+39,x+17,y+39],INK,2)
    text(d,x+25,y+39,f"#{v}",25,INK,True)
    center=pts.mean(0)
    d.line([center[0],center[1]-10,center[0],center[1]-65,center[0]-36,center[1]-89],TEAL,3)
    text(d,center[0]-43,center[1]-89,"右小腿  ·  膝至踝",24,INK,True,"rm")
    text(d,28,36,"床头",23,INK,True)
    text(d,1085,36,"床尾",23,INK,True,"rm")
    text(d,36,515,"蓝线   近侧被边      /      蓝点   通过检查的候选",21,BLUE,True)
    detail=zoom.render(q)
    d=ImageDraw.Draw(detail)
    a,b=zoom.xy(np.array([p,q[v]]))
    d.line([*a,*b],WHITE,7)
    d.line([*a,*b],TEAL,4)
    mark(detail,*a,TEAL,10)
    mark(detail,*b,INK,10)
    for z,col,suffix in [(a,TEAL,"预抓位"),(b,INK,f"被边  #{v}")]:
        x,y=z
        d.line((x+9,y,x+68,y),WHITE,4)
        d.rounded_rectangle((x+65,y-22,x+240,y+22),8,col)
        text(d,x+151,y,suffix,22,WHITE,True,"mm")
    im.paste(layer,(44,188))
    im.paste(detail,(1192,188))
    d=ImageDraw.Draw(im)
    text(d,45,145,"被面投影    /    目标区域与材料编号",27,TEAL,True)
    text(d,1192,145,"H1 右臂    /    正解复核",27,TEAL,True)
    pct=float(roi["covered"].mean())
    for x,title,stat,extra in [
        (45,"右小腿投影覆盖",f"{pct:.1%}",f'{int(roi["covered"].sum()):,} / {len(pts):,} 个 2 mm 采样格'),
        (527,"通过检查的预抓位",f'{len(reach["valid"])} / 7',f'当前选用材料点 #{v}'),
        (1010,"工作点高于被边",f"{(p[2]-q[v,2])*1000:.0f} mm",f'夹爪开度 {reach["gap_m"]*1000:.0f} mm'),
        (1450,"最小关节余量",f'{w["margin_rad"]:.3f} rad',"静态端点检查")]:
        text(d,x,798,title,23,MUTED)
        text(d,x,858,stat,43,INK,True)
        text(d,x,919,extra,22,MUTED)
    d.line((44,968,1876,968),"#c6d7df",2)
    text(d,44,1020,"预抓工作点    "+"    ".join(f"{a}  {b:+.4f} m" for a,b in zip("XYZ",p)),26,INK,True)
    text(d,1876,1020,"床基座世界系    /    近侧为 −Y    /    向下接近",23,MUTED,False,"rm")
    im.save(out/"media/reach.png")
    return zoom.info()

def outlines(out,s):
    im=header("床与假人  /  接触轮廓","按实际静态碰撞体投影    ·    隐去被子和 H1","M4    /    GEOMETRY")
    for name,y,center,height in [("top",131,.85,486),("side",643,.83,360)]:
        cam=s.cfg["cameras"][name]
        eye=cam["eye"]
        view=View(s,(1550,height),name,override=dict(eye=eye,center=[-.12,0,center],span=2.68))
        layer=view.render()
        d=ImageDraw.Draw(layer)
        for k,v in {**s.body,**s.bed}.items():
            pix=view.xy(v)
            color=("#c84619" if k=="9" else TEAL) if k.isdigit() else (BLUE if k in ('pad','pillow') else "#813399")
            line=pix[ConvexHull(pix).vertices]
            d.line(np.vstack([line,line[0]]).ravel().tolist(),color,2)
        im.paste(layer,(44,y))
    d=ImageDraw.Draw(im)
    for i,(label,color) in enumerate([("假人及衣物",TEAL),("右小腿","#c84619"),("床垫和枕垫",BLUE),("升起的护栏","#813399")]):
        y=214+76*i
        d.line([1630,y,1674,y],color,5)
        text(d,1694,y,label,24,INK,True)
    text(d,1630,697,"垫面高 765 mm",22,INK,True)
    text(d,1630,750,"床板水平",22,INK)
    text(d,1630,803,"立柱已卸下",22,INK)
    text(d,1630,856,"底架仅展示",22,INK)
    text(d,44,1041,"俯视与侧视均为正交投影，轮廓线显示各凸体的投影边界。",22,MUTED)
    im.save(out/"media/contours.png")


if __name__=="__main__":
    root=Path(sys.argv[1])
    s=Room(root)
    (root/"media").mkdir(exist_ok=True)
    grasp=reach(root,s)
    outlines(root,s)
    cam=s.cfg["cameras"]["proposed"]
    z=np.subtract(cam["target"],cam["eye"])
    z/=np.linalg.norm(z)
    x=np.cross(z,[0,0,1])
    x/=np.linalg.norm(x)
    y=np.cross(z,x)
    T=np.eye(4)
    T[:3]=np.stack([x,y,z,cam["eye"]],axis=1)
    save(root/"poses.json",dict(chassis=np.eye(4),links=s.info["poses"],manikin_offsets=s.info["offsets"],
        old_link_origins=s.info["origin"],mattress_top=[s.cfg['bed']['center_x'],0,s.cfg['bed']['top']],
        proposed_cv_to_world=T,proposed_fovy_deg=cam["fovy_deg"],pregrasp_camera=grasp))
