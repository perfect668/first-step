"""Summarize the five fixed cases, with all material pairs available for an offline audit."""
import csv
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from replay import text, INK, MUTED, WHITE
from movie import LABELS
from score import pairs, measure

COLORS = ["#184e91","#c05419","#008272","#7c4bb2","#b53367"]


def write(path, values):
    with path.open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(values[0]))
        w.writeheader()
        w.writerows(values)


def report(root):
    cfg=json.loads((root/"config.json").read_text())
    pair=pairs(np.load(root/"mesh.npz")["mirror"])
    results, events, data, all_pairs = [],[],{},[]
    for case,_,_ in cfg["cases"]:
        out=root/case
        res=json.loads((out/"result.json").read_text())
        ev=res["events"]
        if not (out/"trajectory.npz").exists():
            continue
        q=np.load(out/"trajectory.npz")["q"].astype(float)
        corner,mse=measure(q,pair)
        release=ev.get("pre_release",{}).get("tick")
        data[case]=(np.arange(len(q))/120,corner,mse,release)
        for key,e in ev.items():
            k=e["tick"]
            row=dict(case=case,event=key,tick=k,time_s=k/120,corner_cm=corner[k],cloth_cm2=mse[k])
            for a,i in [("A",0),("B",483)]:
                row.update({f"{a}_{axis}_m":x for axis,x in zip("xyz",q[k,i])})
            events.append(row)
        if "settled" not in ev:
            continue
        t=ev["settled"]["tick"]
        p=q[t]*1000
        diff=np.linalg.norm(p[pair[0],:2]-p[pair[1],:2],axis=1)
        for a,b,d in zip(*pair,diff):
            row=dict(case=case,vertex=a,mirror=b,distance_mm=d)
            for label,i in [("moving",a),("receiving",b)]:
                row.update({label+"_"+axis+"_mm":x for axis,x in zip("xyz",p[i])})
            all_pairs.append(row)
        worst=int(np.argmax(diff))
        drift=np.linalg.norm(q[:,483,:2]-q[0,483,:2],axis=1)*1000
        results.append(dict(case=case,rms_mm=float(np.sqrt(np.mean(diff**2))),
            p95_mm=float(np.percentile(diff,95)), max_mm=float(diff.max()),
            over_20mm=int((diff>20).sum()), worst_id=pair[0][worst],worst_mirror=pair[1][worst],
            max_z_mm=float(p[:,2].max()), A_z_mm=p[0,2], B_z_mm=p[483,2],
            B_max_drift_mm=drift.max(), B_final_drift_mm=drift[-1],
            pre_cm=corner[release],post_one_tick_cm=corner[release+1],
            fully_open_cm=corner[ev["fully_open"]["tick"]],settled_cm=corner[t]))
    if events:
        write(root/"events.csv",events)
    if all_pairs:
        write(root/"pairs.csv",all_pairs)
        write(root/"alignment.csv",results)
    if data:
        curves(root, data)
    if len(results)==5:
        alignment(root, all_pairs, results)


def curves(root, data):
    im=Image.new("RGB",(1760,1120),WHITE)
    d=ImageDraw.Draw(im)
    text(d,52,48,"方巾对角折叠    /    误差随时间的变化",38,INK,True)
    text(d,1708,51,"五组开发初态    ·    所有物理步",23,MUTED,False,"rm")
    for i,case in enumerate(data):
        x=66+333*i
        d.line((x,112,x+47,112),COLORS[i],6)
        text(d,x+59,111,LABELS[case],24,COLORS[i],True)
    for panel in range(4):
        zoom=bool(panel%2)
        metric=panel//2+1
        x0,y0=106+(panel%2)*858,226+(panel//2)*426
        w,h=731,300
        top=[45,2.25,360,2.4][panel]
        ystep=[9,.5,60,.4][panel]
        stop=3.0 if zoom else 7.5
        tx=lambda a:x0+w*a/stop
        ty=lambda a:y0+h-h*a/top
        title="角点距离（cm）" if metric==1 else "整布误差（cm²）"
        text(d,x0,y0-48,title,26,INK,True)
        text(d,x0+w,y0-47,"从松开前一帧起（秒）" if zoom else "从空爪起点起（秒）",21,MUTED,False,"rm")
        for v in np.arange(0,top+.001,ystep):
            d.line((x0,ty(v),x0+w,ty(v)),"#d1dde7",2)
            text(d,x0-15,ty(v),f"{v:g}",19,MUTED,False,"rm")
        for v in np.arange(0,stop+.001,.5 if zoom else 1.5):
            d.line((tx(v),y0,tx(v),y0+h),"#e1eaf0",2)
            text(d,tx(v),y0+h+22,f"{v:g}",20,MUTED,False,"mm")
        if panel==1:
            d.line((x0,ty(2),x0+w,ty(2)),"#af3d28",2)
            text(d,x0+w-10,ty(2)-18,"2 cm 成功线",18,"#af3d28",True,"rm")
        if not zoom and data.get("standard",[None]*4)[3] is not None:
            x=tx(data["standard"][3]/120)
            for j in range(y0,y0+h,14):
                d.line((x,j,x,j+7),"#637b90",2)
            text(d,x+9,y0+18,"松开",18,MUTED)
        for i,(case,series) in enumerate(data.items()):
            if zoom and series[3] is None:
                continue
            s=series[3] if zoom else 0
            pts=[(tx(t-series[0][s]),ty(v)) for t,v in zip(series[0][s:],series[metric][s:])]
            if len(pts)<2:
                continue
            layer=Image.new("RGBA",(w+1,h+1))
            ld=ImageDraw.Draw(layer)
            ld.line([(int(x-x0),int(y-y0)) for x,y in pts],COLORS[i],4 if i==0 else 3)
            im.paste(layer,(x0,y0),layer)
            x,y=pts[-1]
            if y>=y0:
                d.ellipse((x-6,y-6,x+6,y+6),COLORS[i],outline=WHITE,width=1)
    d.line((52,1026,1708,1026),"#cddae5",2)
    text(d,52,1070,"左图显示全程，部分曲线重合。右图放大释放后的变化，圆点标记首次满足落稳判据的时刻。",22,MUTED)
    im.save(root/"errors.png")


def alignment(root, rows, results):
    # Both outlines and every connecting segment use coordinates after settling.
    im=Image.new("RGB",(1740,870),WHITE)
    d=ImageDraw.Draw(im)
    text(d,46,46,"落稳后两层布的水平错位",37,INK,True)
    text(d,1690,48,"每组 231 对    /    俯视投影",24,MUTED,False,"rm")
    text(d,46,105,"每条线段连接一对实际布点，圆点为折过来的一侧。图中保留布的旋转角度。",22,MUTED)
    for j,(label,col) in enumerate([("小于 10 mm","#26847c"),("10 至 20 mm","#d18a20"),("超过 20 mm","#b03151")]):
        x=46+j*320
        d.line((x,164,x+36,164),col,5)
        text(d,x+49,162,label,21,col,True)
    for i,r in enumerate(results):
        name=r["case"]
        cx=186+i*342
        text(d,cx,234,LABELS[name],25,INK,True,"mm")
        arr=[row for row in rows if row["case"]==name]
        pts=np.array([[[row[prefix+"_"+axis+"_mm"] for axis in "xy"]
                        for prefix in ("receiving","moving")] for row in arr])
        mid=(pts.min((0,1))+pts.max((0,1)))/2
        uv=(pts-mid)*[.88,-.88]+[cx,428]
        d.rounded_rectangle((cx-162,264,cx+162,592),9,"#f0f5f8")
        for row,(a,b) in zip(arr,uv):
            gap=row["distance_mm"]
            col="#b03151" if gap>20 else "#d18a20" if gap>=10 else "#26847c"
            d.line((*a,*b),col,2)
            d.ellipse((b[0]-2.5,b[1]-2.5,b[0]+2.5,b[1]+2.5),col)
        for j,s in enumerate([f"均方根   {r['rms_mm']:.2f} mm",f"最大值   {r['max_mm']:.2f} mm",
                               f"超过 20 mm    {r['over_20mm']} 对"]):
            text(d,cx,632+j*49,s,22,INK if j<2 else "#b03151",j==2,"mm")
    d.line((46,783,1694,783),"#cddae5",2)
    text(d,46,823,"颜色只用于观察局部错位。任务的 2 cm 成功条件仅适用于 A、B 两角，整布误差单独报告。",22,MUTED)
    im.save(root/"alignment.png")


if __name__=="__main__":
    report(Path(sys.argv[1]))
