"""Control-step traces from the recorded standard cases, without smoothing."""
from pathlib import Path
import sys
import numpy as np
from PIL import Image,ImageDraw
from tables import rows
from replay import text, INK, MUTED, WHITE
from side import COLORS, ORANGE


def draw(root):
    im=Image.new("RGB",(1720,1280),WHITE)
    d=ImageDraw.Draw(im)
    text(d,46,53,"H1 对角折叠    /    标准摆法的误差变化",37,INK,True)
    for i,name in enumerate(["M2  规则直出","规则 + MPPI"]):
        x=1125+i*290
        d.line((x,53,x+50,53),COLORS[i],6)
        text(d,x+62,53,name,22,COLORS[i],True)
    for col,scenario in enumerate(["normal","push"]):
        x=108+col*847
        w,h=695,222
        datasets=[rows(root/scenario/"standard"/m/"states.csv") for m in ("direct","mppi")]
        text(d,x,131,["正常折叠","局部横向推移 6 cm"][col],29,INK,True)
        for j,(key,title) in enumerate([("corner_cm","两角水平距离（cm）"),
                                       ("corner_cm","松开后角距（cm）"),
                                       ("cloth_cm2","松开后整布误差（cm²）")]):
            y=228+330*j
            ts=0 if j==0 else 113
            end=max(len(a)-1 for a in datasets)
            xend=int(np.ceil(end/20))*20
            xticks=list(range(0,xend+1,40)) if j==0 else [113]+list(range(130,xend+1,20))
            top=[45,2.5,6][j]
            peak=max([float(s[key]) for a in datasets for s in a[ts:]] or [0])
            if peak>top:
                top=float(np.ceil(peak*1.03))
            X=lambda t:x+w*(t-ts)/(xend-ts)
            Y=lambda v:y+h-h*v/top
            text(d,x,y-41,title,22,INK,True)
            if j==0:
                d.rectangle((X(113),y,X(xend),y+h),"#f0f6fc")
                if col:
                    d.rectangle((X(35),y,X(38),y+h),"#fde3d4")
            for val in np.linspace(0,top,6 if j<2 else 7):
                d.line((x,Y(val),x+w,Y(val)),"#d3dfea",2)
                text(d,x-16,Y(val),f"{val:.2g}",19,MUTED,False,"rm")
            for k in xticks:
                d.line((X(k),y,X(k),y+h),"#dde6f0",1)
                text(d,X(k),y+h+24,str(k),20,MUTED,False,"mm")
            if j==0:
                text(d,X(113)+10,y+23,"进入松开阶段",18,MUTED)
                if col:
                    text(d,X(38)+7,y+h-20,"推移",19,ORANGE,True)
            if j==1:
                d.line((x,Y(2),x+w,Y(2)),ORANGE,2)
                text(d,x+10,Y(2)-17,"2 cm 成功线",18,ORANGE)
            for i,a in enumerate(datasets):
                pts=[(X(int(s["tick"])//5),Y(float(s[key]))) for s in a[ts:]]
                if len(pts)<2:
                    continue
                d.line(pts,COLORS[i],4)
                u,v=pts[-1]
                d.ellipse((u-6,v-6,u+6,v+6),COLORS[i],outline=WHITE,width=1)
                if j:
                    text(d,u+10,v-16,f"{float(a[-1][key]):.2f}",18,COLORS[i],True)
    d.line((46,1182,1674,1182),"#cddae5",2)
    text(d,46,1225,"横轴为全局控制步。第 113 步末仍保持抓取，第 114 步开始松开。圆点为各自的计分时刻。",23,MUTED)
    im.save(root/"media/errors.png")


if __name__=="__main__":
    draw(Path(sys.argv[1]))
