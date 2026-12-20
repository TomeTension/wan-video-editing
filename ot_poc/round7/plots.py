"""Quantitative panels and side-by-side previews. Read only saved R6/R7 arrays."""
import argparse
import sys
import numpy as np
from PIL import Image,ImageDraw
from scipy import ndimage as ndi

from evidence import (R7,RESULTS,REPORT,EVIDENCE,VAL,VIS,SCENES,EVENTS,SWAP,read,rows,rgb_path)
sys.path[:0]=[str(R7.parent),str(R7.parent.parent)]
from figures import label,colors,gradient,HEAT,INK,MUTED,PAPER,BLUE,ORANGE
from video_io import write_video

GREEN="#087064"
TINT="#e0f3ee"
GOLD="#a55b16"
PINK="#a33b44"
LINE="#d6e0e9"
GRAY="#e8eef4"
DARK="#112436"
SUN="#ffdda0"
LIGHT="#e3edf6"


def text(im,x,y,s,size=17,c=INK,b=False,a="lm"):
    label(im,x,y,s,size,c,b,a)


def header(width,height,title,subtitle):
    im=Image.new("RGB",(width,height),PAPER)
    text(im,28,40,title,30,INK,True)
    text(im,28,86,subtitle,18,MUTED)
    return im


def spatial():
    im=header(1490,1136,"R7     |    前两步的方向响应集中在哪里？",
        "每行显示第 9 帧和对应潜帧，白色虚线为评估轮廓。右侧的百分数汇总全部 5 个潜帧，用于量化空间重叠。")
    e={x["scene"]:x for x in rows(EVIDENCE/"events.csv")}
    for x,s in [(28,"输入片源"),(175,"原始画面"),(492,"对齐权重 M²"),(810,"水平错位半幅"),(1140,"车内权重占比与面积占比")]:
        text(im,x,135,s,18,INK,True)
    for i,scene in enumerate(SCENES):
        y=164+i*186
        r=e[scene]
        text(im,28,y+43,scene,20,INK,True)
        text(im,28,y+83,"触发步  "+r["event"],16,MUTED)
        text(im,28,y+117,"面积比  %.1f%%"%(float(r["roi_fraction"])*100),15,MUTED)
        roi=np.load(VAL/scene/"roi.npy")[8]
        edge=roi^ndi.binary_erosion(roi,iterations=3)
        xx,yy=np.indices(roi.shape)
        edge &= ((xx+yy*.65)%12)<7
        pic=np.load(rgb_path(scene,"source"),mmap_mode="r")[8]
        m=np.load(VAL/scene/"arms/weights.npy").squeeze()[2]
        for j,x in enumerate((175,492,810)):
            if j:
                w=m if j==1 else np.roll(m,m.shape[1]//2,axis=1)
                data=colors((w**2).repeat(16,0).repeat(16,1),HEAT)
                data[edge]=255
            else:
                data=pic
            im.paste(Image.fromarray(data).resize((301,172),Image.Resampling.LANCZOS),(x,y))
        draw=ImageDraw.Draw(im)
        for j,(key,c,tag) in enumerate([("target_mass2",GREEN,"对齐"),("shift_target_mass2",GOLD,"错位")]):
            v=float(r[key])
            yy0=y+36+j*52
            text(im,1140,yy0,tag,16,c,True)
            draw.rectangle((1192,yy0-7,1376,yy0+7),fill=GRAY)
            draw.rectangle((1192,yy0-7,1192+184*v,yy0+7),fill=c)
            xbase=1192+184*float(r["roi_fraction"])
            draw.line((xbase,yy0-11,xbase,yy0+11),fill=INK,width=2)
            text(im,1462,yy0,f"{v:.1%}",17,c,True,"rm")
        text(im,1140,y+141,"对齐占比 / 面积比     %.2f 倍"%float(r["target_lift"]),16,MUTED)
    text(im,28,1110,"深色竖线标出潜空间车体面积占比。静态权重覆盖率不包含触发步的方向能量。",16,MUTED)
    text(im,1160,1110,"0",15,MUTED)
    gradient(im,1189,1104,228,HEAT)
    text(im,1455,1110,"1",15,MUTED)
    im.save(VIS/"spatial.png")


def event_plot():
    im=header(1488,945,"R7     |    覆盖率首次上穿时，车内外响应如何变化？",
            "从上一步到触发步，五片的车内能量均衰减得更快。末两列在同一状态上计算，只反映车外能量占比的变化。")
    e={x["scene"]:x for x in rows(EVIDENCE/"events.csv")}
    draw=ImageDraw.Draw(im)
    for x,s in [(26,"片源"),(200,"覆盖率与阈值"),(552,"方向能量保留率"),(948,"车外 / 车内"),(1124,"帧间贡献"),(1300,"帧内贡献")]:
        text(im,x,145,s,19,INK,True)
    text(im,200,183,"0                                      步号 19",15,MUTED)
    text(im,552,183,"车内",16,BLUE,True)
    text(im,630,183,"车外",16,ORANGE,True)
    text(im,948,183,"能量比放大倍数",15,MUTED)
    text(im,1124,183,"百分点",15,MUTED)
    text(im,1300,183,"百分点",15,MUTED)
    for i,name in enumerate(SCENES):
        y=215+i*132
        r=e[name]
        trace=read(VAL/name/"arms/trace.json")
        k=int(r["event"])
        text(im,27,y+37,name,21,INK,True)
        text(im,27,y+76,f"第 {k} 步触发",17,MUTED)
        left=200
        xy=lambda step,v:(left+step*15,y+102-92*v)
        draw.rectangle((left,y+10,left+285,y+102),fill="#ffffff",outline=LINE)
        for n in range(0,19,1):
            draw.line((xy(n,trace["threshold"]),xy(n+.54,trace["threshold"])),fill="#8396ab",width=2)
        draw.line([xy(j,v) for j,v in enumerate(trace["support"])],width=3,fill=BLUE)
        x1,y1=xy(k,trace["support"][k])
        draw.line((x1,y+10,x1,y+102),fill=ORANGE,width=2)
        draw.ellipse((x1-5,y1-5,x1+5,y1+5),fill=ORANGE)
        for j,(key,c) in enumerate([("fg_ratio",BLUE),("bg_ratio",ORANGE)]):
            val=float(r[key])
            h=y+32+j*44
            draw.rectangle((552,h-8,798,h+8),fill=GRAY)
            draw.rectangle((552,h-8,552+246*val,h+8),fill=c)
            text(im,892,h,f"{val:.2%}",18,c,True,"rm")
        text(im,1006,y+56,"%.2f ×"%float(r["odds_ratio"]),21,INK,True,"mm")
        for x,key in [(1166,"frame_pp"),(1345,"spatial_pp")]:
            val=float(r[key])
            text(im,x,y+56,f"{val:+.3f}",21,GREEN if val<0 else GOLD,True,"mm")
        draw.line((28,y+122,1456,y+122),fill=LINE)
    text(im,27,910,"橙点为首次超过阈值的步。覆盖率轨迹来自 R6 全程 FS，柱长取触发步能量 / 上一步能量，分母按区域分别计算。",17,MUTED)
    im.save(VIS/"events.png")


PANELS={
    "space":("空间对齐与强度控制", [("source","原始输入"),("T2","全程 FS"),("scalar","全局标量"),("frame","逐帧标量"),
                                ("shift_frame","逐帧等范数错位"),("mask","对齐门控")]),
    "time":("门控时机与事件停注",[("source","原始输入"),("T2","全程 FS"),("stop","触发即停"),("fixed4","固定第 4 步门控"),
                                ("timing_swap","置换切点门控"),("mask","触发当步门控")]),
    "words":("移除 bright 如何影响成片",[("T2","全程亮红"),("mask","亮红 + 门控"),("late_red","后段普通红"),
                                 ("late_red_mask","后段普通红 + 门控"),("red","全程普通红"),("red_mask","普通红重算门控")])
}


def panel(key):
    title,entries=PANELS[key]
    scores={(r["scene"],r["arm"]):r for r in rows(REPORT/"videos.csv",reference="source")}
    bank={(n,k):np.load(rgb_path(n,k),mmap_mode="r") for n in SCENES for k,_ in entries}
    canvas=Image.new("RGB",(1920,1216),DARK)
    text(canvas,22,32,"R7     /     "+title,29,"white",True)
    text(canvas,22,73,"每格下方为整片净增红 G 与源片车外绝对色偏 B。橙色表示未达增红要求。未对视频进行背景合成。",18,"#b9cfdf")
    for j,(k,title) in enumerate(entries):
        x=126+j*296
        text(canvas,x,114,title,19,"#e8f4ff",True)
        for i,n in enumerate(SCENES):
            y=145+i*213
            if j==0:
                text(canvas,13,y+54,n,18,"white",True)
                text(canvas,13,y+94,f"触发 {EVENTS[n]}",16,"#a4bbd3")
                if key=="time":
                    text(canvas,13,y+125,f"置换 {SWAP[n]}",16,"#a4bbd3")
            if k=="source":
                s,c="输入    ·    轮廓仅用于评估","#b4cde1"
            else:
                r=scores[n,k]
                c="#8ae0cc" if r["success"]=="True" else SUN
                s=f"G {float(r['net']):+.4f}      B {float(r['bg_red_abs']):.5f}"
            text(canvas,x,y+181,s,16,c)
    frames=[]
    for f in range(17):
        im=canvas.copy()
        text(im,1895,38,f"{f+1:02d} / 17",19,"white",True,"rm")
        for i,n in enumerate(SCENES):
            for j,(k,_) in enumerate(entries):
                thumb=Image.fromarray(bank[n,k][f]).resize((287,164),Image.Resampling.LANCZOS)
                im.paste(thumb,(126+j*296,145+i*213))
        frames.append(im)
    frames[8].save(VIS/(key+".png"))
    write_video(VIS/(key+".mp4"),frames,12)
    print("Rendered",key)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--local-only",action="store_true")
    args=cli.parse_args()
    VIS.mkdir(exist_ok=True)
    spatial()
    event_plot()
    if not args.local_only:
        for name in PANELS: panel(name)
