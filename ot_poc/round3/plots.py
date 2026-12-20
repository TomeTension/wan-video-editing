"""Plot measured numbers and latent RMS maps. No model invocation."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy import ndimage as ndi

from analyze import POC,read_csv,load,evaluation_mask
from figures import HEAT,colors
FONT=Path("C:/Windows/Fonts")
DARK="#152C3C"
SUB="#496375"
TEAL="#00786D"
BLUE="#235BA0"
RUST="#B54320"
LIGHT="#F3F7F9"
LINE="#D8E3EB"
WHITE="#FFFFFF"


def canvas(w,h,zoom=2):
    img=Image.new("RGB",(w*zoom,h*zoom),WHITE)
    draw=ImageDraw.Draw(img)
    def xy(x,y):
        return (round(x*zoom),round(y*zoom))
    def txt(x,y,s,fs=18,color=DARK,bold=False,anchor="lm"):
        f=ImageFont.truetype(str(FONT/("msyhbd.ttc" if bold else "msyh.ttc")),round(fs*zoom))
        draw.text(xy(x,y),s,font=f,fill=color,anchor=anchor)
    def line(p,q,color=LINE,width=1):
        draw.line((*xy(*p),*xy(*q)),color,round(zoom*width))
    def rect(l,t,r,b,c):
        draw.rectangle((*xy(l,t),*xy(r,b)),fill=c)
    def circle(x,y,r,c):
        draw.ellipse((*xy(x-r,y-r),*xy(x+r,y+r)),fill=c)
    return img,txt,line,rect,circle


def candidates(root):
    p=root/"candidates.csv"
    return read_csv(p) if p.exists() else []


def summary(root,out=None):
    rows=read_csv(root/"trajectory.csv")
    probes=candidates(root)
    doc=load(root/"adaptive.json")
    height=645+49*max(1,len(probes))
    img,txt,line,rect,circle=canvas(1200,height)
    txt(36,41,"在线自适应编辑  /  覆盖率与背景泄漏",30,DARK,True)
    meta=doc["input"]
    txt(1161,42,f"{meta['model'].removesuffix('-diffusers')}    ·    seed {meta['seed']}    ·    η = {doc['settings']['eta']:g}",17,SUB,False,"rm")
    txt(37,89,"在 Joint 实际采样轨迹上测量。覆盖率用于触发探测，汽车轮廓仅用于事后计算背景能量占比。",18,SUB)
    for x,col,name in [(85,BLUE,"有效覆盖率"),(311,TEAL,"方向背景能量占比 LER"),(638,RUST,"探测位置")]:
        line((x,143),(x+31,143),col,3)
        circle(x+15,143,4,col)
        txt(x+44,143,name,17)
    threshold=float(rows[0]["threshold"])
    txt(1155,143,"虚线为触发阈值 %.2f%%"%(threshold*100),17,SUB,False,"rm")
    X=lambda i:92+1054*i/max(1,len(rows)-1)
    Y=lambda v:465-270*v
    for p in (r for r in rows if r["probed"]=="True"):
        x=X(int(p["step"]))
        rect(x-20,188,x+20,465,"#FFF1E9")
    for p in range(0,101,20):
        y=Y(p/100)
        line((86,y),(1155,y))
        txt(71,y,f"{p}%",15,SUB,False,"rm")
    y=Y(threshold)
    for x in range(86,1149,14):
        line((x,y),(x+7,y),"#8A939E",1.5)
    for k,color in (("support",BLUE),("raw_ler",TEAL)):
        pts=[(X(i),Y(float(r[k]))) for i,r in enumerate(rows)]
        for p,q in zip(pts,pts[1:]):
            line(p,q,color,3)
        for i,(x,y) in enumerate(pts):
            circle(x,y,5.5,WHITE)
            circle(x,y,4,color)
            if rows[i]["probed"]=="True" and k=="support":
                circle(x,y,8,RUST)
                circle(x,y,5,WHITE)
                circle(x,y,3,color)
    for i,r in enumerate(rows):
        probe=r["probed"]=="True"
        txt(X(i),486,str(i),16,RUST if probe else SUB,probe,"mm")
    txt(35,486,"步",16,SUB)
    rect(35,527,1165,569,LIGHT)
    cols=[104,271,463,648,842,1069]
    for x,h in zip(cols,("探测步","候选强度","候选旋转角","拟合误差","等响应代价降幅","实际决策")):
        txt(x,548,h,17,DARK,True,"mm")
    for n,r in enumerate(probes):
        y=594+n*49
        strings=[r["step"],"%.4f"%float(r["candidate_scale"]),"%.3f°"%float(r["candidate_angle_deg"]),
                 "%.2f%%"%(100*float(r["fit_error"])),"%+.2f%%"%(100*float(r["offline_local_gain"])),
                 "采纳" if r["accepted"]=="True" else "保留 FS"]
        for j,(x,s) in enumerate(zip(cols,strings)):
            c=RUST if j==3 else (TEAL if j==4 and float(r["offline_local_gain"])>0 else DARK)
            txt(x,y,s,18,c,j in (0,3,4),"mm")
        line((35,y+24),(1165,y+24))
    if not probes:
        txt(600,594,"本次没有形成可评估的完整候选",18,SUB,False,"mm")
    txt(36,height-38,"表中仅列出完成预览的候选。等响应代价降幅为负时，代价上升。",17,SUB)
    txt(1165,height-38,f"探测 {doc['probed']} 次   ·   采纳 {doc['accepted']} 个   ·   {doc['nfe']} 次前向",17,DARK,True,"rm")
    img.resize((1440,round(height*1.2)),Image.Resampling.LANCZOS).save((out or root)/"coverage.png")


def maps(root,out=None):
    data=candidates(root)
    height=230+232*max(1,len(data))
    img,txt,line,rect,circle=canvas(1376,height,1)
    count=sum(r["accepted"]=="True" for r in data)
    txt(32,38,f"方向与下一步去噪响应  /  {len(data)} 个完整候选，采纳 {count} 个",29,DARK,True)
    if not data:
        txt(32,100,"本次没有完整预览可供绘制。",18,SUB)
        img.save((out or root)/"previews.png")
        return
    txt(32,87,"虚线标示汽车评估轮廓。每对能量图先分别归一到单位范数，再共用色标。图下为车外能量占比。",18,SUB)
    txt(1068,85,"低",15,SUB)
    img.paste(Image.fromarray(colors(np.tile(np.linspace(0,1,190),(12,1)),HEAT)),(1100,79))
    txt(1305,85,"高",15,SUB)
    centers=(263,564,908,1209)
    line((736,124),(736,height-84))
    for k,h in enumerate(("原始 FS 方向","候选方向","FS 局部响应","候选局部响应")):
        txt(centers[k],141,h,19,DARK,True,"mm")
    mask=evaluation_mask()[8]
    yy,xx=np.indices(mask.shape)
    edge=(mask^ndi.binary_erosion(mask)) & (((xx+yy*.6)%10)<5)
    with np.load(root/"energy.npz") as bank:
        for j,r in enumerate(data):
            i=r["step"]
            y=170+232*j
            txt(18,y+64,f"第 {i} 步",19,DARK,True)
            accepted=r["accepted"]=="True"
            txt(18,y+99,"已采纳" if accepted else "未采纳",15,TEAL if accepted else RUST)
            for pair,(a,b,field) in enumerate([("d","candidate","direction"),("before","after","response")]):
                one,two=[bank[f"{kind}_{i}"] for kind in (a,b)]
                grids=[np.mean((arr/np.linalg.norm(arr))**2,axis=0)**.5 for arr in (one,two)]
                scale=np.quantile(grids,.995)
                for k,grid in enumerate(grids):
                    x=centers[2*pair+k]
                    z=np.asarray(Image.fromarray((grid/scale).astype("float32")).resize((448,256),Image.Resampling.BILINEAR))
                    vals=colors(z,HEAT)
                    vals[edge]=[255,255,255]
                    img.paste(Image.fromarray(vals).resize((280,160),Image.Resampling.LANCZOS),(x-140,y))
                    frac=float(r[field+("_ler_proposed" if k else "_ler_before")])
                    s="%.2f%%"%(100*frac)
                    diff=float(r[field+"_drop_pp"])
                    if k:
                        s+="    (%+.2f 个百分点)"%(-diff)
                    txt(x,y+187,s,17,(TEAL if diff>0 else RUST) if k else DARK,True,"mm")
    txt(32,height-43,"响应为相对取消本步注入的下一步干净潜变量预测差。图示用各潜帧的均方根，截断至每对第 99.5 百分位。",17,SUB)
    img.save((out or root)/"previews.png")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=Path,default=POC/"joint")
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    out=args.out or args.run
    out.mkdir(exist_ok=True,parents=True)
    summary(args.run,out)
    maps(args.run,out)
