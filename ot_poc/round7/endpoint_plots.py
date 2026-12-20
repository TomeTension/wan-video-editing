"""Direct, per-scene matching and framewise red-gain plots."""
from PIL import ImageDraw
from plots import header,text,GREEN,TINT,GOLD,PINK,LINE,GRAY,MUTED,INK,BLUE,ORANGE,VIS
from evidence import rows,SCENES,REPORT,EVIDENCE
from report import PAIRS

LEVELS=[
    ("空间","mask","frame","对齐门控 / 逐帧标量"),
    ("空间","mask","shift_frame","对齐门控 / 逐帧错位"),
    ("强度","frame","scalar","逐帧标量 / 全局标量"),
    ("强度","scalar","T2","全局标量 / 全程 FS"),
    ("基线","mask","T2","对齐门控 / 全程 FS"),
    ("时间","mask","fixed4","触发门控 / 固定第 4 步"),
    ("时间","mask","timing_swap","触发门控 / 置换切点"),
    ("措辞","late_red","T2","后段去词 / 全程 FS"),
    ("措辞","late_red_mask","mask","门控后段去词 / 亮红门控"),
    ("措辞","late_red_mask","late_red","后段普通红，门控 / 无门控"),
    ("补测","red","T2","全程普通红 / 全程 FS"),
    ("补测","red_mask","red","全程普通红，门控 / 无门控")
]
LINES=[
    ("空间", [("T2","FS",BLUE),("mask","对齐",GREEN),("frame","逐帧",ORANGE),
            ("shift_frame","错位","#854e97"),("scalar","全局","#698298")]),
    ("时机", [("mask","触发",GREEN),("fixed4","固定",ORANGE),("timing_swap","置换","#854e97"),("stop","停注","#698298")]),
    ("措辞", [("T2","FS",BLUE),("mask","对齐",GREEN),("late_red","去词",ORANGE),
            ("late_red_mask","去词门控","#854e97"),("red","普通红","#698298")])
]


def matched():
    w,h=1550,1186
    im=header(w,h,"R7    |    哪些成片能在相近增红下比较？",
        "每格上方为车外色偏相对变化，下方为净增红相对变化。以斜线右侧为分母。灰格不参与配对均值。")
    draw=ImageDraw.Draw(im)
    cells={(r["scene"],r["arm"],r["control_arm"]):r for r in rows(REPORT/"pairs.csv",reference="source")}
    summary={r["contrast"]:r for r in rows(EVIDENCE/"contrasts.csv",reference="source")}
    centers=[455+174*i for i in range(5)]
    text(im,28,148,"问题",16,MUTED,True)
    text(im,105,148,"策略 / 对照",18,INK,True)
    for x,n in zip(centers,SCENES):
        text(im,x,148,n,19,INK,True,"mm")
    text(im,1310,148,"配对片数",17,INK,True,"mm")
    text(im,1450,148,"配对色偏均值",17,INK,True,"mm")
    for i,(topic,a,b,title) in enumerate(LEVELS):
        y=182+76*i
        if not i or topic!=LEVELS[i-1][0]:
            draw.line((28,y-5,w-26,y-5),fill="#b6c7d4",width=1)
        text(im,28,y+32,topic,16,MUTED)
        text(im,105,y+32,title,17,INK,True)
        for x,n in zip(centers,SCENES):
            p=cells[n,a,b]
            v=float(p["B_change"])
            valid=p["usable"]=="True"
            fg=(GREEN if v<0 else PINK) if valid else MUTED
            bg=(TINT if v<0 else "#f9e3dc") if valid else GRAY
            draw.rounded_rectangle((x-82,y,x+82,y+66),radius=7,fill=bg)
            text(im,x,y+20,f"B  {v:+.2%}",18,fg,True,"mm")
            foot=f"G  {float(p['net_ratio'])-1:+.2%}" if p["status"]!="ineffective" else "增红未达标"
            text(im,x,y+46,foot,15,fg,False,"mm")
        z=summary[a+"_vs_"+b]
        text(im,1310,y+34,z["usable"]+" / 5",18,INK,True,"mm")
        delta=z["B_mean"]
        if delta:
            t=float(delta)
            text(im,1450,y+34,f"{t:+.2%}",19,GREEN if t<0 else PINK,True,"mm")
        else: text(im,1450,y+34,"—",20,MUTED,False,"mm")
    text(im,28,1126,"配对要求双方相对源片增红为正、净增红 ≥ 0.05、净增红相对差 ≤ 5%，且白车重建背景 PSNR 达到 15 dB。",17,MUTED)
    text(im,28,1160,"绿色为配对后车外色偏降低，红色为升高。每行配对样本可能不同，均值只概括该行有效片源。",17,MUTED)
    im.save(VIS/"contrasts.png")


def trajectories():
    im=header(1580,1150,"R7    |    17 帧净增红曲线",
        "每帧扣除该帧白车重建的增红，横轴为第 1 至 17 帧。同一行共用纵轴，便于比较同片不同策略。")
    draw=ImageDraw.Draw(im)
    bank={}
    for r in rows(REPORT/"frames.csv",reference="white"):
        bank.setdefault((r["scene"],r["arm"]),[]).append(float(r["red_gain"]))
    for j,(title,lines) in enumerate(LINES):
        left=206+454*j
        text(im,left+202,139,title,19,INK,True,"mm")
        x=left
        for _,name,c in lines:
            draw.line((x,177,x+18,177),fill=c,width=4)
            text(im,x+24,177,name,15,c)
            x+=68+9*len(name)
    for i,n in enumerate(SCENES):
        y=214+i*182
        values=[val for _,lines in LINES for k,_,_ in lines for val in bank[n,k]]
        low,high=min(values),max(values)
        pad=max(.004,(high-low)*.08)
        low-=pad
        high+=pad
        text(im,22,y+69,n,18,INK,True)
        for j,(_,lines) in enumerate(LINES):
            left=206+454*j
            right=left+412
            to_y=lambda v:y+139-139*(v-low)/(high-low)
            draw.rectangle((left,y,right,y+139),fill="white",outline=LINE)
            for tick in (low,(low+high)/2,high):
                draw.line((left,to_y(tick),right,to_y(tick)),fill=LINE)
                if j==0: text(im,left-10,to_y(tick),f"{tick:.3f}",14,MUTED,False,"rm")
            for epoch in (1,9,17):
                text(im,left+(epoch-1)*412/16,y+155,str(epoch),14,MUTED,False,"mm")
            for key,_,c in reversed(lines):
                pts=[(left+t*412/16,to_y(v)) for t,v in enumerate(bank[n,key])]
                draw.line(pts,fill=c,width=3)
    text(im,22,1130,"判定生效时还需检查相对源片增红。帧与帧之间的变化不能视为独立重复实验。",16,MUTED)
    im.save(VIS/"trajectories.png")


if __name__=="__main__":
    VIS.mkdir(exist_ok=True)
    matched()
    trajectories()
