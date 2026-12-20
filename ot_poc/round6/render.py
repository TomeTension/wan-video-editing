"""Make comparisons from raw RGB and numeric measurements, without running Wan."""
import argparse
import sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from archive import HERE,POC,SOURCE,load,read_csv
from analyze import DATA,files
from figures import label,colors,gradient,HEAT,DELTA,INK,MUTED,PAPER,BLUE,ORANGE
from panels import sheets
from video_io import write_video
ROOT=HERE/"validation"
TEAL="#087967"
RED="#ab412e"


def videos():
    bank=files(DATA)
    table={r["arm"]:r for r in read_csv(DATA/"videos.csv") if r["reference"]=="source"}
    def arm(k,title):
        if k=="src": return SOURCE,title,"448 × 256     ·     17 帧     ·     编辑种子 42"
        r=table[k]
        return (bank[k],title,"增红 %.5f     车外色偏 %.5f     %.2f dB"%
            tuple(float(r[m]) for m in ("red_gain","bg_red_abs","bg_psnr")))
    for key,title,caption,items in [
        ("windows","R6   |   早段建立颜色，后段贡献取决于前四步",
         "白车基础，η = 2.8125，CFG 5，步号从 0 开始。增红、背景绝对色偏与背景 PSNR 均相对源片。",
         [("src","输入    合成白车"),("W0","00    全程白车"),("late","01    仅第 4–19 步"),
          ("early","10    仅第 0–3 步"),("through4","10+    仅第 0–4 步"),("T2","11    全程 FreeSliders")]),
        ("compare","R6   |   相近增红下，车身着色区域仍有差异",
         "原片探索，源片参照。早段系数 2.8375 由本片筛选。下排从第 4 步起使用不同空间权重，标量组略超出 5% 配对范围。",
         [("src","输入    合成白车"),("T2","基线    全程 FreeSliders"),("e2.8375_l0","仅前四步    η = 2.8375"),
          ("scalar","等范数标量"),("shift","水平错位半幅并匹配范数"),("mask","前两步证据对齐门控")]),
        ("reverse","R6   |   第 4 步正反向单次干预",
         "相同的前缀与调度历史。第 5 步起沿各自状态继续全程 FS。反向仅作诊断。",
         [("reverse","λ = −1    反向"),("T2","λ = 0    基线"),("A3","λ = +1    原候选")]),
        ("strong","R6   |   强编辑端点",
         "η = 5，激活步直接走红车 CFG。三组均为 40 次条件前向。",
         [("A4","01    仅后段"),("strong","10    仅前四步"),("A5","11    全程红车")])]:
        sheets(DATA/key,title,caption,[arm(*i) for i in items],3)


def summary():
    table={r["arm"]:r for r in read_csv(DATA/"videos.csv") if r["reference"]=="source"}
    meta={r["arm"]:r for r in read_csv(DATA/"manifest.csv")}
    t=lambda k,f:float(table[k][f])
    im=Image.new("RGB",(1440,854),PAPER)
    draw=ImageDraw.Draw(im)
    label(im,34,20,"R6     原片上，减小后段注入能否保护背景？",31,INK,True)
    label(im,35,75,"相同源片与噪声种子 42。以全程 FS 为参照，蓝色区间表示扣除白车重建后净增红的 ±5%。",19,MUTED)
    for j,(k,title) in enumerate([("T2","全程 FS"),("e2.8375_l0","仅前四步，η = 2.8375"),("mask","前两步证据门控")]):
        x=32+j*466
        im.paste(Image.fromarray(np.load(files(DATA)[k],mmap_mode="r")[8]),(x,117))
        label(im,x,382,title,20,INK,True)
        label(im,x+447,384,f"高红像素 {t(k,'red_pixels'):.1%}",17,MUTED,align="ra")
    label(im,34,443,"策略",18,MUTED,True)
    label(im,475,443,"净增红保留率",18,MUTED,True,"ma")
    label(im,756,443,"车外绝对色偏  ↓",18,MUTED,True,"ma")
    for x,s in [(991,"PSNR ↑"),(1122,"闪烁 ↓"),(1264,"条件前向"),(1398,"配对")]:
        label(im,x,443,s,18,MUTED,True,"ra")
    net=t("T2","red_gain")-t("W0","red_gain")
    p=lambda k:(t(k,"red_gain")-t("W0","red_gain"))/net
    xloc=lambda v:round(280+(v-.83)*860)
    draw.rectangle([xloc(.95),482,xloc(1.05),784],fill="#d9ebf5")
    draw.line((xloc(1.),482,xloc(1.),784),fill=BLUE,width=2)
    for i,(k,name) in enumerate([("T2","全程 FS"),("early","仅前四步，η = 2.8125"),("half","后段减半"),("scalar","等范数标量"),
                                  ("shift","错位门控"),("mask","对齐门控"),("e2.8375_l0","仅前四步，η = 2.8375")]):
        y=502+i*43
        c=TEAL if k in ("mask","e2.8375_l0") else BLUE if k=="T2" else INK
        label(im,34,y,name,18,c,True,"lm")
        x=xloc(p(k))
        draw.line([xloc(.83),y,x,y],fill=c,width=3)
        draw.ellipse((x-6,y-6,x+6,y+6),fill=c)
        label(im,574,y,f"{p(k):.2%}",18,c,True,"rm")
        b=t(k,"bg_red_abs")
        label(im,745,y,f"{b:.5f}",18,c,False,"rm")
        label(im,842,y,"基线" if not i else f"{b/t('T2','bg_red_abs')-1:+.1%}",17,c,False,"rm")
        for x,s in [(991,f"{t(k,'bg_psnr'):.2f}"),(1122,f"{t(k,'flicker'):.6f}"),(1264,meta[k]["fixed_policy_calls"]),
                    (1398,"基线" if not i else ("范围内" if abs(p(k)-1)<=.05 else "范围外"))]:
            label(im,x,y,s,18,c,False,"rm")
        draw.line([32,y+21,1407,y+21],fill="#d1dce3")
    label(im,34,805,"高红像素为车内红通道 > 0.92 且红色分量 > 0.5 的占比。前四步系数在此片上筛选，图中数值只反映本条轨迹。",17,MUTED)
    im.save(DATA/"summary.png")


def maps():
    im=Image.new("RGB",(1432,828),PAPER)
    label(im,28,17,"R6    两种背景参照下，绝对色偏与平方色偏的方向可以不同",28,INK,True)
    label(im,28,66,"R4 的 A3 减 A0，逐位置对车外时刻取平均。蓝色表示代价上升，橙色表示代价下降，纯白为无车外观测。",18,MUTED)
    with np.load(DATA/"spatial.npz") as z:
        for y,stat in [(145,"L1"),(488,"B2")]:
            arr=[z[ref+"_"+stat] for ref in ("source","white")]
            bound=np.percentile(np.abs(np.stack(arr)),99)
            for x,key,v in zip((29,496),("源片","白车重建"),arr):
                label(im,x,y-38,key+"   ·   "+("绝对色偏变化" if stat=="L1" else "平方色偏变化"),19,INK,True)
                pix=colors(.5+.5*v/bound,DELTA)
                pix[~z["ever_bg"]]=255
                im.paste(Image.fromarray(pix),(x,y))
            x=976
            label(im,x,y+26,"降幅",17,ORANGE)
            label(im,x+402,y+26,"升幅",17,BLUE,align="ra")
            gradient(im,x,y+63,402,DELTA)
            label(im,x,y+85,f"−{bound:.5f}",16,MUTED)
            label(im,x+202,y+85,"0",16,MUTED,align="ma")
            label(im,x+402,y+85,f"+{bound:.5f}",16,MUTED,align="ra")
            for j,row in enumerate(read_csv(DATA/"residuals.csv")):
                label(im,x,y+136+40*j,["源片均值差","白车均值差"][j],18,INK)
                label(im,x+400,y+136+40*j,f"{float(row['delta_'+stat]):+.8f}",19,INK,True,"ra")
    label(im,28,781,"每行共用色标，按空间图绝对值第 99 百分位截色。右侧均值差按所有车外像素和时刻加权。",17,MUTED)
    im.save(DATA/"residual_maps.png")


def holdout():
    protocol=load(HERE/"protocol.json")
    videos=read_csv(ROOT/"videos.csv")
    keys=[("src","输入"),("W0","白车重建"),("T2","全程 FS"),("fixed","固定前四步"),("stop","触发即停"),("transfer","追加前四步 2.8375"),("mask","对齐门控")]
    im=Image.new("RGB",(1964,1132),PAPER)
    label(im,21,15,"跨片源复核    |    输出是否仍对应源片中的车辆？",29,INK,True)
    label(im,21,66,"相同编辑种子 42。各列下方为原车位置相对白车重建的净增红，W0 列为相对源片的背景 PSNR。位置改变时，净增红可能来自其他物体。",18,MUTED)
    for j,(_,title) in enumerate(keys):
        label(im,20+278*j,112,title,19,INK,True)
    movies=[im.copy() for _ in range(17)]
    for i,name in enumerate(protocol["inputs"]):
        y=155+i*190
        folder=ROOT/name
        rows={r["arm"]:r for r in videos if r["scene"]==name and r["reference"]=="source"}
        entries=[]
        for j,(k,title) in enumerate(keys):
            x=20+278*j
            path=folder/"src.npy" if j==0 else folder/"arms"/(k+".npy")
            rgb=Image.fromarray(np.load(path,mmap_mode="r")[8]).resize((266,152),Image.Resampling.LANCZOS)
            im.paste(rgb,(x,y))
            if j==0: desc=name
            elif j==1: desc="PSNR  %.2f dB"%float(rows["W0"]["bg_psnr"])
            else: desc="净增红  %+.4f"%(float(rows[k]["red_gain"])-float(rows["W0"]["red_gain"]))
            label(im,x,y+155,desc,16,MUTED)
            bank=np.load(path,mmap_mode="r")
            for l,frame in enumerate(movies):
                frame.paste(Image.fromarray(bank[l]).resize((266,152),Image.Resampling.LANCZOS),(x,y))
                label(frame,x,y+155,desc,16,MUTED)
            entries.append((path,title,desc))
        event=rows["T2"]["event"] or "无"
        sheets(folder/"compare","独立片源    |    "+name,
               "编辑种子 42     ·     首次触发步 "+event+"     ·     模型只接收完整源片和文本条件。轮廓只用于评估。",
               entries[:3]+[entries[6]]+entries[3:6]+[(entries[2][0],"全程 FS（重复参照）",entries[2][2])],4)
    im.save(ROOT/"comparison.png")
    write_video(ROOT/"comparison.mp4",movies,12)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--validation",action="store_true")
    if p.parse_args().validation: holdout()
    else: videos(); summary(); maps()
