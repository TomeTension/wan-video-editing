"""Compare the four RGB arrays and display the local / decoded metrics on separate scales."""
import argparse
from pathlib import Path
import sys

from PIL import Image, ImageDraw
HERE=Path(__file__).resolve().parent
POC=HERE.parent
sys.path[:0]=[str(POC),str(POC/"round2")]
from panels import sheets
from figures import label,INK,MUTED
from measure import read_csv,load

TEAL="#067769"
BLUE="#225889"
RUST="#A24016"
LIGHT="#E6EEF2"
ARMS=["FreeSliders 基线","只降低强度","只旋转方向","联合校正"]


def render(root):
    meta=load(root/"ab.json")
    result=load(root/"contrasts.json")
    rows=[r for r in read_csv(root/"videos.csv") if r["reference"]=="source"]
    prec=read_csv(root/"precision.csv")
    k=meta["event_step"]
    detail=f"种子 {meta['seed']}     ·     η = {meta['eta']:g}     ·     其余步骤均采用 FreeSliders     ·     指标相对输入视频计算"
    entries=[]
    for title,row in zip(ARMS,rows,strict=True):
        m=row["method"]
        name=f"{m}   {title}     × {float(row['scale']):.4f}    {float(row['angle_deg']):.2f}°"
        metrics=f"车内增红  {float(row['red_gain']):.5f}       背景绝对色偏  {float(row['bg_red_abs']):.5f}"
        entries.append((POC/"round2/data/A/T2.npy" if m=="A0" else root/(m+".npy"),name,metrics))
    sheets(root/"compare",f"白车变红   /   只改变第 {k} 步的注入",detail,entries,2)

    img=Image.new("RGB",(1240,746),"#F2F6F8")
    draw=ImageDraw.Draw(img)
    def txt(x,y,s,fs=18,color=INK,bold=False,align="lm"):
        label(img,x,y,s,fs,color,bold,align)
    def tile(x,y,w,h):
        draw.rounded_rectangle((x,y,x+w,y+h),radius=14,fill="white",outline="#DDE7EC")
    txt(34,45,f"第 {k} 步联合校正   /   局部响应与最终视频",31,INK,True)
    txt(1205,45,f"Wan2.1-VACE   ·   seed {meta['seed']}   ·   η = {meta['eta']:g}",18,MUTED,False,"rm")
    tile(30,90,582,340)
    tile(630,90,580,340)
    txt(55,127,"固定同一候选，改变局部推理精度",22,INK,True)
    txt(55,162,"割线拟合误差，按各组 FS 响应范数归一化",17,MUTED)
    threshold=10.
    for i,(row,title) in enumerate(zip(prec,["BF16 原流程","舍入输入 + FP32","全精度输入 + FP32"])):
        y=213+62*i
        txt(55,y,title,17)
        x=222
        v=100*float(row["fit"])
        color=RUST if v>threshold else TEAL
        draw.rectangle((x,y-9,x+270,y+9),fill=LIGHT)
        draw.rectangle((x,y-9,x+v*270/30,y+9),fill=color)
        txt(587,y,f"{v:.3f}%",18,color,True,"rm")
    for y in range(188,359,8):
        draw.line((312,y,312,y+4),fill="#455F77",width=2)
    txt(55,390,"虚线为原拟合误差上限 10%。三组使用同一套模型权重。",16,MUTED)
    txt(655,127,"A3 与 A0 相比，背景变化有多大",22,INK,True)
    txt(655,162,"各指标均为相对变化，负值表示下降",17,MUTED)
    changes=[("下一步等响应背景平方能量",float(prec[0]["matched_bg_pct"])),
             ("成片背景绝对色偏  ·  相对输入",result["source"]["bg_red_abs"]["A3_vs_A0_pct"]),
             ("成片背景色偏平方均值  ·  相对输入",result["source"]["bg_red_sq"]["A3_vs_A0_pct"]),
             ("成片背景绝对色偏  ·  相对白车重建",result["white"]["bg_red_abs"]["A3_vs_A0_pct"])]
    for i,(title,value) in enumerate(changes):
        y=209+46*i
        col=TEAL if value<0 else RUST
        txt(655,y,title,17)
        txt(1180,y,f"{value:+.3f}%",20,col,True,"rm")
        if i<3:
            draw.line((655,y+23,1180,y+23),fill=LIGHT)
    txt(655,390,"局部量在潜空间计算，成片量在解码后的像素上计算。",16,MUTED)
    tile(30,450,1180,270)
    txt(55,484,"成片相对原视频的指标",22,INK,True)
    txt(1180,484,"17 帧   /   A0 为对照组",16,MUTED,False,"rm")
    cols=[55,420,626,814,989,1177]
    for j,(x,title) in enumerate(zip(cols,[f"第 {k} 步处理","车内增红量 ↑","背景绝对色偏 ↓","背景 MAE ↓","背景 PSNR ↑","背景 SSIM ↑"])):
        txt(x,527,title,17,MUTED,False,"rm" if j else "lm")
    draw.line((55,545,1180,545),fill=LIGHT,width=2)
    for i,(row,name) in enumerate(zip(rows,ARMS)):
        y=569+39*i
        vals=[row["method"]+"    "+name]+[f"{float(row[key]):.{n}f}" for key,n in
             zip(["red_gain","bg_red_abs","bg_mae","bg_psnr","bg_ssim"],[6,6,6,3,6])]
        for j,(x,s) in enumerate(zip(cols,vals)):
            txt(x,y,s,18,BLUE if i==3 else INK,i in (0,3),"rm" if j else "lm")
    img.save(root/"summary.png")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--run",type=Path,default=HERE/"data")
    render(cli.parse_args().run)
