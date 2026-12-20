"""Side-by-side decoder outputs and maps from the measured energy arrays."""
import argparse
from pathlib import Path
import sys
import numpy as np
from PIL import Image,ImageDraw
from scipy import ndimage as ndi

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from figures import label, colors, gradient, HEAT, INK, MUTED, PAPER
from measure import evaluation_mask, read_csv, load
from video_io import write_video
from analyze_videos import sources

WHITE="#fafcfe"
DARK="#0e2031"
MID="#bad2e6"
MINT="#7ae1c2"


def sheets(out,header,caption,entries,cols,movie=True):
    rows=len(entries)//cols
    assert len(entries)==rows*cols
    banks=[np.load(file,mmap_mode="r") for file,_,_ in entries]
    w,h=cols*464+16,rows*332+98
    frames=[]
    for i in range(17) if movie else [8]:
        img=Image.new("RGB",(w,h),DARK)
        label(img,16,11,header,25,WHITE,True)
        label(img,w-17,16,f"{i+1:02d} / 17",17,MID,align="ra")
        label(img,16,51,caption,16,MID)
        for j,((_,name,detail),bank) in enumerate(zip(entries,banks)):
            x,y=16+(j%cols)*464,86+(j//cols)*332
            ImageDraw.Draw(img).rounded_rectangle((x,y,x+447,y+317),radius=6,fill="#183346")
            label(img,x+9,y+3,name,18,WHITE,True)
            img.paste(Image.fromarray(bank[i]),(x,y+31))
            label(img,x+9,y+290,detail,16,MINT)
        frames.append(img)
        if i==8:
            img.save(out.with_suffix(".png"))
    if movie:
        write_video(out.with_suffix(".mp4"),frames,12)


def a_plot(folder):
    a=folder/"A"
    rows={r["id"]:r for r in read_csv(a/"videos.csv")}
    files={name:path.with_suffix(".npy") for name,path,_ in sources(folder)}
    def window(key):
        row=rows[key]
        return (files[key],f"{key}    注入位置 {row['first']}–{row['last']}",
                "增红量  %+.4f     背景 PSNR  %.2f dB"%(float(row["red_gain"]),float(row["bg_psnr"])))
    sheets(a/"windows","A   早期与晚期注入对颜色的影响",
           "基础提示词为白车，η = 5，种子 42。上排在第 16 步结束，右列从第 0 步开始。",[
               window(k) for k in ("A2","A3","A4","A5")],2)
    entries=[(ROOT.parent/"input/car.npy","输入   ·   合成白车","原始 RGB 视频")]
    for key in ("W0","A7","A6","T2","T1","A8","A5"):
        if key not in rows:
            continue
        r=rows[key]
        entries.append((files[key],f"{key}     η = {float(r['eta']):g}",
                    "增红量  %+.4f     端点间相对位置  %.1f%%"%(float(r["red_gain"]),float(r["range_fraction"])*100)))
    if len(entries)==8:
        sheets(a/"levels","A   白车与红车之间的条件速度插值",
               "全程注入。端点间相对位置按照实际增红量计算，白车为 0%，红车为 100%。",entries,4,False)


def c_plot(folder):
    c=folder/"C"
    rows=read_csv(c/"videos.csv")
    cfg=load(c/"design.json")
    for seed,offset in cfg["pairs"]:
        data={r["method"]:r for r in rows if int(r["initial"])==seed and int(r["xi"]) in (0,offset)}
        entries=[(ROOT.parent/"input/car.npy","输入   ·   合成白车","所有指标均相对源视频计算")]
        for k,title in zip(cfg["arms"],["FS","随机平均","仅 Jacobian","随机平均 + Jacobian","完整 OT"]):
            r=data[k]
            entries.append((c/(r["id"]+".npy"),title,"增红 %+.4f    泄漏 %.4f    PSNR %.2f dB"%
                           (float(r["red_gain"]),float(r["color_leak"]),float(r["bg_psnr"]))))
        sheets(c/f"compare_{seed}_{offset}","C   五种方法的中等强度对照",
               f"η = {cfg['eta']:g}     ·     初始种子 {seed}     ·     邻域种子 {offset} + i     ·     τ = 0.03     ·     等范数，未合成背景",
               entries,3)
    extra=folder/"control43"
    if (extra/"vs_source.csv").exists():
        table={r["id"]:r for r in rows+read_csv(extra/"vs_source.csv")}
        entries=[(ROOT.parent/"input/car.npy","输入   ·   合成白车","源视频使用种子 42 合成")]
        for key,file,desc in (("white_43",extra/"white.npy","仅用白车提示词，无滑块"),
                               ("43_0_FS",c/"43_0_FS.npy","FS"),("43_42000_FullOT",c/"43_42000_FullOT.npy","完整 OT")):
            r=table[key]
            entries.append((file,desc,"增红量  %+.4f     背景 PSNR  %.2f dB"%(float(r["red_gain"]),float(r["bg_psnr"]))))
        sheets(extra/"compare","C   更换初始噪声对背景的影响",
               "三种输出使用相同的初始种子 43 与全画面 RGB 控制。指标相对于左上角输入计算。",entries,2)


def b_plot(folder):
    b=folder/"B"
    frame=evaluation_mask()[8]
    y,x=np.indices(frame.shape)
    edge=(frame^ndi.binary_erosion(frame)) & ((x+y*.6)%10<5)
    w,h=312,178
    img=Image.new("RGB",(1460,932),PAPER)
    label(img,25,16,"B   早期去噪的方向能量落在哪里",29,INK,True)
    label(img,25,63,"中性轨迹，种子 42。虚线为汽车轮廓。百分数为各方法的背景能量占比，越低越集中。",18,MUTED)
    gradient(img,1125,42,242,HEAT)
    label(img,1115,35,"低",17,MUTED,align="ra")
    label(img,1378,35,"高",17,MUTED)
    label(img,20,180,"FS",23,INK,True)
    label(img,20,225,"基线",17,MUTED)
    label(img,20,425,"仅 J",23,INK,True)
    label(img,20,470,"τj = 0.10",17,MUTED)
    label(img,20,675,"完整 OT",20,INK,True)
    label(img,20,720,"τ = 0.03",17,MUTED)
    results=read_csv(b/"vectors.csv")
    for col,i in enumerate((0,1,2,3)):
        bank=np.load(b/f"s{i:02}_42000.npz")
        s=load(b/f"s{i:02}_42000.json")["sigma"]
        ref=bank["B0"].astype(float)
        variables=[ref,ref+.1*s*s*bank["JS0"],bank["C03"].astype(float)+.03*s*s*bank["JS03"]]
        maps=[]
        for d in variables:
            v=d*(np.sum(ref*ref)/np.sum(d*d))**.5
            maps.append(np.mean((v*v).sum(axis=0),axis=0)**.5)
        high=np.quantile(maps,.995)
        left=124+col*333
        label(img,left,112,f"第 {i} 步",20,INK,True)
        label(img,left+w,114,f"σ = {s:.4f}",17,MUTED,align="ra")
        for row,(v,key) in enumerate(zip(maps,("B0","B4","D03"))):
            top=152+row*243
            values=np.array(Image.fromarray((v/high).astype(np.float32)).resize((448,256),Image.Resampling.BILINEAR))
            rgb=colors(values,HEAT)
            rgb[edge]=[252,252,252]
            img.paste(Image.fromarray(rgb).resize((w,h),Image.Resampling.LANCZOS),(left,top))
            r=next(r for r in results if int(r["step"])==i and r["arm"]==key)
            label(img,left,top+h+6,"背景  %.2f%%"%(100*float(r["ler"])),18,INK,True)
            label(img,left+w,top+h+9,"上限 %.3f"%high,15,MUTED,align="ra")
    label(img,25,886,"同列共享色标，按第 99.5 百分位截断。能量取各通道 L2 范数在五个潜帧上的均方根。统计使用完整数值。",17,MUTED)
    img.save(b/"early.png")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=ROOT/"data")
    p.add_argument("stages",nargs="*",default=["A","B","C"])
    a=p.parse_args()
    for stage in a.stages:
        {"A":a_plot,"B":b_plot,"C":c_plot}[stage](a.out)
