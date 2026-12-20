"""Create a compact R5 results sheet from measured values."""
import argparse
from pathlib import Path
import sys

from PIL import Image,ImageDraw
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from figures import label, INK, MUTED
from measure import read_csv,load

BLUE="#275789"
TEAL="#007366"
RUST="#AD4817"
EDGE="#DCE5EB"
BG="#F3F7F8"


def render(root):
    rows=read_csv(root/"comparisons.csv")
    methods=read_csv(root/"estimators.csv")
    precision=read_csv(root/"r4_precision.csv")
    report=load(root/"summary.json")
    image=Image.new("RGB",(1320,865),BG)
    pen=ImageDraw.Draw(image)
    def text(x,y,s,size=18,color=INK,bold=False,anchor="lm"):
        label(image,x,y,s,size,color,bold,anchor)
    def frame(x,y,x2,y2):
        pen.rounded_rectangle((x,y,x2,y2),14,fill="#ffffff",outline=EDGE)
    text(36,43,"BF16 镜像探测   /   输入更对称，输出误差仍高",33,INK,True)
    text(1284,44,"R5    ·    Wan2.1-VACE   /   seed 42",18,MUTED,False,"rm")
    frame(30,91,601,414)
    frame(620,91,1290,414)
    text(55,129,"输入中点缺陷",23,INK,True)
    text(55,164,"相对实际 BF16 位移，越低越好",17,MUTED)
    for x,s in zip((95,216,355,506),("步号","Ray","Grid","相对降幅")):
        text(x,212,s,17,MUTED,True,"mm")
    for n,r in enumerate(rows):
        y=258+50*n
        pen.line((54,y-24,575,y-24),fill=EDGE)
        for x,s in zip((95,216,355,506),(r["step"],f"{float(r['ray_mid']):.5f}",
                             f"{float(r['grid_mid']):.5f}",f"{float(r['input_drop_pct']):.2f}%")):
            text(x,y,s,20,TEAL if x>=355 else INK,x>=355,"mm")
    text(645,129,"候选响应的总拟合误差",23,INK,True)
    text(645,164,"同一状态、同一候选，采纳上限为 10%",17,MUTED)
    for x,s in zip((683,810,968,1118,1232),("步号","Original","Ray","Grid","采纳门槛")):
        text(x,212,s,17,MUTED,True,"mm")
    for n,r in enumerate(rows):
        y=258+50*n
        pen.line((645,y-24,1264,y-24),fill=EDGE)
        text(683,y,r["step"],20,INK,False,"mm")
        for x,k in zip((810,968,1118),("old_fit_pct","ray_fit_pct","grid_fit_pct")):
            text(x,y,f"{float(r[k]):.3f}%",19,BLUE if k=="grid_fit_pct" else INK,k=="grid_fit_pct","mm")
        text(1232,y,"超限" if float(r["grid_fit_pct"])>10 else "通过",18,RUST,True,"mm")
    frame(30,435,1290,761)
    text(55,473,"第 4 步的实际校正量能否预测准确",23,INK,True)
    text(1264,474,"下方两行为 R4 固定候选复算，未新增前向",16,MUTED,False,"rm")
    for x,s in zip((55,644,850,1050,1224),("估计器与计算条件","增量误差 < 0.5","增量余弦 > 0.9","度量比 0.8–1.2","四项目标")):
        text(x,517,s,17,MUTED,True,"lm" if x==55 else "mm")
    comparison=[(r["method"]+"   /   BF16",r) for r in methods if r["step"]=="4" and r["method"]!="Zero"]
    comparison.extend([("Original   /   输入舍入 BF16，网络 FP32",precision[1]),
                       ("Original   /   原始 FP32 输入，网络 FP32",precision[2])])
    for n,(name,row) in enumerate(comparison):
        y=557+n*43
        pen.line((55,y-20,1264,y-20),fill=EDGE)
        c=TEAL if row["meets_all"]=="True" else BLUE if n==2 else INK
        text(55,y,name,18,c,n in (2,4))
        for x,k in zip((644,850,1050),("motion_error","motion_cos","metric_ratio")):
            text(x,y,f"{float(row[k]):.4f}",19,c,n in (2,4),"mm")
        text(1224,y,row["targets_met"]+" / 4",18,c,True,"mm")
    text(35,803,f"正式采样   /   采纳 {report['accepted']} 次，{report['nfe']} 次模型前向。与 FS 对比，变化像素共 {report['changed_pixels']} 个。",20,INK,True)
    text(35,840,"四项目标包括总拟合误差、增量误差、增量余弦和度量比。每种精度用各自的真实响应作参照。",16,MUTED)
    image.save(root/"summary.png")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--run",type=Path,default=HERE/"data")
    render(cli.parse_args().run)
