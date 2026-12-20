"""Data figures and side-by-side video for the local PoC. PIL renders numeric maps."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

from measure import HERE, MAIN, METHODS, read_csv, evaluation_mask, load
from video_io import write_video

FONTS = Path("C:/Windows/Fonts")
INK = "#112738"
MUTED = "#53687a"
PAPER = "#f5f7fa"
BLUE = "#18648f"
ORANGE = "#ae4a12"
HEAT = ["#101328","#203465","#245c87","#118d98","#3ab79b","#9bd575","#eedd57","#fff4b5"]
DELTA = ["#7f2704","#d86327","#f9b877","#fffaf1","#98c9dc","#3682ad","#164778"]


def label(canvas, x, y, s, size=19, color=INK, bold=False, align="la"):
    font = ImageFont.truetype(str(FONTS/("msyhbd.ttc" if bold else "msyh.ttc")), size)
    ImageDraw.Draw(canvas).text((x, y), str(s), font=font, fill=color, anchor=align)


def colors(values, palette):
    palette = np.array([list(bytes.fromhex(c[1:])) for c in palette])
    return np.stack([np.interp(np.clip(values, 0, 1), np.linspace(0,1,len(palette)), c)
                     for c in palette.T], axis=-1).round().astype("uint8")


def gradient(canvas, x, y, w, palette):
    canvas.paste(Image.fromarray(colors(np.tile(np.linspace(0,1,w), (12,1)), palette)), (x, y))


def heatmap(root, tau, subset=MAIN, tag="energy"):
    rows = read_csv(root/"directions.csv")
    w, h, left, gap = 338, 193, 128, 20
    tall = h + 52
    W = left + 3*(w+gap)+12
    sheet = Image.new("RGB",(W, 178+len(subset)*tall+50), PAPER)
    label(sheet,28,18,"白车变红  /  语义方向能量",30,bold=True)
    label(sheet,W-30,29,f"Wan2.1 VACE    ·    τ = {tau:.2f}    ·    等范数",18,MUTED,align="ra")
    label(sheet,28,70,"虚线为汽车评估轮廓。每行前两图共用色标，差值图以零为中心。",18,MUTED)
    label(sheet,28,118,"去噪进度",18,bold=True)
    for j,t in enumerate(["FreeSliders", "OT-Sliders", "差值    FS − OT"]):
        x = left + j*(w+gap)
        label(sheet,x,112,t,20,bold=True)
        if j<2:
            label(sheet,x,146,"低",14,MUTED)
            gradient(sheet,x+25,151,w-50,HEAT)
            label(sheet,x+w,146,"高",14,MUTED,align="ra")
        else:
            label(sheet,x,146,"OT 更强",14,ORANGE)
            gradient(sheet,x+65,151,w-130,DELTA)
            label(sheet,x+w,146,"FS 更强",14,BLUE,align="ra")
    fg = evaluation_mask()[8]
    outline = fg ^ ndi.binary_erosion(fg)
    grid = np.indices(fg.shape)
    outline &= ((grid[1]+grid[0]*.65)%10)<5
    for k, i in enumerate(subset):
        y = 178 + k*tall
        item = {r["method"]:r for r in rows if int(r["step"])==i and float(r["tau"])==tau}
        with np.load(root/"maps"/f"step{i:02}_tau{round(tau*100):02}.npz") as bank:
            fs, ot = [(np.mean(bank[m]**2, axis=0))**.5 for m in ["FS","OT"]]
        gain = np.quantile(np.stack([fs, ot]), .995)
        diff = fs-ot
        scale = np.quantile(abs(diff), .995)
        label(sheet,28,y+54,f"{i*5}%",25,bold=True)
        label(sheet,28,y+94,f"步骤 {i}",16,MUTED)
        label(sheet,28,y+124,"σ %.3f"%float(item["OT"]["sigma"]),15,MUTED)
        for j, m in enumerate(("FS","OT","diff")):
            x = left + j*(w+gap)
            f = [fs/gain,ot/gain,.5+.5*diff/max(scale,1.e-12)][j]
            a = np.array(Image.fromarray(f.astype(np.float32)).resize((448,256), Image.Resampling.BILINEAR))
            pixels = colors(a, HEAT if j<2 else DELTA)
            pixels[outline] = [246,252,252] if j<2 else [44,57,70]
            sheet.paste(Image.fromarray(pixels).resize((w,h), Image.Resampling.LANCZOS), (x, y))
            if j<2:
                label(sheet,x,y+h+7, "背景能量  %.2f%%"%(100*float(item[m]["ler"])),17,bold=True)
                label(sheet,x+w,y+h+8,"上限 %.3f"%gain,15,MUTED,align="ra")
            else:
                d = 100*(float(item["OT"]["ler"])-float(item["FS"]["ler"]))
                label(sheet,x,y+h+7,f"背景占比 {d:+.2f} 个百分点",17,bold=True)
                label(sheet,x+w,y+h+8,"±%.3f"%scale,15,MUTED,align="ra")
    label(sheet,28,sheet.height-41,"能量取通道 L2 范数在 5 个潜帧上的均方根。色标截至各行第 99.5 百分位，统计使用未截断值。",16,MUTED)
    sheet.save(root/f"{tag}_{round(tau*100):02}.png")


def panels(root):
    setting = load(root/"setup.json")
    cond = "宽松矩形" if isinstance(setting["mask"],list) else ("全画面边缘" if "control" in setting else "全画面 RGB")
    methods = ["source","base",*METHODS]
    names = ["输入  ·  白车", "中性输出  ·  无滑块", "A   FreeSliders", "B   Random Average",
             "C   Langevin Average", "D   OT-Sliders"]
    if setting.get("anchor"):
        names[1:3] = ["白车提示词  ·  无滑块","A   FS  /  等价于直接红车提示词"]
        cond = "白车基准、全程滑块"
    banks = [np.load(HERE/"input/car.npy")] + [np.load(root/f"{n}.npy") for n in methods[1:]]
    frames = []
    for i in range(17):
        sheet = Image.new("RGB",(1392,668),"#101d2b")
        for j,name in enumerate(names):
            x, y = 16+(j%3)*456, 8+(j//3)*306
            label(sheet,x,y+4,name,20,"#f5fafc",True)
            sheet.paste(Image.fromarray(banks[j][i]), (x,y+39))
        label(sheet,16,627,"同一输入与噪声    ·    %s    ·    η = %.1f    ·    τ = %.2f    ·    未贴回原背景"%(cond,setting.get("eta",1.),load(root/"geometry.json")["selected_tau"]),
              17,"#d1e1ec")
        label(sheet,1374,627,f"{i+1:02d} / 17",17,"#d1e1ec",align="ra")
        frames.append(sheet)
    frames[8].save(root/"comparison.png")
    write_video(root/"comparison.mp4",frames,12)
    mask = evaluation_mask()
    tiles = []
    for i in (0,8,16):
        marked = banks[0][i].copy()
        marked[mask[i] ^ ndi.binary_erosion(mask[i], iterations=2)] = [247,113,33]
        tiles.append(marked)
    Image.fromarray(np.hstack(tiles)).save(root/"roi.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, default=HERE/"run")
    opts = p.parse_args()
    for tau in (.01,.03,.05):
        if (opts.run/"maps"/f"step04_tau{round(tau*100):02}.npz").exists():
            heatmap(opts.run, tau)
        if (opts.run/"maps"/f"step05_tau{round(tau*100):02}.npz").exists():
            heatmap(opts.run, tau, (5,10,15), "energy_minimal")
    if (opts.run/"OT.json").exists():
        panels(opts.run)
