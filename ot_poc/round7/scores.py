"""Render all endpoint values and directly paired changes from the frozen CSVs."""
from evidence import EVIDENCE, REPORT, R7, SCENES, rows
from report import OLD, NEW, PAIRS


def table(head, body, left=1):
    def line(cells):
        return "| " + " | ".join(cells) + " |"
    lines=[line(head),line(["---"]*left+["---:"]*(len(head)-left))]
    for r in body:
        assert len(r)==len(head)
        lines.append(line(r))
    return "\n".join(lines)


def fmt(val,spec=".5f"):
    return format(float(val),spec) if val not in ("",None) else "—"


def summaries():
    index={(r["reference"],r["contrast"]):r for r in rows(EVIDENCE/"contrasts.csv")}
    main,quality=[],[]
    for a,b in PAIRS:
        key=a+"_vs_"+b
        s,w=index["source",key],index["white",key]
        assert s["scenes"]==w["scenes"]
        label=f"{a} / {b}"
        main.append([label,s["scenes"].replace(" ","、") or "—",s["usable"]+" / 5",
                     s["B_down"] if int(s["usable"]) else "—",fmt(s["B_mean"],"+.2%"),
                     fmt(w["B_mean"],"+.2%"),fmt(s["B_all"],"+.2%"),s["ineffective"],s["mismatch"]])
        quality.append([label,s["usable"],*[fmt(s[k],f) for k,f in [
            ("dR","+.6f"),("dB","+.6f"),("dB2","+.6f"),("dMAE","+.6f"),
            ("dPSNR","+.3f"),("dSSIM","+.5f"),("dFlicker","+.6f"),("dHigh","+.3%")]]])
    return [
        "## 直接配对",
        "右侧是分母。先按两侧的净增红和相对源片增红筛选，再看强度匹配及白车重建。"
        "两列配对色偏与下降数只统计合格片源，下降数相对源片。全五片一列含未达标与失配结果。"
        "百分比按片源等权平均。每个对照的筛选明细见[全部 210 行记录](results/report/pairs.csv)。",
        table(["策略 / 对照","合格片源","配对","下降数","配对 B 源片","配对 B 对 W0","全五片 B 源片","未达标","失配"],main,2),
        "## 直接配对的其他变化",
        "相对源片，按上述合格片源等权平均。每列均为策略减对照。Δ高红是车内高红比例相减，以百分比显示。"
        "B² 列计算红度差的均方，Δ闪烁用每帧相对源片的车内增红序列。若同一策略的配对集合改变，均值不可直接相减。",
        table(["策略 / 对照","片数","ΔR","ΔB","ΔB²","ΔMAE","ΔPSNR","ΔSSIM","Δ闪烁","Δ高红"],quality)]


def all_scores():
    scores={(r["scene"],r["reference"],r["arm"]):r for r in rows(REPORT/"videos.csv")}
    detail=["## 五片全部成片",
        "每片有 5 组复用结果和 9 组新增结果。星号表示净增红或源片增红未达标。W0 为重建参照。"
        "B(W0) 采用同噪声白车重建，其他背景指标及闪烁均相对源片。完整双参照见[成片原表](results/report/videos.csv)。"]
    for s in SCENES:
        body=[]
        for k in OLD+NEW:
            u,v=scores[s,"source",k],scores[s,"white",k]
            failed=" ＊" if k!="W0" and u["success"]!="True" else ""
            body.append([k+failed,fmt(u["red_gain"]),fmt(u["net"]),fmt(u["bg_red_abs"]),fmt(v["bg_red_abs"]),
                fmt(u["bg_red_sq"],".6f"),fmt(u["bg_mae"]),fmt(u["bg_psnr"],".3f"),
                fmt(u["bg_ssim"]),fmt(u["flicker"],".6f"),fmt(u["high_red_fraction"],".3%"),u["standalone_nfe"]])
        detail += ["### "+s,table(["组别","R","G","B","B(W0)","B²","MAE","PSNR","SSIM","闪烁","高红比例","独立前向"],body)]
    return detail


def render():
    return "\n\n".join(["# R7　成片分数与配对明细",
        "[回到实验报告](README.md)　·　[同步播放](review.html)　·　[源表和双参照统计](evidence/contrasts.csv)",
        *summaries(),*all_scores()])+"\n"


if __name__=="__main__":
    (R7/"scores.md").write_text(render(),encoding="utf8",newline="\n")
    print("Rendered paired contrasts and all 70 clips.")
