"""Refresh the marked result tables and local reading copy of EXPERIMENTS.md.

No inference, model downloads, or modifications to historical reports. Only uses
the Python standard library. HTML rendering uses PowerShell 7's Markdown engine.
"""
import argparse
import base64
import csv
import hashlib
import html
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote

HERE = Path(__file__).resolve().parent
BOOK = HERE / "EXPERIMENTS.md"
PAGE = HERE / "EXPERIMENTS.html"
TEMPLATE = HERE / "book_template.html"


def read(name):
    return (HERE / name).read_text(encoding="utf-8-sig")


def data(name):
    return json.loads(read(name))


def rows(name, **conditions):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as f:
        return [r for r in csv.DictReader(f) if all(r[k] == v for k, v in conditions.items())]


def one(records, **conditions):
    found = [r for r in records if all(r[k] == v for k, v in conditions.items())]
    if len(found) != 1:
        raise ValueError(f"Expected one match for {conditions}, got {len(found)}")
    return found[0]


def table(columns, body, left=1):
    def line(cells):
        if len(cells) != len(columns):
            raise ValueError(f"Unexpected row in {columns}")
        return "| " + " | ".join(str(c) for c in cells) + " |"
    return "\n".join([line(columns), line(["---"]*left + ["---:"]*(len(columns)-left)),
                      *(line(r) for r in body)])


def values(r, *fields):
    return [format(float(r[key]), fmt) for key, fmt in fields]


def tables():
    out = {}
    main = rows("round2/data/C/videos.csv")
    joint = rows("joint/videos.csv", reference="source")
    final = rows("round4/data/videos.csv", reference="source")
    cases = [("R2 · FS / T2", one(main, id="42_0_FS")),
             ("R2 · 随机平均", one(main, id="42_42000_Random")),
             ("R2 · 仅 Jacobian", one(main, id="42_0_Jacobian")),
             ("R2 · 随机平均 + J", one(main, id="42_42000_RandomJ")),
             ("R2 · FullOT", one(main, id="42_42000_FullOT")),
             ("R3 · Joint", one(joint, method="Joint"))]
    for m, label in [("A1","只降强度"), ("A2","只转方向"), ("A3","联合校正")]:
        cases.append((f"R4 · {m} {label}", one(final, method=m)))
    cases.append(("R5 · Grid", one(rows("round5/data/videos.csv",reference="source"),method="Grid")))
    r6 = rows("round6/data/videos.csv",reference="source")
    for arm,label in [("reverse","第 4 步反向"),("mask","对齐门控")]:
        cases.append(("R6 · "+label,one(r6,arm=arm)))
    fields = [("red_gain",".6f"), ("bg_red_abs",".6f"), ("color_leak",".6f"),
              ("bg_psnr",".3f"), ("bg_ssim",".6f"), ("flicker",".6f")]
    out["comparison"] = table(
        ["实验与方法", "车内增红 ↑", "车外绝对色偏 ↓", "泄漏比 ↓", "PSNR ↑", "SSIM ↑", "闪烁 ↓"],
        [[label, *values(r,*fields)] for label,r in cases])

    first, strong = (rows(f"{folder}/videos.csv", reference="source") for folder in ("run","anchor"))
    directions = rows("run/direction_means.csv", tau="0.03")
    out["first"] = table(
        ["方法", "中性轨迹 LER", "原设置增红", "强编辑增红", "强编辑泄漏比", "强编辑闪烁"],
        [[m, *values(one(directions,method=m),("ler",".4%")),
          *values(one(first,method=m),("red_gain","+.6f")),
          *values(one(strong,method=m),("red_gain","+.6f"),("color_leak",".6f"),("flicker",".6f"))]
         for m in ("FS","Random","Langevin","OT")])

    windows = rows("round2/data/A/videos.csv")
    out["windows"] = table(
        ["R2 组别","基础条件","η","注入步号","增红量","相对基础","PSNR / dB"],
        [[r["id"], {"neutral":"普通汽车","white":"白车"}[r["base"]], f"{float(r['eta']):g}",
          f"{r['first']}–{r['last']}", *values(r,("red_gain","+.5f"),("gain_vs_base","+.5f"),("bg_psnr",".3f"))]
         for r in windows if r["id"].startswith(("A","T"))],left=2)
    tracks = [("R2 中性 · 42", rows("round2/data/B/vectors.csv",arm="B0"),"ler"),
              ("R2 中性 · 43", rows("round2/data/control43/early.csv"),"ler"),
              ("R3 白车全程编辑 · 42", rows("joint/trajectory.csv"),"raw_ler")]
    out["trajectories"] = table(["轨迹及初始种子",*[f"第 {i} 步" for i in range(5)]],
        [[name,*[f"{float(one(track,step=str(i))[key]):.2%}" for i in range(5)]] for name,track,key in tracks])

    means = rows("round2/data/B/means.csv", offset="mean")
    grid = data("round2/data/B/design.json")["grid"]
    grid["D03"] = [0.03,0.03,0.03]
    out["components"] = table(
        ["R2 组别","τn / τd / τj","平均 LER","相对 FS Δ百分点","与 FS 余弦"],
        [[name, " / ".join(f"{t:g}" for t in params),
          *values(one(means,arm=name),("ler",".3%"),("rel_fs_pp","+.3f"),("cos_fs",".5f"))]
         for name,params in grid.items()],left=2)
    pairs = rows("round2/data/C/pairs.csv", reference="FS",test="FullOT")
    out["pairs"] = table(
        ["初始 / 扰动偏移","增红 Δ%","车外绝对色偏 Δ%","泄漏比 Δ%","PSNR ΔdB","闪烁 Δ%"],
        [[r["initial"]+" / "+r["xi"], *values(r,("gain_change_pct","+.2f"),("abs_bg_change_pct","+.2f"),
          ("leak_change_pct","+.2f"),("psnr_delta_db","+.3f"),("flicker_change_pct","+.2f"))] for r in pairs])

    audit = rows("round4/data/audit.csv")
    out["candidates"] = table(
        ["步","方向 LER 降幅","响应 LER 降幅","拟合误差","等响应代价降幅","等响应车外能量 Δ%","首个拒绝原因"],
        [[r["step"], *values(r,("direction_drop_pp","+.3f"),("response_drop_pp","+.3f"),("fit_error",".3%"),
          ("offline_local_gain","+.3%")),
          *values(one(audit,step=r["step"]),("matched_bg_energy_change_pct","+.3f")),
          {"nonlinear_preview":"拟合误差","response_drift":"投影偏移"}.get(r["first_rejection"],r["first_rejection"])]
         for r in rows("joint/candidates.csv")])

    out["precision"] = table(
        ["组别","径向","旋转","交互","总拟合误差","等响应代价降幅 %","等响应车外能量 Δ%","门槛复核"],
        [[r["phase"], *values(r,("radial",".3%"),("angular",".3%"),("interaction",".3%"),("fit",".3%"),
          ("matched_gain_pct",".3f"),("matched_bg_pct","+.3f")), "通过" if r["passes_fixed_gate"]=="True" else "拒绝"]
         for r in rows("round4/data/precision.csv")])
    delta = data("round4/data/contrasts.json")
    out["references"] = table(
        ["R4 A3 相对 A0","增红","车外绝对色偏","车外色偏平方均值","背景 MAE","色偏降低帧数"],
        [[name, *[f"{delta[key][metric]['A3_vs_A0_pct']:+.3f}%" for metric in
                  ("red_gain","bg_red_abs","bg_red_sq","bg_mae")],
          f"{delta[key]['frames_with_lower_bg_abs']['A3']} / 17"]
         for key,name in [("source","以原片为参照"),("white","以白车重建为参照")]])
    out["secants"] = table(
        ["候选步","Ray 输入缺陷","Grid 输入缺陷","Original 误差","Ray 误差","Grid 误差","Grid 相对 Ray 降幅"],
        [[r["step"],*values(r,("ray_mid",".5f"),("grid_mid",".5f")),
          *[f"{float(r[key]):.3f}%" for key in ("old_fit_pct","ray_fit_pct","grid_fit_pct")],
          f"{float(r['grid_gain_ray_pp']):+.3f} 个百分点"] for r in rows("round5/data/comparisons.csv")])
    paths = [(r["method"]+" / BF16",r) for r in rows("round5/data/estimators.csv",step="4")
             if r["method"]!="Zero"]
    paths.extend((f"Original / R4-{r['phase']}",r) for r in rows("round5/data/r4_precision.csv")
                 if r["phase"]!="C0")
    out["motion"] = table(
        ["第 4 步估计器与精度","总拟合误差","增量误差","增量余弦","度量比","达到目标数"],
        [[name,*values(r,("fit_error",".3%"),("motion_error",".4f"),("motion_cos",".4f"),
          ("metric_ratio",".4f")),r["targets_met"]+" / 4"] for name,r in paths])
    costs = rows("round6/data/manifest.csv")
    net = rows("round6/data/pairs.csv",reference="source",target="T2")
    arms = [("W0","00 · 白车重建"),("late","01 · 仅后段"),("early","10 · 仅前四步"),
            ("through4","10+ · 仅前五步"),("T2","11 · 全程 FS"),("half","后段减半"),
            ("scalar","等范数标量"),("shift","错位门控"),("mask","对齐门控"),
            ("e2.8375_l0","仅前四步 η = 2.8375")]
    out["r6windows"] = table(
        ["原片策略","增红","净增红保留","车外色偏","背景 MAE","PSNR","SSIM","闪烁","独立前向"],
        [[name,*values(one(r6,arm=k),("red_gain",".6f")),
          "0%" if k=="W0" else values(one(net,arm=k),("net_ratio",".2%"))[0],
          *values(one(r6,arm=k),("bg_red_abs",".6f"),("bg_mae",".6f"),*fields[3:]),
          one(costs,arm=k)["fixed_policy_calls"]] for k,name in arms])
    out["r6factor"] = table(
        ["η","早段单独","后段单独","已有早段再加后段","交互","仅早段保留率"],
        [[r["eta"],*values(r,("early_alone","+.6f"),("late_alone","+.6f"),("late_given_early","+.6f"),
          ("interaction","+.6f"),("retention",".2%"))]
         for r in rows("round6/data/factorial.csv",reference="source",metric="red_gain")])
    val = rows("round6/validation/pairs.csv",reference="source",arm="mask")
    out["r6val"] = table(
        ["片源","触发步","白车 PSNR","FS 净增红","固定前四步","触发停注","对齐门控","追加 2.8375","门控色偏 Δ","门控配对"],
        [[r["scene"],r["event"] or "无",*values(r,("W0_psnr",".2f"),("net_full",".4f"),("fixed_net",".4f"),
          ("stop_net",".4f"),("mask_net",".4f"),("transfer_net",".4f")),
          *values(one(val,scene=r["scene"]),("B_change","+.2%")),"是" if r["mask_match"]=="True" else "否"]
         for r in rows("round6/validation/sources.csv")])
    signals = rows("round7/evidence/events.csv")
    out["r7events"] = table(
        ["片源","触发步","车内能量保留","车外能量保留","车外 / 车内放大","帧间 Δ百分点","帧内 Δ百分点","去词车外 Δ%"],
        [[r["scene"], r["event"], *values(r,("fg_ratio",".2%"),("bg_ratio",".2%")),
          f"{float(r['odds_ratio']):.2f} 倍", *values(r,("frame_pp","+.3f"),("spatial_pp","+.3f")),
          f"{float(r['drop_bright_pct']):+.2f}%"] for r in signals])
    checks = [("mask_vs_frame","对齐 / 逐帧标量"),("mask_vs_shift_frame","对齐 / 逐帧错位"),
              ("frame_vs_scalar","逐帧标量 / 全局标量"),("scalar_vs_T2","全局标量 / 全程 FS"),
              ("mask_vs_T2","对齐 / 全程 FS（复用）"),("mask_vs_fixed4","触发 / 固定门控"),
              ("mask_vs_timing_swap","触发 / 置换切点"),
              ("late_red_vs_T2","后段去词 / 全程 FS"),("late_red_mask_vs_late_red","后段普通红，门控 / 不门控"),
              ("red_vs_T2","全程普通红 / 全程 FS"),("red_mask_vs_red","全程普通红，门控 / 不门控")]
    observed = rows("round7/evidence/contrasts.csv",reference="source")
    def display(row,field,fmt):
        return format(float(row[field]),fmt) if row[field] else "—"
    comparison = []
    for key,label in checks:
        r=one(observed,contrast=key)
        comparison.append([label,r["scenes"].replace(" ","、") or "—",r["usable"]+" / 5",
            r["B_down"] if int(r["usable"]) else "—",display(r,"B_mean","+.2%"),
            display(r,"B_all","+.2%"),display(r,"dPSNR","+.3f"),display(r,"dSSIM","+.5f")])
    out["r7pairs"] = table(
        ["策略 / 对照","合格片源","配对","色偏降低数","配对均值","五片均值","配对 ΔPSNR","配对 ΔSSIM"],
        comparison,left=2)
    words=rows("round7/results/report/interactions.csv",reference="source",contrast="late_red")
    out["r7words"] = table(
        ["片源","亮红门控 ΔB","后段普通红门控 ΔB","色偏交互","增红交互","两组门控配平","四条边配平"],
        [[r["scene"], *values(r,("B_bright_gate_effect","+.6f"),("B_red_gate_effect","+.6f"),
          ("B_interaction","+.6f"),("R_interaction","+.6f")),
          *["是" if r[k]=="True" else "否" for k in ("both_gate_pairs_usable","all_four_pairs_usable")]]
         for r in words])
    r8match = rows("round8/refine/selection.csv")
    r8cross = rows("round8/refine/interaction.csv",kind="primary",ref="source")
    disp8 = []
    for r in r8match:
        match = r["status"]=="matched"
        effect = one(r8cross,scene=r["scene"]) if match else None
        mult = " / ".join(format(float(r[k]),"g") for k in ("BU","BM","RU","RM")) if match else "—"
        disp8.append([r["scene"],format(float(r["target"]),".5f"),r["viable"],mult,
                      *([format(float(effect[k]),"+.2%") for k in ("DB","DR")] if match else ["—","—"]),
                      {"anchor_failed":"基线无效","no_tuple":"四组失配","matched":"四组配平"}[r["status"]]])
    out["r8match"]=table(["片源","目标增红","可行组数","BU / BM / RU / RM 倍率","亮红门控色偏","普通红门控色偏","状态"],disp8)
    return out


def check_history():
    setups = [data(d+"/setup.json") for d in ("run","round2/data","joint","round4/data",
                                             "round5/data","round5/data/live","round6/data","round7/results/wan_setup")]
    for k in ("model","source_sha256","noise_sha256","seed","width","height","frames","fps","prompts",
              "cfg","steps","sigmas","timesteps","mask","reference","scale"):
        if any(item[k] != setups[0][k] for item in setups[1:]):
            raise ValueError(f"Archived setups disagree on {k}")
    a = data("round4/data/ab.json")
    t2 = hashlib.sha256((HERE/"round2/data/A/T2.npy").read_bytes()).hexdigest()
    if t2 != a["baseline_sha256"] or t2 != hashlib.sha256((HERE/"joint/joint.npy").read_bytes()).hexdigest():
        raise ValueError("R2 / R3 / R4 no longer share the archived baseline")
    for name in ("round2/data/C/design.json","joint/calls.json","round4/data/ab.json"):
        if data(name)["astd"] is not False:
            raise ValueError(f"Unexpected ASTD setting in {name}")
    step = data("joint/adaptive.json")["steps"][a["event_step"]]
    if (a["w"],a["b"]) != (step["proposal_w"],step["proposal_b"]):
        raise ValueError("R4 coefficients differ from the R3 proposal")
    grid=data("round5/data/live/bf16_report.json")
    archive=data("round5/data/bf16_report.json")
    probe=grid["steps"][a["event_step"]]
    saved=one(archive["steps"],step=a["event_step"])
    if (archive["astd"] or grid["input"]!=archive["input"] or
        probe["fit_error"]!=saved["grid"]["fit_error"] or
        (a["w"],a["b"])!=(probe["proposal_w"],probe["proposal_b"]) or
        hashlib.sha256((HERE/"round5/data/live/grid.npy").read_bytes()).hexdigest()!=t2):
        raise ValueError("R5 historical candidate or baseline mismatch")
    prefix = data("round6/data/arms/prefix.json")
    if (prefix["astd"] or (prefix["w"],prefix["b"]) != (a["w"],a["b"]) or
        one(rows("round6/data/manifest.csv"),arm="T2")["sha256"] != t2 or
        [r["scene"] for r in rows("round6/validation/sources.csv")] != data("round6/protocol.json")["inputs"]):
        raise ValueError("R6 prefix, baseline or validation inputs changed")
    rec = data("round7/results/report/summary.json")
    protocol = data("round6/protocol.json")
    if (rec["scenes"]!=protocol["inputs"] or any(rec["missing"].values()) or
        rec["match_tolerance_net"]!=protocol["match_tolerance_net"] or
        rec["protocol"]!=hashlib.sha256((HERE/"round6/protocol.json").read_bytes()).hexdigest()):
        raise ValueError("R7 inputs, conditions or measurement coverage changed")
    observations=rows("round7/results/report/videos.csv",reference="source")
    for scene in rec["scenes"]:
        trace=data(f"round6/validation/{scene}/arms/trace.json")
        for arm in ("W0","T2","mask","fixed","stop"):
            if one(observations,scene=scene,arm=arm)["rgb"]!=trace["arms"][arm]["rgb"]:
                raise ValueError(f"R7 reused output changed for {scene}/{arm}")


def refresh(text, generated):
    for key, body in generated.items():
        begin, end = f"<!-- result:{key} -->", f"<!-- end:{key} -->"
        if text.count(begin)!=1 or text.count(end)!=1 or text.index(begin)>text.index(end):
            raise ValueError(f"Missing or repeated delimiters for {key}")
        text = text[:text.index(begin)+len(begin)] + "\n\n" + body + "\n\n" + text[text.index(end):]
    return text


def without_examples(text):
    return re.sub(r"^```.*?^```[ \t]*$", "", text, flags=re.S | re.M)


def check_links(text):
    text = without_examples(text)
    ids = re.findall(r'<a id="([^"]+)"></a>',text)
    if len(set(ids))!=len(ids):
        raise ValueError("Duplicate section anchor")
    links = set(re.findall(r'\]\(([^)\n]+)\)', text))
    for target in links:
        if target.startswith(("https://","http://")):
            continue
        path,_,section=target.partition("#")
        if path and path != PAGE.name and not (HERE/unquote(path)).exists():
            raise FileNotFoundError(target)
        if not path and section not in ids:
            raise ValueError(f"Unknown anchor {target}")
    for f in HERE.glob("round[0-9]*/README.md"):
        if f.relative_to(HERE).as_posix() not in links:
            print("New round report to review:",f)
    return len(links)


def reading_copy(markdown):
    # Use the bundled Markdig renderer in PowerShell 7. Read UTF-8 through stdin.
    command = ("[Console]::InputEncoding=[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false)\n"
               "$body=[Console]::In.ReadToEnd()\n"
               "[Console]::Write((ConvertFrom-Markdown -InputObject $body).Html)")
    output = subprocess.run(["pwsh","-NoProfile","-NonInteractive","-Command",command],
                            text=True,input=markdown,capture_output=True,encoding="utf-8",check=True)
    rendered = output.stdout
    nav=[]
    def heading(match):
        key,title=match.groups()
        nav.append(f'<a href="#{key}">{title}</a>')
        return f'<h2 id="{key}">{title}</h2>'
    rendered = re.sub(r'<p><a id="([\w-]+)"></a></p>\s*<h2[^>]*>(.*?)</h2>',heading,rendered)
    if not nav or len(nav)!=len(re.findall(r"^## ",without_examples(markdown),flags=re.M)):
        raise ValueError("Put an explicit anchor before each second-level heading")
    def image(match):
        src,alt=match.groups()
        path=(HERE/unquote(html.unescape(src))).resolve()
        if not path.is_relative_to(HERE) or path.suffix.lower() not in (".png",".jpg",".jpeg"):
            raise ValueError(f"Unsupported image {src}")
        mime = "png" if path.suffix.lower()==".png" else "jpeg"
        binary=base64.b64encode(path.read_bytes()).decode("ascii")
        return (f'<figure><img loading="lazy" src="data:image/{mime};base64,{binary}" alt="{alt}">'
                f'<figcaption>{alt}</figcaption></figure>')
    rendered = re.sub(r'<p><img src="([^"]+)" alt="([^"]*)" ?/></p>',image,rendered)
    rendered = rendered.replace("<table>",'<div class="grid" tabindex="0"><table>').replace("</table>","</table></div>")
    return read(TEMPLATE).replace("<!-- navigation -->","\n".join(nav)).replace("<!-- document -->",rendered)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    mode=cli.add_mutually_exclusive_group()
    mode.add_argument("--write",action="store_true",help="Refresh only marked tables and regenerate the HTML copy")
    mode.add_argument("--check",action="store_true",help="Check measurements, links and reading copy without changing files")
    args=cli.parse_args()
    check_history()
    original=read(BOOK)
    generated=tables()
    md=refresh(original,generated)
    links=check_links(md)
    if not args.write and original!=md:
        raise SystemExit("Results have changed. Review the source data, then use --write.")
    page=reading_copy(md)
    if args.write:
        if original!=md:
            BOOK.write_text(md,encoding="utf-8",newline="\n")
        PAGE.write_text(page,encoding="utf-8",newline="\n")
    elif not PAGE.exists() or read(PAGE)!=page:
        raise SystemExit("Reading copy is out of date. Run with --write.")
    print(f"OK: {len(generated)} measured tables, {links} distinct links, "
          f"{page.count('<figure>')} embedded figures, baseline and HTML verified.")


if __name__=="__main__":
    main()
