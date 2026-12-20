"""Offline R7 RGB evaluation. Run from the project root with --out <R7 output>.

Only the R6 scorer and arrays on disk are used. Cases missing an optional arm
remain in the comparison tables. Paired differences are arm minus control.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np


POC = Path(__file__).resolve().parent.parent
OLD = ("W0", "T2", "mask", "stop", "fixed")
NEW = ("scalar", "frame", "shift_frame", "fixed4", "late_red", "late_red_mask", "red", "red_mask", "timing_swap")
PAIRS = (
    ("mask", "frame"), ("mask", "shift_frame"), ("frame", "scalar"),
    ("mask", "fixed4"), ("mask", "timing_swap"), ("mask", "T2"), ("mask", "scalar"), ("mask", "stop"),
    ("stop", "T2"), ("fixed4", "T2"), ("frame", "shift_frame"), ("scalar","T2"),
    ("stop","fixed"), ("fixed4","fixed"), ("fixed","T2"),
    ("late_red", "T2"), ("late_red_mask", "mask"), ("late_red_mask", "late_red"),
    ("red", "T2"), ("red_mask", "red"), ("red_mask", "mask"),
)
METRICS = ("red_gain", "bg_red_abs", "bg_red_sq", "bg_mae", "bg_psnr", "bg_ssim", "flicker")
REFS = ("source", "white")
HASHES = ("protocol", "source", "noise", "control")


def require(valid, message):
    if not valid:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def finite(x):
    if x is None or x == "":
        return None
    return float(x) if math.isfinite(float(x)) else None


def delta(a, b):
    return a - b if a is not None and b is not None else None


def mean(values):
    present = [v for v in values if v is not None]
    return sum(present) / len(present) if present else None


def load_score(poc):
    # R6 analyze.py uses sibling absolute imports, including archive.py.
    r6 = poc / "round6"
    sys.path[:0] = list(map(str, (r6, poc, poc.parent)))
    spec = importlib.util.spec_from_file_location("_r7_r6_analyze", r6 / "analyze.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.score


def high_red(rgb, roi):
    """Per-voxel fraction within the ROI. Test exact integer thresholds."""
    r, g, b = rgb[roi].astype(np.int16).T
    return float(np.mean((r > 0.92 * 255) & (2*r - g - b > 255)))


def read_arm(src, trace, directory, name):
    path = directory / (name + ".npy")
    if name in OLD:
        if name in ("stop","fixed") and name not in trace["arms"] and not path.exists():
            return None
        meta = trace["arms"][name]
        nfe = meta["standalone"]
    else:
        sidecar = path.with_suffix(".json")
        if not sidecar.exists() and not path.exists():
            return None
        require(path.is_file() and sidecar.is_file(), f"Incomplete arm: {path}")
        meta = read(sidecar)
        for key in HASHES:
            require(meta[key] == trace[key], f"{sidecar}: R6 {key} mismatch")
        nfe = meta.get("standalone",meta["nfe"])
    rgb = np.load(path, allow_pickle=False)
    require(rgb.shape == src.shape and rgb.dtype == np.uint8, f"Unexpected RGB layout: {path}")
    require(sha(rgb.tobytes()) == meta["rgb"], f"RGB hash mismatch: {path}")
    require(isinstance(nfe, (int, float)) and nfe >= 0 and int(nfe) == nfe, f"Invalid NFE: {path}")
    return rgb, int(nfe), meta["rgb"]


def evaluate(scene, r6, out, protocol_sha, rule, score):
    root = r6 / "validation" / scene
    cache = root / "arms"
    trace = read(cache / "trace.json")
    src = np.load(root / "src.npy", allow_pickle=False)
    region = np.load(root / "roi.npy", allow_pickle=False)
    require(trace["protocol"] == protocol_sha, f"{scene}: protocol mismatch")
    require(trace["source"] == sha(src.tobytes()), f"{scene}: source mismatch")
    require(src.ndim == 4 and src.shape[-1] == 3 and src.dtype == np.uint8, f"{scene}: invalid source")
    require(region.shape == src.shape[:-1] and np.isin(region, [0, 1, 255]).all(), f"{scene}: invalid ROI")
    roi = region.astype(bool, copy=False)
    require(roi.any() and not roi.all(), f"{scene}: empty foreground or background")
    headers = dict(scene=scene, roi_fraction=float(roi.mean()), roi_sha=sha((root / "roi.npy").read_bytes()),
                   **{k: trace[k] for k in HASHES})
    bank = {}
    frames = []
    for arm in OLD + NEW:
        loaded = read_arm(src, trace, cache if arm in OLD else out / scene, arm)
        if loaded is None:
            continue
        clip, nfe, digest = loaded
        if arm == "W0":
            white = clip
        high = high_red(clip, roi)
        for ref, base in (("source", src), ("white", white)):
            stats, series = score(base, clip, roi)
            metrics = {k: finite(stats[k]) for k in METRICS}
            require(metrics["red_gain"] is not None and metrics["bg_red_abs"] is not None,
                    f"{scene}/{arm}: invalid red gain or background color")
            require(len(series) == len(src), f"{scene}/{arm}: wrong frame count")
            bank[ref, arm] = dict(**headers, reference=ref, arm=arm, standalone_nfe=nfe, rgb=digest,
                                  high_red_fraction=high, **metrics)
            frames.extend(dict(scene=scene, reference=ref, arm=arm, frame=i, red_gain=finite(g))
                          for i, g in enumerate(series))

    w0 = bank["source", "W0"]
    psnr = w0["bg_psnr"]
    if psnr is None:
        require(np.array_equal(src[~roi], white[~roi]), f"{scene}: W0 PSNR unavailable")
    weak = psnr is not None and psnr < rule["weak_source_reconstruction_dB"]
    for row in bank.values():
        source = bank["source", row["arm"]]
        net = source["red_gain"] - w0["red_gain"]
        row.update(net=net, success=net >= rule["minimum_net_gain"] and source["red_gain"] > 0,
                   weak_reconstruction=weak)
    return bank, frames, weak


def compare(scene, ref, arm, ctrl, bank, weak, tol):
    a, b = bank.get((ref, arm)), bank.get((ref, ctrl))
    present = a is not None and b is not None
    eligible = present and a["success"] and b["success"]
    ratio = a["net"] / b["net"] if present and b["success"] and b["net"] > 0 else None
    matched = eligible and ratio is not None and abs(ratio - 1) <= tol + 1e-12
    usable = matched and not weak
    if not present:
        status = "missing"
    elif not eligible:
        status = "ineffective"
    elif not matched:
        status = "gain_mismatch"
    elif weak:
        status = "weak_reconstruction"
    else:
        status = "usable"
    row = dict(scene=scene, reference=ref, contrast=f"{arm}_vs_{ctrl}", arm=arm, control_arm=ctrl,
               present=present, arm_success=a and a["success"], control_success=b and b["success"],
               arm_net=a and a["net"], control_net=b and b["net"], net_ratio=ratio,
               match=matched, weak_reconstruction=weak, usable=usable, status=status)
    for metric in (*METRICS, "high_red_fraction"):
        row["delta_" + metric] = delta(a[metric], b[metric]) if present else None
    row["B_change"] = a["bg_red_abs"]/b["bg_red_abs"]-1 if present and b["bg_red_abs"] > 0 else None
    return row


def interaction(scene, ref, plain, pairs):
    """Compute differences of raw differences even when matching fails."""
    gated = plain + "_mask"
    bright, red = pairs["mask", "T2"], pairs[gated, plain]
    four_edges = (bright, red, pairs[plain, "T2"], pairs[gated, "mask"])
    row = dict(scene=scene, reference=ref, contrast=plain,
               present=bright["present"] and red["present"],
               both_gate_pairs_usable=bright["usable"] and red["usable"],
               all_four_pairs_usable=all(r["usable"] for r in four_edges))
    for key, label in (("red_gain", "R"), ("bg_red_abs", "B")):
        a, b = bright["delta_"+key], red["delta_"+key]
        row.update({label+"_bright_gate_effect":a, label+"_red_gate_effect":b,
                    label+"_interaction":delta(a,b)})
    return row


def pair_summary(rows):
    present = [r for r in rows if r["present"]]
    usable = [r for r in rows if r["usable"]]
    return dict(scenes=len(rows), present=len(present), matched=sum(r["match"] for r in rows),
                usable=len(usable), usable_scenes=[r["scene"] for r in usable],
                n_rel_B=sum(r["B_change"] is not None for r in usable),
                B_down=sum(r["delta_bg_red_abs"] < 0 for r in usable),
                B_change_mean=mean(r["B_change"] for r in usable),
                B_change_all_present_mean=mean(r["B_change"] for r in present),
                **{k+"_mean":mean(r[k] for r in usable) for k in rows[0] if k.startswith("delta_")})


def decomposition(scene, ref, pairs):
    """Exact endpoint telescoping on the same clip. Differences are descriptive if unmatched."""
    chain = [pairs[p] for p in (("scalar","T2"), ("frame","scalar"), ("mask","frame"))]
    whole = pairs["mask","T2"]
    gate, stop = pairs["mask","fixed4"], pairs["stop","fixed"]
    early = pairs["stop","T2"]
    row = dict(scene=scene,reference=ref,chain_present=all(p["present"] for p in chain),
               chain_usable=all(p["usable"] for p in chain+[whole]),
               timing_pairs_usable=gate["usable"] and stop["usable"],
               stop_net_over_T2_net=early["net_ratio"],stop_success=early["arm_success"])
    for key, label in (("red_gain","R"), ("bg_red_abs","B")):
        field="delta_"+key
        row[label+"_total"]=whole[field]
        for part, pair in zip(("scale","between_frames","within_frame"),chain):
            row[label+"_"+part]=pair[field]
        if row["chain_present"]:
            require(abs(sum(pair[field] for pair in chain)-whole[field])<1.e-10,"Unclosed endpoint decomposition")
        row[label+"_timing_gate"]=gate[field]
        row[label+"_timing_stop"]=stop[field]
        row[label+"_timing_interaction"]=delta(gate[field],stop[field])
    return row


def report(poc, out, scenes=None):
    poc, out = Path(poc).resolve(), Path(out).resolve()
    r6 = poc / "round6"
    target = (out / "report").resolve()
    require(out.is_dir() and not target.is_relative_to(r6), "Use an existing R7 output outside round6.")
    protocol = r6 / "protocol.json"
    rule, protocol_sha = read(protocol), sha(protocol.read_bytes())
    scenes = list(rule["inputs"] if scenes is None else scenes)
    require(scenes and len(scenes) == len(set(scenes)) and set(scenes) <= set(rule["inputs"]),
            "Need distinct scenes from round6/protocol.json")
    tol = rule["match_tolerance_net"]
    score = load_score(poc)
    videos, comparisons, effects, frames, parts = [], [], [], [], []
    missing, weak_scenes = {}, []
    for scene in scenes:
        bank, series, weak = evaluate(scene, r6, out, protocol_sha, rule, score)
        videos.extend(bank.values())
        frames.extend(series)
        missing[scene] = [a for a in ("stop", "fixed", *NEW) if ("source", a) not in bank]
        if weak:
            weak_scenes.append(scene)
        for ref in REFS:
            pairs = {(a,b): compare(scene,ref,a,b,bank,weak,tol) for a,b in PAIRS}
            comparisons.extend(pairs.values())
            effects.extend(interaction(scene,ref,k,pairs) for k in ("late_red", "red"))
            parts.append(decomposition(scene,ref,pairs))

    summary = dict(scenes=scenes, protocol=protocol_sha, missing=missing, weak_scenes=weak_scenes,
                   report_nfe=0, denominator="control_arm net gain", B_change_unit="fraction",
                   interaction_formula="(mask - T2) - (plain_mask - plain)",
                   **{k:rule[k] for k in ("match_tolerance_net","minimum_net_gain","weak_source_reconstruction_dB")})
    summary["arms"] = {k:dict(available=len(rs), success=sum(r["success"] for r in rs))
                       for k in OLD+NEW if (rs := [r for r in videos if r["reference"]=="source" and r["arm"]==k])}
    for ref in REFS:
        summary[ref] = {f"{a}_vs_{b}":pair_summary([r for r in comparisons if
                        r["reference"]==ref and r["arm"]==a and r["control_arm"]==b]) for a,b in PAIRS}
    target.mkdir(exist_ok=True)
    for name, rows in (("videos",videos),("pairs",comparisons),("interactions",effects),("frames",frames),
                       ("decomposition",parts)):
        write_csv(target / (name+".csv"), rows)
    (target / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False),
                                         encoding="utf-8")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--poc", type=Path, default=POC)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scenes", nargs="+")
    opt = p.parse_args()
    sys.dont_write_bytecode = True
    summary = report(opt.poc, opt.out, opt.scenes)
    print("Saved", opt.out / "report")
    for name, row in summary["source"].items():
        if row["present"]:
            print(name, "usable", row["usable"], "/", row["present"], "mean B change", row["B_change_mean"])
