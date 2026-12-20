"""Offline evaluation of local Wan edits. All measurements use decoded video, no generation."""
import argparse
from contextlib import closing
import csv
import json
import math
import os
from pathlib import Path

import imageio_ffmpeg as ffmpeg
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from video_io import read_video, make_masks

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "evaluation"
CLIP = ROOT / "models" / "CLIP-ViT-B-32-laion2B-s34B-b79K"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def decode(path, size, count, fps):
    with closing(ffmpeg.read_frames(str(path))) as frames:
        meta = next(frames)
        if meta["size"] != size or abs(meta["fps"] - fps) > .01:
            raise ValueError(f"{path} 视频尺寸或帧率与记录不符")
        images = [Image.frombytes("RGB", size, data) for data in frames]
    if len(images) != count:
        raise ValueError(f"{path} 帧数与记录不符")
    return images


def background(x, y, bg):
    # Strictly exclude windows touching the edit or the border from the SSIM average.
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    valid = ndi.minimum_filter(bg, size=11, mode="constant", cval=False)
    err = (x - y)[bg]
    n = int(valid.sum())
    if not n:
        return err.size, np.abs(err).sum(), (err**2).sum(), n, 0.
    luma = [.2126, .7152, .0722]
    a, b = x @ luma, y @ luma
    def smooth(z):
        return ndi.gaussian_filter(z, sigma=1.5, radius=5)
    u, v = smooth(a), smooth(b)
    va, vb = smooth(a*a) - u*u, smooth(b*b) - v*v
    cov = smooth(a*b) - u*v
    c1, c2 = (.01*255)**2, (.03*255)**2
    score = (2*u*v+c1)*(2*cov+c2) / ((u*u+v*v+c1)*(va+vb+c2))
    return err.size, np.abs(err).sum(), (err**2).sum(), n, score[valid].sum()


def bg_scores(stats):
    count, sae, sse, windows, similarity = stats
    return dict(bg_mae=sae/count if count else None,
                bg_psnr_db=(10*math.log10(255**2*count/sse) if sse else math.inf) if count else None,
                bg_ssim_y=similarity/windows if windows else None)


def crop(image, mask):
    bounds = mask.getbbox()
    if not bounds:
        raise ValueError("评测需要每一帧都有非空的目标区域")
    x1, y1, x2, y2 = bounds
    side = math.ceil(1.2 * max(x2-x1, y2-y1))
    x, y = (x1+x2-side)//2, (y1+y2-side)//2
    return image.crop((x, y, x+side, y+side))


class Embeddings:
    def __init__(self):
        import torch
        from transformers import CLIPImageProcessor, CLIPTokenizerFast, CLIPModel
        torch.set_num_threads(min(4, torch.get_num_threads()))
        self.torch = torch
        self.model = CLIPModel.from_pretrained(CLIP, local_files_only=True, use_safetensors=True).cpu().eval()
        self.images = CLIPImageProcessor.from_pretrained(CLIP, local_files_only=True)
        self.tokenize = CLIPTokenizerFast.from_pretrained(CLIP, local_files_only=True)

    def features(self, frames, masks, labels):
        with self.torch.inference_mode():
            text = self.tokenize(labels, padding=True, return_tensors="pt")
            targets = self.model.get_text_features(**text)
            features = []
            for i in range(0, len(frames), 8):
                crops = [crop(f, m) for f, m in zip(frames[i:i+8], masks[i:i+8], strict=True)]
                pixels = self.images(images=crops, return_tensors="pt").pixel_values
                features.append(self.model.get_image_features(pixel_values=pixels))
            norm = self.torch.nn.functional.normalize
            emb = norm(self.torch.cat(features)).numpy()
            similarity = emb @ norm(targets).numpy().T
            adjacent = (emb[1:]*emb[:-1]).sum(axis=1)
            return similarity, adjacent


def demo_x(frame, source):
    # Only for the known blue-ball scene. No edit mask or target coordinates are used.
    r, g, b = np.asarray(frame, dtype=np.int16).transpose(2, 0, 1)
    pixels = ((b-r > 60) & (b-g > 30)) if source else ((r-g > 65) & (r-b > 90))
    components, n = ndi.label(pixels)
    if not n:
        return np.nan
    areas = np.bincount(components.ravel())[1:]
    if areas.max() < .01*pixels.size:
        return np.nan
    return np.nonzero(components == areas.argmax()+1)[1].mean()


def evaluate(case, model):
    path = ROOT / case["run"]
    run = json.loads((path / "run.json").read_bytes())
    count, fps, start = run["frames"], run["fps"], run["start"]
    size = tuple(run["size"])
    source = read_video(ROOT / run["input"], count, fps, run["long_edge"], start=start)
    if len(source) != count or source[0].size != size or count < 2:
        raise ValueError(f"{path} 无法重建输入片段，请检查原文件")
    mask_path = ROOT / run["mask"] if run.get("mask") else None
    masks = make_masks(source, run.get("box"), mask_path, fps, start)
    labels = [case["target"], *case["alternatives"]]
    if len(set(labels)) != len(labels) or len(labels) < 2:
        raise ValueError("请提供目标描述及至少一个不同的干扰描述")
    rows, details = [], []
    for kind in ("input", "raw", "edited"):
        frames = source if kind == "input" else decode(path / (kind+".mp4"), size, count, fps)
        sims, adj = model.features(frames, masks, labels)
        if kind == "input":
            baseline = sims[:, 0].copy()
        margins = sims[:, 0] - sims[:, 1:].max(axis=1)
        dx = np.full(count, np.nan)
        if case.get("demo_color_tracking"):
            x = np.array([demo_x(im, kind=="input") for im in frames])
            if kind == "input":
                source_dx = x - x[0]
            dx = x - x[0] - source_dx
        totals = np.zeros(5)
        for i, (a, b, mask) in enumerate(zip(source, frames, masks, strict=True)):
            stats = background(a, b, np.asarray(mask) < 128)
            totals += stats
            details.append(dict(case=case["name"], video=kind, frame=i,
                                target_cos=sims[i, 0], target_gain=sims[i, 0]-baseline[i],
                                best_label=labels[sims[i].argmax()], margin=margins[i],
                                prev_cos=adj[i-1] if i else None,
                                dx_error_px=dx[i] if np.isfinite(dx[i]) else None, **bg_scores(stats)))
        row = dict(case=case["name"], video=kind, frames=count, seed=run["seed"],
                   target_cos=sims[:, 0].mean(), target_gain=(sims[:, 0]-baseline).mean(),
                   top1_frames=int((margins > 0).sum()), margin=margins.mean(),
                   roi_adj_cos=adj.mean(), min_adj_cos=adj.min(),
                   dx_rmse_px=np.sqrt(np.mean(dx**2)) if np.isfinite(dx).all() else None,
                   **bg_scores(totals), run_s=run.get("seconds") if kind=="raw" else None,
                   peak_mib=run.get("peak_allocated_mib") if kind=="raw" else None)
        rows.append(row)
        print(case["name"], kind, "cos", round(float(row["target_cos"]), 5),
              "top1", row["top1_frames"], "/", count, flush=True)
    return rows, details


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, default=OUT / "cases.json")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    cases = json.loads(args.cases.read_text(encoding="utf-8-sig"))
    if not cases or len({item["name"] for item in cases}) != len(cases):
        parser.error("请提供非空且名称不重复的测试集")
    model = Embeddings()
    rows, details = [], []
    for case in cases:
        scores, per_frame = evaluate(case, model)
        rows.extend(scores)
        details.extend(per_frame)
    save(args.out / "summary.csv", rows)
    save(args.out / "frames.csv", details)


if __name__ == "__main__":
    main()
