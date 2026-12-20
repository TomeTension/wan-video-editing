"""Measure native latent energy and uncomposited 8-bit decoder output before MP4 compression."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from evaluate_edits import background, bg_scores

MAIN = (4, 7, 10, 13, 16)
METHODS = ("FS", "Random", "Langevin", "OT")


def save_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


# Pixel coordinates on the input only. Interpolate front/rear positions from three keyframes.
OUTLINE = [(103,171),(106,136),(110,126),(130,114),(182,109),(205,89),(234,70),
           (267,60),(325,58),(346,61),(376,105),(425,105),(432,117),(441,159),
           (441,171),(423,175),(349,176),(205,177),(124,176)]


def evaluation_mask():
    masks = []
    for j in range(17):
        left, right = (np.interp(j, [0, 8, 16], v) for v in ([103,101,99],[441,438,437]))
        def shift(x):
            return round(left + (right-left)*(x-103)/338)
        mask = Image.new("L", (448, 256), 0)
        draw = ImageDraw.Draw(mask)
        draw.polygon([(shift(x), y) for x, y in OUTLINE], fill=255)
        for x0, y0, x1, y1 in [(127,134,204,203),(351,134,428,202)]:
            draw.ellipse((shift(x0), y0, shift(x1), y1), fill=255)
        masks.append(np.asarray(mask) > 0)
    return np.stack(masks)


def reduce_mask(mask):
    # Wan latent temporal grid is 1+4*4. Sample the causal anchor frame of each cell.
    return mask[::4].reshape(5, 32, 8, 56, 8).mean((2,4)) >= .5


def leakage(E, fg):
    squared = np.square(E.astype(np.float64))
    assert E.shape == fg.shape
    return float(squared[~fg].sum() / squared.sum())


def directions(root, mask):
    main_rows, combined = [], []
    src = read_csv(root/"directions_raw.csv")
    fg = reduce_mask(mask)
    # Sensitivity to the evaluation boundary, independent of the generator.
    dil = ndi.maximum_filter(fg, size=(1, 3, 3))
    ero = ndi.minimum_filter(fg, size=(1, 3, 3))
    for row in src:
        i, tau, method = int(row["step"]), float(row["tau"]), row["method"]
        with np.load(root/"maps"/f"step{i:02}_tau{round(tau*100):02}.npz") as bank:
            e = bank[method]
            base, cur, previous = [leakage(bank[k], fg) for k in ("FS", method, "Langevin")]
            row.update(ler=cur, target_energy=1.-cur, fs_ler=base,
                       rel_improvement=(base-cur)/base, ler_minus_langevin=cur-previous,
                       ler_dilate=leakage(e, dil), ler_erode=leakage(e, ero))
        combined.append(row)
        if i in MAIN and method == "OT":
            main_rows.append(row)
    save_csv(root/"directions.csv", combined)
    if len(main_rows) == 15:
        save_csv(root/"geometry_15.csv", main_rows)
    else:
        save_csv(root/"geometry_fixed.csv", main_rows)
    agg = []
    for tau in (.01,.03,.05):
        for method in METHODS:
            rows = [r for r in combined if float(r["tau"]) == tau and
                    r["method"] == method and int(r["step"]) in MAIN]
            if len(rows) != 5:
                continue
            stats = dict(tau=tau, method=method, wins=sum(r["ler"] < r["fs_ler"] for r in rows))
            for col in ("cosine", "corr_ratio", "norm_ratio", "ler", "target_energy",
                        "rel_improvement", "ler_minus_langevin", "temporal_tv", "temporal_cos",
                        "cosine_to_langevin", "curvature_ratio", "curvature_matched",
                        "ler_dilate", "ler_erode"):
                nums = [float(v[col]) for v in rows if v[col] != ""]
                stats[col] = float(np.mean(nums)) if nums else ""
            agg.append(stats)
    if agg:
        save_csv(root/"direction_means.csv", agg)
        print("tau method cosine LER rel_change count_lower")
        for r in agg:
            print(r["tau"], r["method"], *(round(r[k], 6) for k in ("cosine","ler","rel_improvement")),r["wins"])


def red(x):
    return x[...,0] - .5*(x[...,1]+x[...,2])


def measure(X, Y, mask):
    assert X.shape == Y.shape == (*mask.shape,3)
    delta = red(Y.astype(np.float64)/255) - red(X.astype(np.float64)/255)
    per_frame = np.array([v[m].mean() for v, m in zip(delta, mask)])
    extras = np.array([background(a, b, ~m) for a, b, m in zip(X, Y, mask)])
    bg = bg_scores(extras.sum(axis=0))
    flicker = np.abs(np.diff(per_frame)).mean()
    return dict(red_gain=delta[mask].mean(), bg_mae=bg["bg_mae"]/255,
                bg_psnr=bg["bg_psnr_db"], bg_ssim=bg["bg_ssim_y"],
                color_leak=np.abs(delta[~mask]).mean()/(np.abs(delta[mask]).mean()+1.e-12),
                flicker=flicker, relative_flicker=flicker/(abs(per_frame.mean())+1.e-12),
                bg_red_abs=np.abs(delta[~mask]).mean(), fg_red_abs=np.abs(delta[mask]).mean(),
                positive_frames=int((per_frame > 0).sum())), per_frame


def videos(root, mask):
    source = np.load(HERE/"input/car.npy")
    baseline = np.load(root/"base.npy")
    rows, frame_rows = [], []
    for ref_name, reference in [("source", source), ("neutral", baseline)]:
        labels = (["base"] if ref_name == "source" else []) + list(METHODS)
        labels.extend(["red_prompt","white_prompt"])
        labels += [f"{m}_{eta:.1f}" for eta in (.5, 1.5, 2.) for m in ("FS","OT")]
        for name in labels:
            if not (root/f"{name}.json").exists():
                continue
            run = load(root/f"{name}.json")
            clip = np.load(root/f"{name}.npy")
            data, per = measure(reference, clip, mask)
            row = dict(reference=ref_name, method=run["method"], eta=run["eta"], **data,
                       seconds=run["seconds"], nfe=run["nfe"], peak_mib=run["peak_mib"])
            rows.append(row)
            for i, gain in enumerate(per):
                frame_rows.append(dict(reference=ref_name, method=run["method"], eta=run["eta"],
                                       frame=i, red_gain=gain))
            print(ref_name, name, "gain, mae, psnr, ssim, leak, flicker",
                  *(round(data[k], 7) for k in ("red_gain","bg_mae","bg_psnr","bg_ssim","color_leak","flicker")))
    save_csv(root/"videos.csv", rows)
    save_csv(root/"frames.csv", frame_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=HERE/"run")
    parser.add_argument("--geometry-only", action="store_true")
    args = parser.parse_args()
    mask = evaluation_mask()
    np.save(args.run/"evaluation_mask.npy", mask, allow_pickle=False)
    if (args.run/"directions_raw.csv").exists():
        directions(args.run, mask)
    if not args.geometry_only:
        videos(args.run, mask)
