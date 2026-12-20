"""One trajectory, antithetic ablations and a shared-noise video experiment."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import diffusers
import numpy as np
from PIL import Image
import torch
from engine import CFG, FPS, FRAMES, HERE, H, W, MODEL, PROMPTS, SEED, STEPS, load, cache_clip

TAUS = (.01, .03, .05)
MAIN = (4, 7, 10, 13, 16)
SYMM = (5, 10, 15)
PROBE = sorted(set(MAIN + SYMM))
METHODS = ("FS", "Random", "Langevin", "OT")
FD = .01


def save_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def log(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def norm(x):
    return x.norm().clamp_min(1.e-15)


def cos(x, y):
    return float((x*y).sum() / (norm(x)*norm(y)))


def match(d, ref):
    if not torch.isfinite(d).all() or d.norm() < 1.e-10 or ref.norm() < 1.e-10:
        raise ValueError("Invalid direction")
    return d * (norm(ref)/norm(d))


def noise(x, seed):
    return torch.randn(x.shape, generator=torch.Generator("cpu").manual_seed(seed),
                       dtype=torch.float32).to(x.device)


def drift_score(x, velocity, sigma):
    return -(x + (1. - sigma)*velocity)/sigma


def antithetic(fn, x, drift, z):
    return (fn(x + drift + z) + fn(x + drift - z)) * .5


def jvp(fn, x, d, delta):
    q = d / norm(d)
    return ((fn(x + delta*q) - fn(x - delta*q)) / (2*delta))*norm(d)


def correction(d, jvd, sigma, tau):
    return (1 - tau*sigma)*d - tau*sigma*(1-sigma)*jvd


def outline(source):
    """Whole-frame luminance edges. No segmentation, target box or tracking."""
    from scipy import ndimage as ndi
    gray = source.astype(np.float32) @ np.array([.299, .587, .114], np.float32)
    smooth = ndi.gaussian_filter(gray, sigma=(0, 1.15, 1.15))
    dx = ndi.sobel(smooth, axis=2) / 4.
    dy = ndi.sobel(smooth, axis=1) / 4.
    mag = np.hypot(dx, dy)
    bins = (np.round(np.arctan2(dy, dx) * (4/np.pi)).astype(int) % 4)
    ridges = np.zeros_like(mag, dtype=bool)
    for k, (h, w) in enumerate([(0,1), (1,1), (1,0), (1,-1)]):
        pos = np.roll(mag, (h, w), (1, 2))
        neg = np.roll(mag, (-h,-w), (1, 2))
        ridges |= (bins == k) & (mag >= pos) & (mag > neg)
    line = np.stack([ndi.binary_propagation(r & (m>27), structure=np.ones((3,3)),
                                             mask=r & (m>10)) for r,m in zip(ridges,mag)])
    return np.repeat((line.astype(np.uint8)*255)[..., None], 3, 3)


class Wan:
    def __init__(self, folder, edges=False, wide=False):
        self.folder = folder
        self.supplemental = edges or wide
        self.count = 0
        self.pipe, self.text = load(PROMPTS)
        pipe = self.pipe
        source = np.load(HERE/"input/car.npy", allow_pickle=False)
        assert source.shape == (FRAMES, H, W, 3)
        control = outline(source) if edges else source
        masks = None
        if wide:
            # Fixed loose box, including substantial road and trees. No ROI from measurement.
            control = source.copy()
            control[:, 32:224, 64:448] = 128
            area = np.zeros((H, W), np.uint8)
            area[32:224, 64:448] = 255
            masks = [Image.fromarray(area) for _ in range(FRAMES)]
            masks[0].save(self.folder/"control_box.png")
        if self.supplemental and not (self.folder/"control.npy").exists():
            cache_clip(self.folder, "control", control)
        video = [Image.fromarray(frame) for frame in control]
        # No target segmentation from evaluation is read here.
        frames, mask, refs = pipe.preprocess_conditions(
            video, masks, None, 1, H, W, FRAMES, torch.float32, "cuda")
        assert (wide or mask.min().item() == 1) and not refs[0]
        c = pipe.prepare_video_latents(frames, mask, refs, None, "cuda")
        self.control = torch.cat([c, pipe.prepare_masks(mask, refs, None)], dim=1).to(torch.bfloat16)
        self.scale = torch.ones(len(pipe.transformer.config.vace_layers), device="cuda", dtype=torch.bfloat16)
        self.sch = pipe.scheduler
        self.sch.set_timesteps(STEPS, device="cuda")
        self.sigmas = [float(s) for s in self.sch.sigmas]
        self.x0 = pipe.prepare_latents(1, 16, H, W, FRAMES, torch.float32, "cuda",
                                       torch.Generator("cpu").manual_seed(SEED), None)
        self.config = dict(model=MODEL.name, torch=torch.__version__, diffusers=diffusers.__version__,
                           device=torch.cuda.get_device_name(), prompts=PROMPTS, width=W, height=H,
                           frames=FRAMES, fps=FPS, steps=STEPS, cfg=CFG, seed=SEED, precision="bf16/fp32",
                           mask="all reactive", scale=1., reference=None, scheduler=dict(self.sch.config),
                           sigmas=self.sigmas, timesteps=self.sch.timesteps.tolist(), tau_grid=TAUS,
                           fd_rms_ratio=FD, probe=PROBE, corrections=MAIN, symmetry=SYMM,
                           xi_seed="42000 + i", source_sha256=hashlib.sha256(source.tobytes()).hexdigest(),
                           noise_sha256=hashlib.sha256(self.x0.cpu().numpy().tobytes()).hexdigest())
        if edges:
            self.config.update(control="whole-frame luminance edges",
                               control_sha256=hashlib.sha256(control.tobytes()).hexdigest())
        elif wide:
            self.config.update(control="neutral gray inside loose box", mask=[64,32,448,224],
                               control_sha256=hashlib.sha256(control.tobytes()).hexdigest())
        self.latent_folder = folder/"latents"
        self.latent_folder.mkdir(exist_ok=True)
        self.map_folder = folder/"maps"
        self.map_folder.mkdir(exist_ok=True)
        # Diffusers stores this metadata as a list built from an unordered set.
        defaults = "_use_default_values"
        self.config["scheduler"][defaults] = sorted(self.config["scheduler"].get(defaults, []))
        if (folder/"setup.json").exists():
            expected = json.loads((folder/"setup.json").read_text(encoding="utf-8"))
            expected["scheduler"][defaults] = sorted(expected["scheduler"].get(defaults, []))
            if expected != json.loads(json.dumps(self.config)):
                raise ValueError("Setup has changed, use another run folder")
        else:
            log(folder/"setup.json", self.config)

    def v(self, x, i, c):
        self.count += 1
        return self.pipe.transformer(
            hidden_states=x.to(torch.bfloat16), timestep=self.sch.timesteps[i].expand(1),
            encoder_hidden_states=self.text[c], control_hidden_states=self.control,
            control_hidden_states_scale=self.scale, return_dict=False)[0].float()

    def contrast(self, x, i):
        return self.v(x, i, 2) - self.v(x, i, 3)

    def decode(self, x):
        vae = self.pipe.vae
        def vector(seq):
            return torch.tensor(seq, device=x.device).view(1, -1, 1, 1, 1)
        y = x * vector(vae.config.latents_std) + vector(vae.config.latents_mean)
        frames = vae.decode(y, return_dict=False)[0]
        return ((frames[0].permute(1, 2, 3, 0) + 1)*127.5).clamp(0, 255).round().byte().cpu().numpy()

    def neighbors(self, x, i, base, tau, which):
        s = self.sigmas[i]
        h = tau*s*s
        z = (2*h)**.5 * noise(x, 42000+i)
        drift = 0. if which == "Random" else h * drift_score(x, base, s)
        avg = antithetic(lambda p: self.contrast(p, i), x, drift, z)
        if which != "OT":
            return avg, None
        jvd = jvp(lambda p: self.v(p, i, 0), x, avg, norm(x)*FD)
        return correction(avg, jvd, s, tau), avg

    def sample(self, method="base", tau=.03, eta=1.):
        primary = {"red_prompt":2, "white_prompt":3}.get(method, 0)
        slider = method in METHODS
        torch.cuda.synchronize()
        start, count = time.perf_counter(), self.count
        self.sch.set_timesteps(STEPS, device="cuda")
        x = self.x0.clone()
        stats = []
        for i, t in enumerate(self.sch.timesteps):
            if method == "base" and i in PROBE:
                np.save(self.latent_folder/f"x_{i:02}.npy", x.cpu().numpy(), allow_pickle=False)
            base, neg = self.v(x, i, primary), self.v(x, i, 1)
            output = neg + CFG*(base-neg)
            if slider and MAIN[0] <= i <= MAIN[-1]:
                ref = self.contrast(x, i)
                d = ref
                if method != "FS" and i in MAIN:
                    d, _ = self.neighbors(x, i, base, tau, method)
                d = match(d, ref)
                stats.append(dict(i=i, norm_ratio=float(d.norm()/norm(ref)), cosine=cos(d, ref)))
                output = output + eta*d
            x = self.sch.step(output, t, x, return_dict=False)[0]
        rgb = self.decode(x)
        torch.cuda.synchronize()
        seconds = time.perf_counter()-start
        label = method if eta == 1 else f"{method}_{eta:.1f}"
        cache_clip(self.folder, label, rgb)
        record = dict(method=method, tau=tau if slider and method != "FS" else None,
                      eta=eta if slider else 0., seconds=seconds,
                      nfe=self.count-count, peak_mib=round(torch.cuda.max_memory_allocated()/2**20),
                      injection=stats)
        log(self.folder/(label+".json"), record)
        print(label, "seconds", round(seconds, 2), "NFE", record["nfe"], flush=True)

    def latent(self, i):
        return torch.from_numpy(np.load(self.latent_folder/f"x_{i:02}.npy", allow_pickle=False)).cuda()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=HERE/"run")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--edges", action="store_true")
    mode.add_argument("--wide", action="store_true")
    parser.add_argument("stages", nargs="+", choices=["base", "geometry", "symmetry", "videos", "sweep", "fs", "ablations", "endpoints"])
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    model = Wan(args.run, args.edges, args.wide)
    for stage in args.stages:
        if stage == "base":
            model.sample()
        elif stage == "fs":
            model.sample("FS")
        elif stage == "endpoints":
            model.sample("red_prompt")
            model.sample("white_prompt")
        elif stage in ("geometry", "symmetry"):
            from probes import geometry, symmetry
            (geometry if stage == "geometry" else symmetry)(model)
        else:
            tau = json.loads((args.run/"geometry.json").read_text(encoding="utf8"))["selected_tau"]
            if tau is None:
                raise ValueError("Unstable directions")
            if stage in ("videos", "ablations"):
                for method in (METHODS if stage == "videos" else METHODS[1:]):
                    model.sample(method, tau)
            else:
                for eta in (.5, 1.5, 2.):
                    for method in ("FS", "OT"):
                        model.sample(method, tau, eta)


if __name__ == "__main__":
    main()
