"""CPU checks on the mathematical implementation and all saved runs."""
from contextlib import closing
import hashlib
import json
import unittest

import imageio_ffmpeg as ffmpeg
import numpy as np
import torch
from experiment import MAIN, METHODS, PROBE, STEPS, correction, drift_score, jvp, match, noise, antithetic
from measure import HERE, evaluation_mask, load, read_csv, measure, reduce_mask


class Checks(unittest.TestCase):
    def test_score_and_finite_difference(self):
        gen = torch.Generator().manual_seed(2)
        x, d, z = torch.randn(3, 10, dtype=torch.double, generator=gen)
        A = torch.randn((10,10), generator=gen, dtype=torch.double)
        fn = lambda y: A @ y + z
        for s in (.43,.75,.92):
            tau = .03
            S = lambda y: drift_score(y, fn(y), s)
            ref = d + tau*s*s*jvp(S, x, d, .02)
            result = correction(d, jvp(fn, x, d, .02), s, tau)
            torch.testing.assert_close(ref, result)
            torch.testing.assert_close(match(result, d).norm(), d.norm())
            torch.testing.assert_close(correction(d, A @ d, s, 0.), d)
            torch.testing.assert_close(antithetic(fn, x, s*z, d), fn(x+s*z))

    def test_endpoint_identity(self):
        v, n, pos, d = torch.randn(4,20,dtype=torch.float64)
        torch.testing.assert_close(n+5*(v-n)+5*d, n+5*(pos-n)+5*(d-(pos-v)))

    def test_noise(self):
        x = torch.empty(11)
        self.assertTrue(torch.equal(noise(x, 42010), noise(x, 42010)))
        self.assertFalse(torch.equal(noise(x, 42010), noise(x, 42013)))

    def test_metrics(self):
        src = np.full((3,64,64,3), 90, np.uint8)
        mask = np.zeros(src.shape[:3],bool)
        mask[:,16:48,16:48] = True
        dst = src.copy()
        dst[:,16:48,16:48,0] += 51
        result, _ = measure(src,dst,mask)
        for name,v in dict(red_gain=.2, bg_mae=0., bg_ssim=1., color_leak=0., flicker=0.).items():
            self.assertAlmostEqual(result[name],v)

    def test_saved_directions(self):
        rows = read_csv(HERE/"run/directions.csv")
        self.assertEqual(len(rows), 7*3*4)
        self.assertEqual(len(read_csv(HERE/"run/geometry_15.csv")), 15)
        self.assertEqual(len(read_csv(HERE/"run/symmetry.csv")), 24)
        roi = reduce_mask(evaluation_mask())
        for rec in rows:
            step, method = int(rec["step"]), rec["method"]
            key = round(float(rec["tau"])*100)
            with np.load(HERE/f"run/maps/step{step:02}_tau{key:02}.npz") as bank:
                e = bank[method].astype(float)**2
                self.assertEqual(e.shape, (5,32,56))
                self.assertAlmostEqual(e[~roi].sum()/e.sum(),float(rec["ler"]),places=8)
                self.assertAlmostEqual(e.sum()**.5/float(rec["norm_fs"]),1.,delta=1.e-5)
            self.assertLess(abs(float(rec["norm_matched"])-1.), 1.e-5)
            ratio, c = float(rec["norm_ratio"]), float(rec["cosine"])
            self.assertAlmostEqual(float(rec["corr_ratio"])**2, ratio**2 + 1 - 2*c*ratio, delta=1.e-5)

    def test_conditions_and_schedule(self):
        primary = load(HERE/"run/setup.json")
        self.assertEqual(primary["scheduler"]["prediction_type"], "flow_prediction")
        self.assertEqual(primary["source_sha256"], hashlib.sha256(np.load(HERE/"input/car.npy").tobytes()).hexdigest())
        for i in PROBE:
            self.assertEqual(np.load(HERE/f"run/latents/x_{i:02}.npy").shape, (1,16,5,32,56))
        for group in ("run","edges","wide","anchor"):
            root = HERE/group
            setup = load(root/"setup.json")
            for field in ("noise_sha256","source_sha256","timesteps","sigmas","cfg","steps","seed"):
                self.assertEqual(primary[field], setup[field])
            for method in METHODS:
                rec = load(root/f"{method}.json")
                if group == "anchor" and method == "FS":
                    np.testing.assert_array_equal(np.load(root/"FS.npy"),np.load(HERE/"run/red_prompt.npy"))
                    continue
                self.assertEqual([r["i"] for r in rec["injection"]],
                                 list(MAIN) if group=="anchor" else list(range(4,17)))
                for r in rec["injection"]:
                    self.assertLess(abs(r["norm_ratio"]-1.),1.e-5)

    def test_playback(self):
        files = [HERE/"input/car.mp4"]
        for group in ("run","edges","wide","anchor"):
            files.extend(sorted((HERE/group).glob("*.mp4")))
        for path in files:
            with closing(ffmpeg.read_frames(str(path))) as frames:
                meta = next(frames)
                self.assertEqual(meta["size"],(1392,668) if path.name=="comparison.mp4" else (448,256))
                self.assertEqual(meta["fps"],12.)
                self.assertEqual(sum(1 for _ in frames),17)
        print(f"Verified {len(files)} clips including comparisons and controls.")


if __name__ == "__main__":
    unittest.main(verbosity=2)
