"""R7 offline report regression. Synthetic arrays and a tiny NumPy-only score."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np


SCRIPT = Path(__file__).with_name("report.py").resolve()
# Mimic only the R6 score(reference, video, roi) interface. No project imports.
FAKE_SCORE = """
import numpy as np
def score(ref, video, m):
    def c(v):
        x = v.astype(float)/255
        return x[...,0] - (x[...,1]+x[...,2])/2
    dc = c(video)-c(ref)
    f = [float(a[b].mean()) for a,b in zip(dc,m)]
    bg = dc[~m]
    return dict(red_gain=dc[m].mean(), bg_red_abs=np.abs(bg).mean(),
                bg_red_sq=(bg**2).mean(), bg_mae=np.abs(bg).mean()/3,
                bg_psnr=20 if np.any(bg) else None, bg_ssim=1.,
                flicker=np.abs(np.diff(f)).mean()), f
"""


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")


def clip(r, b):
    a = np.zeros((3, 4, 6, 3), dtype=np.uint8)
    a[:, :, :3, 0] = r
    a[:, :, 3:, 0] = b
    return a


class TestReport(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.poc = Path(temp.name)
        r6 = self.poc / "round6"
        self.r6 = r6
        val = r6 / "validation" / "sceneA"
        old = val / "arms"
        old.mkdir(parents=True)
        (r6 / "analyze.py").write_text(FAKE_SCORE, encoding="utf-8")
        self.rule = dict(inputs=["sceneA"], minimum_net_gain=.05, match_tolerance_net=.05,
                         weak_source_reconstruction_dB=15.)
        save(r6/"protocol.json", self.rule)
        src = clip(100, 20)
        np.save(val/"src.npy", src)
        np.save(val/"roi.npy", clip(1,0)[...,0].astype(bool))
        trace = dict(protocol=sha((r6/"protocol.json").read_bytes()), source=sha(src.tobytes()),
                     noise="abc", control="xyz")
        self.root = self.poc/"r7out"
        self.new = self.root/"sceneA"
        self.new.mkdir(parents=True)
        for name, (r,b) in dict(frame=(237,38), scalar=(210,37), late_red=(238,34),
                                late_red_mask=(235,31), shift_frame=(100,35),
                                timing_swap=(237,41), fixed4=(240,20)).items():
            v = clip(r, b)
            save(self.new/f"{name}.json", dict(**trace, nfe=45, standalone=60, rgb=sha(v.tobytes())))
            np.save(self.new/f"{name}.npy", v)
        trace["arms"] = {}
        for name, (r,b) in dict(W0=(120,24), T2=(240,40), mask=(234,32), stop=(165,26), fixed=(163,25)).items():
            v = clip(r, b)
            trace["arms"][name] = dict(standalone=60, rgb=sha(v.tobytes()))
            np.save(old/f"{name}.npy", v)
        save(old/"trace.json", trace)
        self.result = self.root/"report"

    def execute(self, valid=True):
        result = subprocess.run([sys.executable, "-B", str(SCRIPT), "--poc", str(self.poc),
                                 "--out", str(self.root), "--scenes", "sceneA"],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if valid:
            self.assertEqual(result.returncode, 0, msg=result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(self.result.exists())
        return result

    def read(self, file, reference):
        with (self.result/file).open(encoding="utf-8-sig") as fh:
            return {r["contrast"]:r for r in csv.DictReader(fh) if r["reference"]==reference}

    def test_direct_comparisons_and_interactions(self):
        self.execute()
        pairs = self.read("pairs.csv", "source")
        self.assertEqual(pairs["mask_vs_T2"]["usable"], "True")  # exactly -5%
        self.assertEqual(pairs["mask_vs_timing_swap"]["usable"], "True")
        self.assertAlmostEqual(float(pairs["mask_vs_frame"]["net_ratio"]), 114/117)
        self.assertAlmostEqual(float(pairs["mask_vs_T2"]["B_change"]), -.4)
        self.assertAlmostEqual(float(pairs["mask_vs_T2"]["delta_high_red_fraction"]), -1.)
        self.assertEqual(pairs["frame_vs_scalar"]["status"], "gain_mismatch")
        self.assertEqual(pairs["mask_vs_shift_frame"]["status"], "ineffective")
        self.assertEqual(pairs["mask_vs_fixed4"]["B_change"], "")
        self.assertEqual(pairs["red_mask_vs_red"]["status"], "missing")
        white = self.read("pairs.csv", "white")
        self.assertAlmostEqual(float(white["mask_vs_T2"]["B_change"]), -.5)
        rows = self.read("interactions.csv", "source")
        self.assertEqual(rows["red"]["present"], "False")
        self.assertAlmostEqual(float(rows["late_red"]["R_interaction"]), (-6+3)/255)
        self.assertAlmostEqual(float(rows["late_red"]["B_interaction"]), (-8+3)/255)
        summary = json.loads((self.result/"summary.json").read_text())
        self.assertEqual(summary["missing"]["sceneA"], ["red","red_mask"])
        self.assertEqual(summary["source"]["mask_vs_frame"]["usable"],1)
        self.assertEqual(summary["source"]["mask_vs_shift_frame"]["usable"],0)

    def test_weak_and_full_red(self):
        # Simulate W0 weak reconstruction without changing the protocol.
        (self.r6/"analyze.py").write_text(FAKE_SCORE.replace("bg_psnr=20","bg_psnr=12"),encoding="utf-8")
        for orig, dest in (("late_red","red"), ("late_red_mask","red_mask")):
            for ext in (".npy", ".json"):
                (self.new/(dest+ext)).write_bytes((self.new/(orig+ext)).read_bytes())
        self.execute()
        pairs=self.read("pairs.csv", "source")
        self.assertEqual(pairs["mask_vs_T2"]["match"],"True")
        self.assertEqual(pairs["mask_vs_T2"]["usable"],"False")
        self.assertEqual(pairs["mask_vs_T2"]["status"],"weak_reconstruction")
        self.assertEqual(self.read("interactions.csv","white")["red"]["present"],"True")

    def test_decomposition(self):
        self.execute()
        with (self.result/"decomposition.csv").open(encoding="utf-8-sig") as f:
            src=next(csv.DictReader(f))
        self.assertAlmostEqual(float(src["B_total"]),-8/255)
        self.assertAlmostEqual(float(src["B_between_frames"]),1/255)
        self.assertAlmostEqual(float(src["B_within_frame"]),-6/255)
        self.assertAlmostEqual(float(src["B_timing_interaction"]),11/255)
        self.assertEqual(src["chain_usable"],"False")
        with (self.result/"videos.csv").open(encoding="utf-8-sig") as f:
            self.assertEqual({row["standalone_nfe"] for row in csv.DictReader(f)},{"60"})

    def test_reject_mismatched_seed(self):
        path = self.new/"frame.json"
        obj = json.loads(path.read_text())
        obj["noise"]="wrong"
        save(path,obj)
        self.assertIn("noise mismatch", self.execute(False).stderr)

    def test_reject_unpaired_sidecar(self):
        (self.new/"late_red.json").unlink()
        self.assertIn("Incomplete arm",self.execute(False).stderr)

    def test_reject_rgb_mismatch(self):
        np.save(self.new/"scalar.npy",clip(1,1))
        self.assertIn("RGB hash mismatch",self.execute(False).stderr)


if __name__=="__main__":
    unittest.main(verbosity=2)
