"""Synthetic tests only. python -B ot_poc/round7/test_offline.py"""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import offline as mod


class OfflineAudit(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.p=Path(tmp.name)/'ot_poc'
        (self.p/'joint').mkdir(parents=True)
        (self.p/'round6/data/arms').mkdir(parents=True)
        rng=np.random.default_rng(2026)
        a=rng.random((20,5,32,56))
        a[:2,:,4:22,8:20]*=4
        roi=np.zeros((5,32,56),bool)
        roi[:,4:22,8:20]=True
        np.save(self.p/'dev.npy',roi)
        np.savez(self.p/'joint/energy.npz',**{f'd_{i}':x for i,x in enumerate(a)})
        with (self.p/'joint/trajectory.csv').open('w',newline='') as h:
            writer=csv.writer(h)
            writer.writerow(['step','raw_ler'])
            for i,x in enumerate(a):
                writer.writerow([i,(x[~roi]**2).sum()/(x**2).sum()])
        z=(a[:2]**2).reshape(2,5,16,2,28,2).sum((3,5))
        q=z/z.sum((1,2,3),keepdims=True)
        gate=np.minimum(1, np.sqrt(q[0]*q[1])*q[0].size).astype(np.float32)[None,None]
        np.save(self.p/'round6/data/arms/mask_weights.npy',gate)
        for scene in mod.SCENES:
            folder=self.p/'round6/validation'/scene
            (folder/'arms').mkdir(parents=True)
            np.save(folder/'arms/weights.npy',gate)
            np.save(folder/'roi.npy',np.repeat(np.repeat(np.repeat(roi,4,axis=0)[:17],8,axis=1),8,axis=2))

    def cli(self,part,name='audit',ok=True,roi=True):
        cmd=[sys.executable,'-B',str(ROOT/'offline.py'),'--poc',str(self.p),'--out',str(self.p/name),'--part',part]
        if roi:
            cmd+=['--roi',str(self.p/'dev.npy')]
        ret=subprocess.run(cmd,capture_output=True)
        self.assertEqual(ret.returncode==0,ok,ret.stderr)
        return self.p/name

    def data(self,out,name):
        with (out/(name+'.csv')).open(encoding='utf-8-sig') as h:
            return list(csv.DictReader(h))

    def test_both_and_no_overwrite(self):
        out=self.cli('both')
        report=json.loads((out/'summary.json').read_text())
        self.assertEqual(report['new_nfe'],0)
        self.assertLess(report['dev']['raw_ler_max_err'],1.e-12)
        rows=self.data(out,'dev_steps')
        self.assertEqual(len(rows),20)
        for r in rows:
            self.assertAlmostEqual(float(r['bg_change']),sum(float(r[k]) for k in ('bg_scale','bg_time','bg_space')))
            self.assertAlmostEqual(float(r['ler_change_pp']),float(r['ler_time_pp'])+float(r['ler_space_pp']))
        fs=self.data(out,'dev_frames')
        self.assertEqual(len(fs),100)
        for f in fs:
            self.assertAlmostEqual(float(f['gate_total']),float(f['shift_frame_total']))
            self.assertAlmostEqual(float(f['gate_total']),float(f['frame_scalar_total']))
        scenes=self.data(out,'static_scenes')
        self.assertEqual(len(scenes),10)
        self.assertGreater(float(scenes[0]['mass2_fg']),float(scenes[1]['mass2_fg']))
        self.assertEqual(len(self.data(out,'static_frames')),50)
        self.cli('both',ok=False)

    def test_part_and_labels(self):
        (self.p/'measure.py').write_text("import numpy as np\nfrom pathlib import Path\ndef evaluation_mask(): return np.load(Path(__file__).parent/'dev.npy')\ndef reduce_mask(m): return m\n")
        out=self.cli('dev',roi=False)
        self.assertFalse((out/'static_scenes.csv').exists())
        np.save(self.p/'dev.npy',~np.load(self.p/'dev.npy'))
        self.assertFalse(self.cli('dev','bad',ok=False).exists())
        (self.p/'joint/energy.npz').unlink()
        self.assertFalse((self.cli('validation','val')/'dev_steps.csv').exists())

    def test_zero_shift_fallback(self):
        a=np.zeros(mod.SHAPE)
        a[:,:,:8]=1
        m=a.copy()
        a[2]=0
        fg=m.astype(bool)
        s,f=mod.audit_step(4,a,m,fg,0.)
        self.assertEqual(s['shift_fallback_count'],4)
        self.assertEqual(s['ler_change_pp'],0.)
        self.assertIsNone(f[2]['raw_ler'])


if __name__=='__main__':
    unittest.main(verbosity=2)
