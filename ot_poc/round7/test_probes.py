"""Synthetic same-prefix records only. python -B ot_poc/round7/test_probes.py"""
from pathlib import Path
import csv
import json
import shutil
import sys
import tempfile
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import probes


class LexicalProbes(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.poc=Path(temp.name)
        self.out=self.poc/'round7/data'
        self.scene=self.out/'s101'
        self.scene.mkdir(parents=True)
        self.r6=self.poc/'round6/validation/s101'
        (self.r6/'arms').mkdir(parents=True)
        fg=np.zeros(probes.SHAPE,dtype=bool)
        fg[:,:,:28]=True
        np.save(self.r6/'roi.npy',fg)
        m=np.where(fg[:,::2,::2],1.,.5)[None,None]
        np.save(self.r6/'arms/weights.npy',m)
        (self.r6/'arms/trace.json').write_text('{"event":3}')
        self.sh=(1,16,*probes.SHAPE)
        self.src=self.scene/'probe_key.npz'
        self.dest=self.out/'probes'

    def rows(self,name):
        with (self.dest/f'{name}.csv').open(encoding='utf-8-sig') as f:
            return list(csv.DictReader(f))

    def write(self,steps=(0,2,3)):
        arrays={}
        for i in steps:
            c=np.full(self.sh,1 if i==3 else 2,np.float32)
            h=np.zeros(self.sh,np.float32)
            h[...,28:]=1
            for t,v in [('c',c),('h',h),('d',c+h)]:
                arrays[f'{t}_{i}']=v
        np.savez(self.src,**arrays)

    def score(self,key=None):
        probes.run(self.poc,self.out,['s101','s102'],key)

    def test_known_energies_missing_and_rerun(self):
        self.write()
        self.score()
        e=self.rows('events')[0]
        self.assertAlmostEqual(float(e['c_total_change_pct']),-75.)
        self.assertAlmostEqual(float(e['c_drop_minus_h_drop_pp']),75.)
        self.assertAlmostEqual(float(e['c_fg_keep_minus_h_bg_keep_pp']),75.)
        self.assertAlmostEqual(float(e['d_ler']),.8)
        self.assertAlmostEqual(float(e['d_gate_ler']),.5)
        self.assertAlmostEqual(float(e['d_bg_over_fg_log_change']),np.log(16/9))
        self.assertAlmostEqual(float(e['h_bg_over_c_fg_log_change']),np.log(4))
        self.assertEqual(len(self.rows('components')),9)
        self.assertEqual(len(self.rows('cross')),27)
        self.write((3,))
        self.score()
        self.assertEqual(len(self.rows('components')),3)
        self.assertEqual(self.rows('events')[0]['d_ler_jump_pp'],'')
        self.assertEqual(json.loads((self.dest/'summary.json').read_text())['missing'],['s102'])

    def test_zero_cancellation_and_key(self):
        c=np.ones(self.sh,np.float32)
        np.savez(self.src,c_3=c,h_3=-c,d_3=c-c)
        shutil.copyfile(self.src,self.scene/'probe_alt.npz')
        with self.assertRaisesRegex(ValueError,'--red-key'):
            self.score()
        self.score('key')
        self.assertEqual(self.rows('events')[0]['d_ler'],'')
        self.assertEqual(self.rows('cross')[0]['cos_ch'],'-1.0')
        self.assertEqual(self.rows('local_steps'),[])
        self.assertEqual(self.rows('local_frames'),[])

    def test_local_decomposition_and_event(self):
        self.write()
        self.score()
        local=self.rows('local_steps')
        self.assertEqual([x['step'] for x in local],['0','2','3'])
        self.assertEqual([x['r6_window'] for x in local],['False','False','True'])
        self.assertTrue(all(x['raw_ler_csv']=='' and x['scene']=='s101' for x in local))
        self.assertAlmostEqual(float(local[-1]['raw_ler']),.8)
        self.assertAlmostEqual(float(local[-1]['gate_ler']),.5)
        self.assertAlmostEqual(float(local[-1]['ler_space_pp']),-30.)
        for x in local:
            self.assertAlmostEqual(float(x['bg_change']),sum(float(x[k]) for k in ('bg_scale','bg_time','bg_space')))
        frames=self.rows('local_frames')
        self.assertEqual(len(frames),15)
        for x in frames:
            self.assertEqual(x['r6_window'],str(int(x['step'])>=3))
            self.assertAlmostEqual(float(x['gate_total']),float(x['shift_frame_total']))
            self.assertAlmostEqual(float(x['gate_total']),float(x['frame_scalar_total']))
        self.write((3,))
        self.score()
        self.assertEqual(len(self.rows('local_steps')),1)
        self.assertEqual(len(self.rows('local_frames')),5)

    def test_zero_after_gate_only(self):
        m=np.zeros((5,16,28))
        m[:,:,:14]=1.
        np.save(self.r6/'arms/weights.npy',m)
        c=np.zeros(self.sh,np.float32)
        c[...,28:]=1.
        np.savez(self.src,c_3=c,h_3=c*0,d_3=c)
        self.score()
        self.assertEqual(self.rows('local_steps'),[])
        meta=json.loads((self.dest/'summary.json').read_text())
        self.assertEqual(meta['scenes']['s101']['local_skipped'],[{'step':3,'reason':'zero_gated'}])
        self.assertEqual(len(self.rows('components')),3)

    def test_fp32_rounding_and_bad_identity(self):
        rng=np.random.default_rng(777)
        w,r,r0=(rng.standard_normal(self.sh,dtype=np.float32) for _ in range(3))
        np.savez(self.src,d_3=r-w,c_3=r0-w,h_3=r-r0)
        self.score()
        self.assertGreater(float(self.rows('cross')[0]['vector_max_error']),0.)
        np.savez(self.src,d_3=r-w,c_3=r0-w,h_3=r-r0+.25)
        with self.assertRaisesRegex(ValueError,'FP32'):
            self.score()


if __name__=='__main__':
    unittest.main(verbosity=2)
