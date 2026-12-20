"""Unit and empirical checks for the frozen R8 comparison. No Wan inference."""
from itertools import product
import sys,unittest
from pathlib import Path
import numpy as np
import torch
from assess import (HERE,PLAN,PRIMARY,GRID,OLD,SEVEN,OUT,SCENES,REFS,SRC,read,rows,sha,Point,select,match_pair,
                    load,expected,input8,get_points,matches,archives,refine)
from trial import gram,expand,hash_arr,work,label

class Rules(unittest.TestCase):
    def test_grid_coverage(self):
        planned=[(s,a,q) for s in SCENES for a,q in work('grid',s)]
        self.assertEqual(len(planned),101)
        self.assertEqual(len(set(planned)),101)
        self.assertEqual(sum(a=="BG" for _,a,q in planned),20)
        self.assertEqual(sum(a in PRIMARY for _,a,q in planned),80)

    def test_pair_thresholds(self):
        p=Point('BU',1,.1,.1)
        self.assertTrue(match_pair(Point('BM',1,.2,.105),p))
        self.assertFalse(match_pair(Point('BM',1,.2,.1051),p))
        self.assertFalse(match_pair(Point('BM',1,-.01,.1),p))
        self.assertFalse(match_pair(Point('BM',1,.1,.0499),Point('BU',1,.2,.05)))

    def test_joint_spread(self):
        bank=[Point(a,1,.15,q) for a,q in zip(PRIMARY,[.2,.21,.19,.2])]
        self.assertEqual(select(PRIMARY,bank,bank[0]),((),0))
        bank.append(Point("RU",1.25,.15,.2))
        sel,n=select(PRIMARY,bank,bank[0])
        self.assertEqual(n,1)
        self.assertEqual([p.q for p in sel],[1,1,1.25,1])

    def test_deterministic(self):
        bank=[Point(a,q,.15,.2) for q in (1.25,.75,1) for a in PRIMARY]
        for values in (bank,list(reversed(bank))):
            self.assertEqual([r.q for r in select(PRIMARY,values,bank[0])[0]],[1]*4)
            self.assertEqual([r.q for r in select(PRIMARY,[x for x in values if x.q!=1],bank[0])[0]],[.75]*4)

    def test_refinement(self):
        p=Point('BU',1,.12,.2)
        bank=[Point("RU",q,.12,g) for q,g in zip(GRID,(.12,.22,.18,.27,.3))]
        self.assertEqual(refine("RU",bank,p),[.7,.9,1.125])
        self.assertEqual(refine("RU",bank,Point('BU',1,.3,.5)),[.4,1.425,1.9])

    def test_gram(self):
        torch.manual_seed(5)
        c=torch.randn(1,12,5,8,12)
        d=c+.35*torch.randn_like(c)
        m=torch.rand(5,8,12)
        m[0]=0
        d[:,:,1]=c[:,:,1]
        out,meta=gram(c,d,m)
        self.assertEqual(meta['fallback'][:2],[1,1])
        self.assertGreater(sum(meta['relative_displacement']),.1)
        for k in range(5):
            a=(m*c)[:,:,k].double().flatten()
            b=(m*(d-c))[:,:,k].double().flatten()
            v=out[:,:,k].double().flatten()-a
            self.assertAlmostEqual(float(a@b),float(a@v),places=4)
            self.assertAlmostEqual(float(b.norm()),float(v.norm()),places=5)
            self.assertAlmostEqual(float((a+b).norm()),float((a+v).norm()),places=5)

    def test_real_probes(self):
        for s in SCENES:
            folder=SEVEN/s
            k=read(OLD/s/'arms/trace.json')['event']
            w=expand(torch.from_numpy(np.load(OLD/s/'arms/weights.npy')))
            with np.load(next(folder.glob('probe_*.npz'))) as z:
                c,d=[torch.from_numpy(z[f'{l}_{k}']) for l in 'cd']
                y,meta=gram(c,d,w)
                self.assertTrue(torch.isfinite(y).all())
                self.assertLess(max(meta['total_error']),1.e-5)
                self.assertLess(max(meta['cross_error']),1.e-5)

class Empirical(unittest.TestCase):
    phase="grid"
    @property
    def report(self):return HERE/self.phase

    def test_fork(self):
        for s in SCENES:
            prev=read(SEVEN/s/'late_red.json')
            todo=work('grid',s)+(work('refine',s) if self.phase=='refine' else [])
            z=read(SEVEN/s/'identity.json')
            for a,q in todo:
                f=OUT/s/(label(a,q)+'.json')
                row=read(f)
                self.assertEqual((a,q,s),(row["arm"],row["multiplier"],row['scene']))
                self.assertEqual(row['base_key'],z['base_key'])
                self.assertEqual(row["branch_input"],prev['branch_input'])
                self.assertEqual(row['plan'],SRC)
                self.assertEqual(row['code'],sha((HERE/'trial.py').read_bytes()))
                self.assertEqual(row['maps'],sha(f.with_suffix('.npz').read_bytes()))
                self.assertEqual(row['rgb'],hash_arr(load(f.with_suffix('.npy'))))
                if a=='verify':
                    masked=read(SEVEN/s/'late_red_mask.json')
                    self.assertEqual(masked['branch_input'],prev['branch_input'])
                    self.assertEqual(row['rgb'],masked['rgb'])
                    np.testing.assert_array_equal(load(f.with_suffix('.npy')),load(SEVEN/s/'late_red_mask.npy'))

    def test_per_frame(self):
        for u in rows(self.report/'gram.csv'):
            self.assertLess(max(float(u[x]) for x in ('h_error','total_error','cross_error')),3e-5)
        full=rows(self.report/'videos.csv')
        self.assertEqual(len(rows(self.report/'frames.csv')),17*len(full))
        for s in SCENES:
            for q in GRID:
                if s==SCENES[4]:continue
                rec=rows(self.report/'gram.csv',scene=s)
                rec=[v for v in rec if float(v['q'])==q]
                self.assertEqual(len(rec),5*(20-read(OLD/s/'arms/trace.json')['event']))

    def test_scores(self):
        prev={(u['scene'],u['reference'],u['arm']):u for u in rows(SEVEN/'report/videos.csv')}
        table=rows(self.report/'videos.csv')
        self.assertEqual(len(table),sum(expected(s,self.phase)*2 for s in SCENES))
        def color(y):return (2*y[...,0].astype(np.int16)-y[...,1]-y[...,2])/510.
        for s in SCENES:
            src=OLD/s
            roi=np.load(src/'roi.npy').astype(bool)
            refs={v:color(load(src/f)) for v,f in [('source','src.npy'),('white','arms/W0.npy')]}
            for f,meta in archives(s,self.phase):
                y=load(f)
                c=color(y)
                for ref,x in refs.items():
                    u,=[u for u in table if u['scene']==s and u['ref']==ref and u['arm']==meta['arm'] and float(u['q'])==meta['multiplier']]
                    self.assertAlmostEqual(float(u["G"]),(c-refs["white"])[roi].mean(),places=11)
                    self.assertAlmostEqual(float(u["R"]),(c-x)[roi].mean(),places=11)
                    self.assertAlmostEqual(float(u["B"]),abs(c-x)[~roi].mean(),places=11)
                    self.assertAlmostEqual(float(u["B"]),float(u['positive'])+float(u['negative']),places=11)
                    self.assertAlmostEqual(float(u["B"]),float(u['stop_B'])+float(u['after'])-float(u['cancel']),places=11)
                    if meta['phase']=='previous':
                        old=prev[s,ref,PLAN['reuse'].get(meta['arm'],meta['arm'])]
                        for k,l in [('G','net'),('B','bg_red_abs'),('R','red_gain'),('SSIM','bg_ssim'),('flicker','flicker'),('high','high_red_fraction')]:
                            self.assertAlmostEqual(float(u[k]),float(old[l]),places=10)

    def test_matching_independent(self):
        for s in SCENES:
            rec,=rows(self.report/'selection.csv',scene=s)
            t=rows(self.report/'videos.csv',scene=s,ref='source')
            anchor=float(rec['target'])
            pool=[[u for u in t if u['arm']==a and float(u['net'])>=.05 and float(u['source_gain'])>0] for a in PRIMARY]
            brute=[]
            for values in product(*pool):
                g=np.array([float(u['net']) for u in values])
                q=tuple(float(u['q']) for u in values)
                z=abs(g/anchor-1)
                if float(rec["w0_psnr"])>=15 and anchor>=.05 and z.max()<=.05+1e-12 and g.max()/g.min()<=1.05+1e-12:
                    brute.append((z.max(),sum(z**2),sum((k-1)**2 for k in q),q))
            self.assertEqual(int(rec['viable']),len(brute))
            if brute:self.assertEqual(tuple(float(rec[a]) for a in PRIMARY),min(brute)[3])
        for r in rows(self.report/'interaction.csv'):
            self.assertAlmostEqual(float(r["interaction"]),float(r["DB"])-float(r["DR"]))
            self.assertAlmostEqual(float(r["I_B"]),float(r["bright_dB"])-float(r["red_dB"]))
            for w in ['bright','red']:
                self.assertAlmostEqual(float(r[w+"_dB"]),float(r[w+"_dafter"])-float(r[w+"_dcancel"]),places=10)

    def test_budget(self):
        z=read(self.report/'summary.json')
        self.assertEqual(z['stages']['grid']['calls'],16*sum(3*(19-read(OLD/s/'arms/trace.json')['event']) for s in SCENES))
        self.assertEqual(z['stages']['BG']['calls'],5*sum(4*(19-read(OLD/s/'arms/trace.json')['event']) for s in SCENES[:-1]))
        self.assertEqual(z['stages']['verify']['calls'],48)
        self.assertEqual(sum(int(u['nfe']) for u in rows(self.report/'videos.csv',ref='source'))+48,z['new']['calls'])

if __name__=='__main__':
    torch.set_num_threads(2)
    if '--refine' in sys.argv:
        Empirical.phase="refine"
        sys.argv.remove('--refine')
    unittest.main(verbosity=2)
