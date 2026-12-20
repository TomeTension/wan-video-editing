"""CPU-only regression. Run python -B ot_poc/round7/test_branches.py."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import branches as r7


class Toy:
    """Mutable two-step solver. Bright red and red have distinct events and gates."""
    copy_state = staticmethod(copy.deepcopy)
    def __init__(self, k, red=7):
        self.events = {2:k, 4:red}
        self.calls = 0

    def start(self):
        x = np.linspace(-1, 1, 72, dtype=np.float32).reshape(1, 2, 3, 2, 6)
        return [0, 0., 0.], x

    def advance(self, state, i, v):
        hist, x = state
        if hist[0] != i:
            raise ValueError("solver history diverged")
        y = x - .02*(v + .3*hist[1] - .1*hist[2])
        hist[:] = [i+1, v, hist[1]]
        return hist, y

    def velocity(self, state, i, c):
        self.calls += 1
        x = state[1]
        w = .08*x + .001*i
        if c == 3: return w
        if c == 1: return -.06*x
        wide = self.events[c] is not None and i >= self.events[c]
        d = (.6 if wide else .025) * (1 + .08*x)
        d[..., c] += .5
        return w + d

    def restore(self, v, x):
        return v

    def support(self, d):
        a = np.sqrt((d.astype(float)**2).sum(axis=1))
        return a.sum()**2/(a.size*(a*a).sum())

    def gate(self, d0, d1):
        a = np.sqrt((d0**2).sum(1, keepdims=True)*(d1**2).sum(1, keepdims=True))
        return np.clip(a/a.mean(), 0, 1), .95

    def shift(self, m):
        return np.roll(m, m.shape[-1]//2, axis=-1)

    def weighted(self, d, m, mode):
        if mode == 'mask': return d*m
        if mode != 'scalar': raise ValueError(mode)
        return d*(np.linalg.norm(d*m)/np.linalg.norm(d))


def standalone(b, arm, scene):
    # Independent rollout, no prediction or scheduler reuse, no r7 transform helpers.
    state, ss, k = b.start(), [], None
    for i in range(20):
        w, n, r = (b.velocity(state, i, c) for c in (3, 1, 4 if arm in ('red','red_mask') else 2))
        d = r-w
        ss.append(float(b.support(d)))
        if i == 0: first = d
        if i == 1:
            m, overlap = b.gate(first, d)
            threshold = 1.2*sum(ss)/2
        if i >= 2 and k is None and ss[-1] > threshold: k = i
        cut = 4 if arm == 'fixed4' else r7.SWAP[scene] if arm == 'timing_swap' else k
        if cut is not None and i >= cut:
            if arm.startswith('late_red'): d = b.velocity(state, i, 4)-w
            if arm in ('scalar','frame','shift_frame'):
                src = d*np.roll(m, 3, -1) if arm == 'shift_frame' else d
                axes = None if arm == 'scalar' else (0,1,3,4)
                norm = lambda x: np.sqrt((x.astype(float)**2).sum(axis=axes, keepdims=True))
                d = src*(norm(d*m)/norm(src)).astype(d.dtype)
            elif arm not in ('T2','red','late_red'):
                d = d*m
        state = b.advance(state, i, n+5*(w-n)+2.8125*d)
    return state[1], dict(support=ss, event=k, threshold=threshold, overlap=overlap), m


class BranchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def compare(self, scene, arms, probe=False, red=7, key='plain'):
        k = r7.EVENTS[scene]
        _, trace, gate = standalone(Toy(k), 'T2', scene)
        self.assertEqual(trace['event'], k)
        b, rows = Toy(k,red), {}
        def emit(arm, x, info, alias):
            self.assertIsNone(alias)
            target, ref, _ = standalone(Toy(k,red), arm, scene)
            np.testing.assert_allclose(x, target, rtol=1e-6, atol=2e-7, err_msg=arm)
            if arm in ('red','red_mask'):
                self.assertEqual(info['red_event'], ref['event'])
                self.assertEqual(info['red_event'], red)
            for step in info.get('steps', []):
                if arm in ('frame','shift_frame'):
                    np.testing.assert_allclose(step['target_by_frame'], step['applied_by_frame'], rtol=2e-6)
            rows[arm] = info
        result = r7.shared_experiment(b, scene, trace, gate, arms, self.root/scene,
                                      dict(base_key=scene, red_key=key), emit, probe)
        self.assertEqual(set(rows), set(arms))
        self.assertEqual(b.calls, result['new_calls'])
        self.assertEqual(b.calls, result['prefix_new_calls'] + sum(i['nfe'] for i in rows.values()))
        return result

    def test_core_and_probe(self):
        for probe, expected in [(False,1508), (True,1518)]:
            self.root = self.root/str(probe)
            reports = [self.compare(s, r7.CORE, probe) for s in r7.EVENTS]
            self.assertEqual(sum(p['new_calls'] for p in reports), expected)
            self.assertEqual(sum(p['plan']['new_min'] for p in reports), expected)
        with np.load(self.root/'car-turn/probe_plain.npz') as f:
            for i in (0,2,3):
                np.testing.assert_allclose(f[f'c_{i}']+f[f'h_{i}'], f[f'd_{i}'], atol=1e-7)

    def test_cache_and_full_red(self):
        scene = 'car-turn'
        first = self.compare(scene,r7.CORE,True)
        again = self.compare(scene,tuple(reversed(r7.CORE)),True)
        self.assertEqual(again['cache_hits'], first['prefix_new_calls'])
        self.assertEqual(again['prefix_new_calls'], 0)
        self.assertEqual(self.compare(scene,r7.LATE,key='changed')['prefix_new_calls'], 1)
        pair = self.compare(scene,r7.PLAIN)
        self.assertEqual(pair['new_calls'], 57+3*(19-7))  # three initial calls cached
        self.assertEqual(self.compare(scene,('red_mask',))['new_calls'], 3*(19-7))
        self.assertEqual(self.compare(scene,('red',))['new_calls'], 0)
        for s in r7.EVENTS:
            self.compare(s, ('timing_swap',))

    def test_norm_fallback(self):
        d = np.ones((1,2,3,2,4),np.float32)
        d[:,:,0] = 0
        shifted = d.copy()
        shifted[:,:,2] = 0
        out, info = r7.frame_control(d,d*.5,shifted)
        self.assertEqual(info['zero_fallback'], [0,2])
        np.testing.assert_array_equal(out, d*.5)

    def test_canary(self):
        self.assertEqual(self.compare('car-turn',('verify_mask',))['new_calls'],60)
        self.assertEqual(self.compare('car-turn',('verify_mask',))['new_calls'],48)

    def test_no_trigger(self):
        b = Toy(None,None)
        _, trace, m = standalone(b, 'T2', 'example')
        aliases = {}
        def save(arm,x,info,alias): aliases[arm] = alias
        result = r7.shared_experiment(b,'example',trace,m,('scalar','red','red_mask'),
                      self.root,dict(base_key='none',red_key='plain'),save)
        self.assertEqual(aliases, {'scalar':'T2','red':None,'red_mask':'red'})
        self.assertEqual(result['new_calls'],60)

    def test_alias_and_pilot(self):
        _,trace,m=standalone(Toy(4),'T2','example')
        rows=[]
        result=r7.shared_experiment(Toy(4),'example',trace,m,('fixed4',),self.root,
                         dict(base_key='four',red_key=None),lambda *row:rows.append(row))
        self.assertEqual(rows[0][-1],'mask')
        self.assertEqual(result['new_calls'],0)
        self.assertEqual(result['plan']['new_min'],0)
        pilot=sum(self.compare(s,[],True)['new_calls'] for s in r7.EVENTS)
        self.assertEqual(pilot,75)
        more=sum(self.compare(s,r7.CORE,True)['new_calls'] for s in r7.EVENTS)
        self.assertEqual(pilot+more,1518)
        timing=sum(self.compare(s,('timing_swap',))['new_calls'] for s in r7.EVENTS)
        self.assertEqual(timing,243)


if __name__ == '__main__':
    unittest.main(verbosity=2)
