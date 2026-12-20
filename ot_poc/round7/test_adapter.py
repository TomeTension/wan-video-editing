"""NumPy stand-ins for the Wan adapter. No model imports or GPU are required."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate as g


class Tensor(np.ndarray):
    @property
    def device(self): return 'cpu'
    def clone(self): return self.copy()
    def cpu(self): return self
    def detach(self): return self
    def to(self, device, dtype):
        assert device == 'cpu'
        return self.astype(dtype)


def tensor(x, device='cpu', dtype=np.float32):
    assert device == 'cpu'
    return np.asarray(x, dtype=dtype).view(Tensor)


torch = NS(is_tensor=lambda x:isinstance(x,Tensor), as_tensor=tensor,
           float32=np.float32, equal=np.array_equal, isfinite=np.isfinite,
           roll=lambda x,shifts,dims:np.roll(x,shifts,dims))
BRIGHT = g.DEFAULT_TEXT
RED = BRIGHT.replace('bright red','red')


class Pipeline:
    def __init__(self):
        self.calls = []
        self.text_encoder = object()

    def encode_prompt(self, prompt, device='cpu', max_sequence_length=3,
                      do_classifier_free_guidance=True, num_videos_per_prompt=1):
        p = [prompt] if isinstance(prompt,str) else list(prompt)
        self.calls.append((p,device,max_sequence_length,do_classifier_free_guidance,num_videos_per_prompt))
        a = [2 if v == BRIGHT else 4 if v == RED else 3 for v in p]
        return tensor(np.tile(np.asarray(a)[:,None,None],(1,max_sequence_length,2))), None


class Scheduler:
    def set_timesteps(self, n, device):
        assert (n,device) == (20,'cuda')
        self.timesteps = list(range(n,0,-1))
        self.history = []

    def step(self, pred, t, x, return_dict):
        assert not return_dict and t == 20-len(self.history)
        y = x-pred-sum(self.history)*.125
        self.history.append(pred.clone())
        return (y,)


class Adapter(unittest.TestCase):
    def setUp(self):
        self.pipe = Pipeline()
        self.wan = NS(sch=Scheduler(), x0=tensor([1.,2.]), pipe=self.pipe,
                      text=[tensor(np.full((3,2),i)) for i in range(4)])
        self.args = NS(red_text=None, red_key=None, bright_prompt=BRIGHT)
        self.red = tensor(np.full((3,2),4))
        self.backend = g.WanBackend(self.wan,NS(torch=torch),self.red)

    def test_swap_restores_on_success_and_failure(self):
        m = self.wan
        seq = m.text
        for old in (seq,tuple(seq),dict(enumerate(seq)),tensor(seq)):
            m.text = old
            state = self.backend.start()
            def read(x,i,c):
                self.assertIs(m.sch,state[0])
                self.assertIs(type(m.text),type(old))
                self.assertEqual(c,2)
                return m.text[c]
            m.v = read
            np.testing.assert_array_equal(self.backend.velocity(state,0,4),self.red)
            self.assertIs(m.text,old)
            np.testing.assert_array_equal(self.backend.velocity(state,0,2),seq[2])
            def fail(x,i,c):
                np.testing.assert_array_equal(read(x,i,c),self.red)
                raise RuntimeError('prediction failed')
            m.v = fail
            with self.assertRaisesRegex(RuntimeError,'prediction failed'):
                self.backend.velocity(state,0,4)
            self.assertIs(m.text,old)
            np.testing.assert_array_equal(old[2],np.full((3,2),2))

    def test_cloned_history_and_restore(self):
        b = self.backend
        initial = b.start()
        self.assertFalse(np.shares_memory(initial[1],self.wan.x0))
        a = b.advance(initial,0,tensor([2,2]))
        fork = b.copy_state(a)
        self.assertFalse(np.shares_memory(a[1],fork[1]))
        self.assertFalse(np.shares_memory(a[0].history[0],fork[0].history[0]))
        b.advance(a,1,tensor([5,6]))
        self.assertEqual(len(fork[0].history),1)
        _, y = b.advance(fork,1,tensor([1,2]))
        np.testing.assert_array_equal(y,[-2.25,-2.25])
        self.assertIs(self.wan.sch,fork[0])
        restored = b.restore(np.asarray(y,dtype=float),y)
        self.assertIsInstance(restored,Tensor)
        self.assertEqual(restored.dtype,np.float32)
        np.testing.assert_array_equal(restored,y)
        np.testing.assert_array_equal(b.shift(tensor([1,2,3,4])),[3,4,1,2])

    def test_capture_batch_and_restore(self):
        original = Pipeline.encode_prompt
        with patch.dict(sys.modules,{'diffusers':NS(WanVACEPipeline=Pipeline)}):
            with g.capture_text(True,BRIGHT) as store:
                self.pipe.encode_prompt('not the target')
                self.assertFalse(store)
                actual,_ = self.pipe.encode_prompt(['white',BRIGHT],do_classifier_free_guidance=False)
                self.pipe.encode_prompt(BRIGHT)
            self.assertIs(Pipeline.encode_prompt,original)
            self.assertEqual(len(self.pipe.calls),4)
            self.assertEqual(self.pipe.calls[2],(['white',RED],'cpu',3,False,1))
            np.testing.assert_array_equal(actual[1],self.wan.text[2])
            actual[:] = 0  # captured positives must be independent
            self.pipe.text_encoder = None
            r, mode = g.plain_embedding(self.args,self.wan,torch,store)
            self.assertEqual(mode,'same_encoder')
            np.testing.assert_array_equal(r,self.red)
            with self.assertRaisesRegex(RuntimeError,'setup'):
                with g.capture_text(True,BRIGHT) as single:
                    self.pipe.encode_prompt(prompt=BRIGHT)
                    raise RuntimeError('setup')
            self.assertIs(Pipeline.encode_prompt,original)
            np.testing.assert_array_equal(single['red'],self.red[None])

    def test_live_encoder_and_rejections(self):
        def get(data): return g.plain_embedding(self.args,self.wan,torch,data)[0]
        np.testing.assert_array_equal(get({}),self.red)
        self.assertEqual(self.pipe.calls,[([p],'cpu',3,False,1) for p in (BRIGHT,RED)])
        self.pipe.text_encoder = None
        with self.assertRaises(ValueError): get({})
        bright = self.wan.text[2]
        with self.assertRaises(ValueError): get(dict(bright=bright+1,red=self.red))
        for bad in (bright,self.wan.text[3],self.red*np.nan,self.red[:,0]):
            with self.assertRaises(ValueError): get(dict(bright=bright,red=bad))
        self.wan.text[2] = bright[None]
        np.testing.assert_array_equal(get(dict(bright=bright,red=self.red)),self.red[None])
        with tempfile.TemporaryDirectory() as tmp:
            self.args.red_text = Path(tmp)/'text.npz'
            np.savez(self.args.red_text,ordinary=self.red)
            with self.assertRaises(ValueError): get({})
            self.args.red_key = 'ordinary'
            np.testing.assert_array_equal(get({}),self.red[None])


if __name__ == '__main__':
    unittest.main(verbosity=2)
