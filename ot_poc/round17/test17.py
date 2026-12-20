"""Algebra-only tests and equality to prior maps. No generation or evaluation labels."""
from binding import *

def test():
    for s in D['sources']:
        p=ROOT.parent/'round15'
        raw=np.load(p/'results'/'main'/(s+'.npy'))
        t=json.loads((p/'design.json').read_text(encoding='utf8'))['records'][s][1]
        g=build(raw,'right' if 'right' in t else 'left')
        with np.load(p/'report'/'maps'/f'main_{s}.npz') as ref:
            np.testing.assert_allclose(g['M'],ref['MA'],rtol=1.e-10,atol=1.e-10)
            np.testing.assert_allclose(g['swap'],ref['MB'],rtol=1.e-10,atol=1.e-10)
        for key in ['p_only','shift']:
            np.testing.assert_array_equal(np.sort(g[key].ravel()),np.sort(g['M'].ravel()))
        assert np.isclose(g['position'].mean(),g['M'].mean())
    print('OK five primary R15 maps, opposite maps, shifts and mass controls')
    x=torch.tensor([1.,0.,3.])
    f=torch.ones_like(x)
    d=torch.tensor([.1,1.,2.])
    w=torch.tensor([0.,1.,.2])
    raw=x-.25*(f+D['eta']*w*d)
    y,info=step(x,f,d,w,-.25,None,2.)
    torch.testing.assert_close(y,raw/(1.+.5*(1.-w)**2))
    torch.testing.assert_close(y-raw+.5*((1.-w)**2)*y,torch.zeros_like(y))
    assert y[1]==raw[1] and abs(y[0])<abs(raw[0]) and info['pre']>info['post']
    z=torch.zeros_like(x)
    y,info=step(z,z,d,z,-.25,2.,2.)
    assert torch.equal(y,z)
    y,info=step(x,f,d,torch.ones_like(x),-.25,2.,2.)
    torch.testing.assert_close(y,x-.25*(f+D['eta']*d))
    w=torch.full_like(x,.0625)
    for cap in (1.5,2.):
        y,info=step(z,z,d,w,-.25,cap,0.)
        assert info['a']==cap
        torch.testing.assert_close(y,-.25*D['eta']*cap*w*d)
    assert spec('C')[2]==0 and spec('D')[1] is None and spec('B')[1:3]==(None,0.)
    assert spec('TextB')[-1]==2 and spec('Instance')[-1]==1 and spec('Swap')[-1]==3
    print('OK proximal optimum, soft compensation caps, hard masks, zero drive, factors')
if __name__=='__main__':test()
