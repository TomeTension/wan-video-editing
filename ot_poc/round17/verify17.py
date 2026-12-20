"""Recompute swapping, background, intervention settings and accounting independently."""
from score17 import *
import math
def close(x,y):
    assert math.isclose(float(x),float(y),rel_tol=1e-7,abs_tol=2e-8),(x,y)
def redness(v):
    x=v.astype(float)/255.
    return x[...,0]-(x[...,1]+x[...,2])*.5
def verify():
    data=rows(T/'videos.csv')
    main={(v['scene'],v['arm']):v for v in data}
    assert len(main)==len(data)==len(SCENES)*(len(ARMS)+len(CONTROLS))
    assert len(rows(T/'frames.csv'))==17*len(data)
    outcomes=rows(T/'binding.csv')
    assert len(outcomes)==15
    stamps=set()
    caps=[]
    for s in SCENES:
        x=np.load(OLD/'inputs'/s/'src.npy')
        lab=np.load(OLD/'inputs'/s/'labels.npy')
        vae=arr(s,42,'VAE')
        A,B=NAMES[s]
        pix={}
        p=OUT/s
        ref=read(P/'round15'/'results'/'main'/(s+'.json'))
        raw=read(next(p.glob('common_*.json')))
        assert len(raw['source_v'])==20 and raw['nfe']==21
        with np.load(p/'masks.npz') as w,np.load(P/'round15'/'report'/'maps'/f'main_{s}.npz') as v:
            for tag,val in [('M','MA'),('swap','MB')]:
                np.testing.assert_array_equal(w[tag],v[val].astype(np.float32))
            assert np.array_equal(w['shift'],np.roll(w['M'],28,-1))
            assert np.array_equal(np.sort(w['M'].ravel()),np.sort(w['p_only'].ravel()))
            close(w['position'].astype(float).mean(),w['M'].astype(float).mean())
            assert not w['zero'].any()
        for arm in ARMS+CONTROLS:
            u=main[s,arm]
            y=rgb(s,arm)
            pix[arm]=redness(y)
            if arm in ARMS:
                rec=read(p/(arm+'.json'))
                stamps.add(rec['stamp'])
                assert rec['text']==ref['embeddings'] and rec['prior']==ref['file']
                for key in ('noise','source','control','latent'):assert rec[key]==ref[key]
                assert rec['gate_hash']==raw['masks'][rec['gate']]
                assert rec['cue']==(2 if arm=='TextB' else 1 if arm in ('TextA','Instance') else 3)
                assert len(rec['trace'])==20 and rec['nfe']==(0 if arm=='Q0' else 38)
                assert rec['standalone']==(0 if arm=='Q0' else 60 if rec['gate']=='off' else 68)
                if arm=='Q0':np.testing.assert_array_equal(vae,y)
                for t in rec['trace']:
                    assert t['post']<=t['pre']+1e-6 and t['dt']<0
                    if rec['lam']==0:close(t['pre'],t['post'])
                    close(t['a'],min(t['ratio'],rec['cap']) if rec['cap'] is not None else 1.)
                    if arm=='Full':caps.append(t['a'])
            target,foil=(B,A) if arm in ('TextB','Swap') else (A,B)
            assert int(u['target'])==target and int(u['foil'])==foil
            fg=lab==target
            pg=pix[arm]-redness(vae)
            pr=pix[arm]-redness(x)
            g=pg[fg].mean();r=pr[fg].mean()
            close(u['R'],r);close(u['G'],g)
            close(u['B'],np.abs(pr[~fg]).mean())
            close(u['margin'],g-pg[lab==foil].mean())
            psnr=-10*np.log10(np.square((y[~fg].astype(float)-x[~fg])/255.).mean())
            close(psnr,u['PSNR'])
            rivals=[pg[lab==idx].mean() for idx in np.unique(lab) if 1000<=idx<2000 and
                    idx!=target and (idx==foil or (lab==idx).mean()>=.01)]
            assert (u['joint']=='True')==(r>0 and g>=.05 and psnr>=15 and g-max(rivals)>=.02)
        for test,aa,bb in [('gated','Full','Swap'),('text','TextA','TextB'),('same','A','A')]:
            diff=pix[aa]-pix[bb]
            value=.5*(diff[lab==A].mean()-diff[lab==B].mean())
            r=next(u for u in outcomes if u['scene']==s and u['kind']==test)
            close(value,r['Binding'])
    assert len(stamps)==1
    n=read(T/'summary.json')
    assert n['new']==65 and n['zero']==5 and n['nfe']==5*(21+38*13)
    cost=rows(T/'costs.csv')
    close(sum(float(u['seconds']) for u in cost),n['seconds'])
    assert sum(int(u['nfe']) for u in cost)==n['nfe']
    print('OK paired gains on native RGB, VAE, joint flags, histogram and map identities')
    print('OK source reuse, shared prefixes, factors, proximal contraction and cost')
    print('Full mean a',np.mean(caps),'at cap',sum(v==1.5 for v in caps))
if __name__=='__main__':verify()
