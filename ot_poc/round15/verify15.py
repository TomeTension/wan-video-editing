"""Independent algebra, archive and rank checks, with all five visible pairs retained."""
from score15 import *
from signals import rows
from scipy.stats import rankdata

def main():
    assert compare(np.array([0.,0.,1.]),np.array([1.,0.,1.]),np.array([0.,1.,0.]))['auc']==.75
    assert compare(np.ones(2),np.array([1.,0.]),np.array([0.,1.]))['auc']==.5
    assert compare(np.arange(2),np.ones(2),np.zeros(2))['auc'] is None
    print('OK ties, reversed groups and missing controls')
    table=rows(T/'selectivity.csv')
    all_probes=rows(T/'costs.csv')
    assert len(all_probes)==22 and sum(int(z['nfe']) for z in all_probes)==176
    assert len(set((z['mode'],z['scene']) for z in all_probes))==22
    for u in all_probes:
        scene,mode=u['scene'],u['mode']
        f=ROOT/'results'/mode/(scene+'.npy')
        m=read(f.with_suffix('.json'))
        x=np.load(R11/'inputs'/scene/'src.npy')
        if mode=='mirror':x=x[:,:,::-1]
        assert digest(x)==m['source'] and len(set(m['embeddings']))==4
        if mode=='balanced':
            assert sorted(m['words'][1].split())==sorted(m['words'][2].split())
        cfg=read(ROOT/'results'/'init'/'setup.json')
        assert [int(np.argmin(np.abs(np.asarray(cfg['sigmas'])-sig))) for sig in D['sigma']]==m['steps']
        v=np.load(f).astype(np.float64)
        if mode=='mirror':v=v[...,::-1]
        p=v[:,3]-v[:,0]
        q=v[:,1]-v[:,2]
        u=(p+q)/2
        w=(p-q)/2
        a,b=[np.sum(c*c,axis=(0,1)) for c in (u,w)]
        signed=(a-b)/(a+b+D['eps']*.5)
        energy=2*(a+b)
        r=energy/(energy+np.median(energy))
        with np.load(T/'maps'/f'{mode}_{scene}.npz') as z:
            np.testing.assert_allclose(signed,z['s'],atol=1e-12)
            for key,sign in [('MA',1),('MB',-1)]:
                np.testing.assert_allclose(z[key],r*np.clip(sign*signed/D['tau'],0,1),atol=1e-12)
            assert not np.count_nonzero(z['MA']*z['MB'])
            lab=np.load(R11/'inputs'/scene/'labels.npy')[::4]
            for row in table:
                if (row['mode'],row['scene'],row['map'])!=(mode,scene,'M'):continue
                A,B=IDS[scene]
                if row['requested']=='B':A,B=B,A
                fg=lab==A
                if row['pool']=='all':neg=(lab//1000==1)&~fg
                elif row['pool']=='pair':neg=lab==B if B is not None else np.zeros_like(fg)
                else:neg=lab==0
                raw=z['M'+row['requested']].repeat(8,1).repeat(8,2)
                if not neg.any():
                    assert row['auc']=='' and row['sel']==''
                    continue
                pos=raw[fg];other=raw[neg]
                n=len(pos)
                ranks=rankdata(np.concatenate((pos,other)))[:n].sum()
                roc=(ranks-n*(n+1)/2)/(n*len(other))
                assert abs(float(row['auc'])-roc)<1e-10
                assert abs(float(row['sel'])-(pos.mean()-other.mean()))<1e-10
    print('OK 22 probe sets, text balance, pixels, sigma, Shapley differences and independent rank-sum AUROC')
    cases=[v for v in table if v['scene'] in MULTI and v['pool']=='pair']
    def vec(mode,target,mp,key):
        return np.array([float(next(r[key] for r in cases if (r['scene'],r['mode'],r['requested'],r['map'])==
                        (s,mode,target,mp))) for s in MULTI])
    rng=np.random.default_rng(20261220)
    groups=rng.integers(0,5,size=(10000,5))
    out=[]
    for mode,target in [('main','A'),('reverse','B'),('balanced','A'),('mirror','A')]:
        for key in ['auc','sel']:
            a=vec(mode,target,'M',key)
            for ctrl in ('mean','legacy','position','energy','individual'):
                arr=a if ctrl=='mean' else a-vec(mode,target,ctrl,key)
                lo,hi=np.quantile(arr[groups].mean(axis=1),[.025,.975])
                omit=(arr.sum()-arr)/4
                out.append(dict(mode=mode,requested=target,value=key,against=ctrl,mean=arr.mean(),
                                lo=lo,hi=hi,omit_min=omit.min(),omit_max=omit.max()))
    save(T/'sensitivity.csv',out)
    print('OK source-level bootstrap and leave-one-out checks')
if __name__=='__main__':main()
