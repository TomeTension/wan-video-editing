"""Independent pixel, pairing, numerical and cost checks for R16. --partial checks completed blocks only."""
from score16 import *
from collections import Counter

def red(x):
    a=x.astype(np.float64)/255.
    return a[...,0]-.5*(a[...,1]+a[...,2])
def close(x,y,tol=2e-8):
    assert abs(float(x)-float(y))<tol,(x,y)
def ok(x):
    assert x in ['True','False']
    return x=='True'
def check(partial=False):
    folder=ROOT/'progress' if partial else T
    values=rows(folder/'videos.csv')
    v={(u['scene'],int(u['seed']),u['arm']):u for u in values}
    assert len(v)==len(values)
    archived={(u['scene'],int(u['seed']),u['arm']):u for u in rows(OLD/'report/videos.csv',ref='source')}
    tracked=rows(folder/'instances.csv')
    byid={(u['scene'],int(u['seed']),u['arm'],int(u['id'])):u for u in tracked}
    seen=0
    for (s,k,a),u in v.items():
        x=load(OLD/'inputs'/s/'src.npy')
        y=arr(s,k,a)
        z=arr(s,k,REF[a])
        lab=np.load(OLD/'inputs'/s/'labels.npy')
        t=np.load(OLD/'inputs'/s/'roi.npy')
        assert digest(y)==u['rgb'] and u['zero']==REF[a]
        R=red(y)-red(x);G=red(y)-red(z)
        g=float(G[t].mean());r=float(R[t].mean())
        psnr=-10*np.log10(np.square((y[~t].astype(np.float64)-x[~t])/255.).mean())
        close(r,u['R']);close(g,u['G']);close(psnr,u['PSNR'])
        close(abs(R[~t]).mean(),u['B'])
        close(r-g,v[s,k,REF[a]]['R'])
        close(u['zero_psnr'],v[s,k,REF[a]]['PSNR'])
        other=(lab>=1000)&(lab<2000)&~t
        strong=other.mean()>=.01 and float(G[other].mean())>g and G[other].mean()>=.05
        large=[];all_g=[]
        for idx in np.unique(lab[other]):
            region=lab==idx
            o=byid[s,k,a,int(idx)]
            close(G[region].mean(),o['G']);close(R[region].mean(),o['R'])
            all_g.append(G[region].mean())
            if region.mean()>=.01:large.append(all_g[-1])
            seen+=1
        effective=r>0 and g>=.05
        eligible=effective and float(u['zero_psnr'])>=15.
        joint=effective and psnr>=15.
        assert ok(u['joint'])==(joint and all(g-q>=.02 for q in large))
        assert ok(u['joint_all'])==(joint and all(g-q>=.02 for q in all_g))
        assert ok(u['wrong'])==bool(strong) and ok(u['success'])==eligible
        if a in D['reuse']:
            orig=archived[s,k,a]
            for metric in ('R','G','SSIM','PSNR','MAE','B','flicker'):
                close(u[metric],orig[metric])
            assert orig['success']==u['success']
        else:
            meta=read(file(s,k,a).with_suffix('.json'))
            ref=read(file(s,k,'BU').with_suffix('.json'))
            assert meta['source']==ref['source'] and meta['text']==ref['text'][:3]
            assert meta['control']==ref['control']
            if a!='VAE':assert meta['noise']==ref['noise']
            if a=='ResidualM':assert meta['gate']==ref['weights']
            if a in ('Residual','ResidualM','Dual'):
                trace=meta['trace']
                assert len(trace)==20 and [z['i'] for z in trace]==list(range(20))
                close(sum(z['dt'] for z in trace),-trace[0]['sigma'])
                assert all(z['dt']<0 and z['drive']<=z['d']+1e-5 and np.isfinite(z['linf']) for z in trace)
                close(trace[0]['feedback'],0.)
                assert meta['latent']==read(file(s,k,'VAE').with_suffix('.json'))['latent']
    assert len(byid)==len(tracked)==seen
    print('OK',len(v),'score rows, R11 replay metrics, per-car checks',seen,flush=True)
    zero=read(OUT/'k00_42'/'zero.json')
    assert zero['steps']==20 and zero['exact'] and zero['rgb']==v['k00',42,'VAE']['rgb']
    for u in rows(folder/'totals.csv'):
        group=[item for item in values if item['arm']==u['arm']]
        assert len(group)==int(u['n'])
        for k in EVENTS:assert sum(ok(r[k]) for r in group)==int(u[k])
        for k in METRICS:
            if u[k]:close(u[k],np.mean([float(r[k]) for r in group if r[k]]))
    for row in rows(folder/'pairs.csv'):
        s=row['scene'];k=int(row['seed'])
        a=v[s,k,row['a']];b=v[s,k,row['b']]
        close(float(a['B'])/float(b['B'])-1,row['B_rel'])
        matched=ok(a['success']) and ok(b['success']) and .95-1e-12<=float(a['G'])/float(b['G'])<=1.05+1e-12
        assert matched==ok(row['matched'])
    print('OK eta=0, aggregate counts and strength comparisons',flush=True)
    if not partial:
        info=read(folder/'summary.json')
        cost=rows(folder/'costs.csv')
        assert Counter(r['item'] for r in cost)==Counter({'prep':28,'zero':1,'VAE':7,
                'Direct':21,'Residual':21,'ResidualM':21,**{a:7 for a in CONTROL}})
        assert sum(int(r['nfe']) for r in cost)==info['nfe']==21*(40+60+38)+20+7*260
        assert len(v)==182 and info['cases']==21 and info['new']==105
        close(info['seconds'],sum(float(r['seconds']) for r in cost))
        assert len(set(r['stamp'] for r in cost))==1
        print('OK all 70 core outputs, 35 controls, 1 zero replay, 4738 calls')
if __name__=='__main__':
    check('--partial' in sys.argv)
