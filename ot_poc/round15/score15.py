"""Offline map evaluation on visible MOTS pixels. Do not infer binding from sign algebra."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parent
R11=ROOT.parent/'round11'
sys.path.insert(0,str(ROOT.parent/'round8'))
from signals import save,read,write,digest,sha

D=read(ROOT/'design.json')
IDS=read(ROOT/'evaluation.json')
T=ROOT/'report'
MULTI=list(D['multi'])

def count(x):
    return x[::4].reshape(5,32,8,56,8).sum((2,4)).astype(float)

def compare(score,t,o):
    # Exact ROC integral over ranks. The two populations can share cells.
    assert t.sum()>0 and score.shape==t.shape==o.shape
    a=float((score*t).sum()/t.sum())
    if o.sum()==0:
        return dict(target=a,other=None,sel=None,auc=None)
    b=float((score*o).sum()/o.sum())
    fg=(t+o)>0
    _,idx=np.unique(score[fg],return_inverse=True)
    w=np.bincount(idx,weights=t[fg])
    z=np.bincount(idx,weights=o[fg])
    auc=float(w@(np.cumsum(z)-.5*z)/(w.sum()*z.sum()))
    return dict(target=a,other=b,sel=a-b,auc=auc)

def common_energy(d):
    power=(d*d).sum(1).reshape(2,5,16,2,28,2).sum((3,5))
    probs=power/np.maximum(1e-20,power.sum((1,2,3),keepdims=True))
    g=np.minimum(1.,np.sqrt(probs[0]*probs[1])*probs[0].size)
    return g.repeat(2,axis=1).repeat(2,axis=2)

def attribution(raw):
    v0,va,vb,v11=(raw[:,i].astype(np.float64) for i in range(4))
    p=v11-v0
    q=va-vb
    inter=v11-va-vb+v0
    phi_a=.5*((va-v0)+(v11-vb))
    phi_b=.5*((vb-v0)+(v11-va))
    dot=lambda x,y:(x*y).sum((0,1))
    np.testing.assert_allclose(dot(p,q),dot(phi_a,phi_a)-dot(phi_b,phi_b),atol=1e-10)
    np.testing.assert_allclose(phi_a+phi_b,p,atol=1e-12)
    e=dot(p,p)+dot(q,q)
    s=2*dot(p,q)/(e+D['eps'])
    assert np.all(np.abs(s)<=1+1e-12)
    med=float(np.median(e))
    rel=e/np.maximum(1e-30,e+med)
    weight=lambda x:rel*np.clip(x/D['tau'],0.,1.)
    data=dict(s=s,MA=weight(s),MB=weight(-s),energy=common_energy(p),
              dA=common_energy(va-v0),dB=common_energy(vb-v0),reliable=rel)
    info=[]
    norm=lambda u:float(np.sqrt(np.sum(u*u)))
    for tag,pos in (('i9',0),('i15',1),('stack',slice(None))):
        a,b,r=map(lambda x:norm(x[pos]),[p,q,inter])
        info.append(dict(state=tag,p=a,q=b,r=r,q_p=b/(a+D['eps']),r_p=r/(a+D['eps']),
                         energy_median=med,cos_pq=float((p[pos]*q[pos]).sum()/(a*b+D['eps']))))
    return data,info

def run():
    T.mkdir(exist_ok=True)
    (T/'maps').mkdir(exist_ok=True)
    scores=[];directions=[];cost=[];ind=[];stable=[]
    for mode in D['variants']:
        for scene in (D['records'] if mode=='main' else MULTI):
            p=ROOT/'results'/mode/(scene+'.npy')
            rec=read(p.with_suffix('.json'))
            assert rec['file']==sha(p.read_bytes()) and rec['mode']==mode and rec['scene']==scene
            assert rec['steps']==[9,15] and rec['nfe']==8
            if mode!='mirror':
                x0=read(ROOT/'results'/'main'/(scene+'.json'))
                assert rec['states']==x0['states'] and rec['control']==x0['control']
            data,diag=attribution(np.load(p,allow_pickle=False))
            if mode=='mirror':
                data={k:v[:,:,::-1].copy() for k,v in data.items()}
            base=R11/'results'/(scene+'_42')
            with np.load(base/'cache.npz',allow_pickle=False) as z:
                old=z['mask']
            assert digest(old)==read(base/'BU.json')['weights']
            data['legacy']=old.reshape(5,16,28).repeat(2,axis=1).repeat(2,axis=2)
            key=dict(mode=mode,scene=scene)
            directions.extend(dict(**key,**u) for u in diag)
            cost.append(dict(**key,**{k:rec[k] for k in ('nfe','seconds','peak_mib','finished')}))
            a,b=IDS[scene]
            lab=np.load(R11/'inputs'/scene/'labels.npy')
            A=lab==a
            B=lab==b if b is not None else np.zeros_like(A)
            assert np.array_equal(A,np.load(R11/'inputs'/scene/'roi.npy'))
            other=(lab//1000==1)&~A
            assert (other.mean()>=.01)==(scene in MULTI)
            assert (not other.any()) if b is None else B.sum()==np.bincount(lab[other]).max()
            x=np.broadcast_to((np.arange(56,dtype=float)+.5)/56,(5,32,56))
            if scene in MULTI:
                data['position']=x if scene in ('k00','k09') else 1-x
            np.savez_compressed(T/'maps'/f'{mode}_{scene}.npz',**data)
            for target,fg,foil,rest in [('A',A,B,other),('B',B,A,(lab//1000==1)&~B)]:
                t=count(fg)
                if t.sum()==0:continue
                selector=dict(M=data['M'+target],signed=data['s']*(1 if target=='A' else -1),
                              energy=data['energy'],individual=data['d'+target],legacy=data['legacy'])
                if scene in MULTI:
                    selector['position']=data['position'] if target=='A' else 1.-data['position']
                for name,v in selector.items():
                    for pool,neg in [('all',rest),('pair',foil),('unlabelled',lab==0)]:
                        o=count(neg)
                        scores.append(dict(**key,main_group=scene in MULTI,requested=target,map=name,
                                           pool=pool,pos=int(t.sum()),neg=int(o.sum()),**compare(v,t,o)))
                    if name=='M':
                        for oid in np.unique(lab[rest]):
                            o=count(lab==oid)
                            ind.append(dict(**key,requested=target,other_id=int(oid),n=int(o.sum()),**compare(v,t,o)))
            if mode!='main':
                with np.load(T/'maps'/f'main_{scene}.npz') as z:
                    for m in ('s','MA','MB'):
                        a0,b0=z[m],data[m]
                        stable.append(dict(**key,map=m,correlation=np.corrcoef(a0.ravel(),b0.ravel())[0,1],
                                    cosine=float((a0*b0).sum()/max(1e-20,np.linalg.norm(a0)*np.linalg.norm(b0))),
                                    mean_abs=float(abs(a0-b0).mean())))
    macro=[]
    for mode,target,mp,pool in sorted({(v['mode'],v['requested'],v['map'],v['pool']) for v in scores}):
        z=[v for v in scores if v['scene'] in MULTI and (v['mode'],v['requested'],v['map'],v['pool'])==(mode,target,mp,pool)]
        assert len(z)==5 and all(u['auc'] is not None for u in z)
        macro.append(dict(mode=mode,requested=target,map=mp,pool=pool,n=len(z),
                         **{k:float(np.mean([u[k] for u in z])) for k in ['target','other','sel','auc']},
                         wins=sum(u['sel']>0 for u in z)))
    def get(tab,mode,t,s=None):
        return next(v for v in tab if v['mode']==mode and v['requested']==t and v['map']=='M'
                    and v['pool']=='pair' and (s is None or v['scene']==s))
    forward=get(macro,'main','A')
    reverse=get(macro,'reverse','B')
    dual=sum(get(scores,'main','A',s)['sel']>0 and get(scores,'reverse','B',s)['sel']>0 for s in MULTI)
    go=dual>=3 and min(forward['sel'],reverse['sel'])>0 and min(forward['auc'],reverse['auc'])>.5
    for name,data in [('selectivity',scores),('by_instance',ind),('directions',directions),('stability',stable),
                      ('macro',macro),('costs',cost)]:
        save(T/(name+'.csv'),data)
    assert len(set(read(f.with_suffix('.json'))['stamp'] for f in (ROOT/'results').glob('*/*.npy')))==1
    allcost={m:sum(r['nfe'] for r in cost if r['mode']==m) for m in D['variants']}
    assert list(allcost.values())==[56,40,40,40]
    out=dict(main_A=forward,reworded_B=reverse,dual=dual,binding_screen=go,nfe=sum(allcost.values()),
             by_mode=allcost,seconds=sum(r['seconds'] for r in cost),peak_mib=max(r['peak_mib'] for r in cost))
    write(T/'summary.json',out)
    print(json.dumps(out,indent=2))

if __name__=='__main__':run()
