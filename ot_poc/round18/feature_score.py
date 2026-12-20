"""Offline oracle-reference identity diagnostics, one independent unit per input sequence."""
from score18 import *
from effects import raw,compare as compare_map
from scipy.stats import binomtest
from itertools import chain
OPT=read(R/'features.json')
CACHE=R/'features'
DST=T/'features'
def unit(x):
    return x/np.maximum(1.e-14,np.linalg.norm(x,axis=-1,keepdims=True))
def observations(s,features,kind,step):
    labels=np.load(folder(s)/'labels.npy')[::4]
    mass=np.stack([(labels==obj).reshape(5,16,16,28,16).sum((2,4)) for obj in NAME[s]],axis=1)
    assert mass.shape==(5,2,16,28)
    presence=mass.sum((2,3))
    good=(presence>0).all(1)
    assert good[0] and good.sum()>=2
    freq=mass/np.maximum(1,presence[:,:,None,None])
    x=features.reshape(5,448,-1).astype(np.float64)
    cosine=kind not in ['RGB','XY']
    if cosine:x=unit(x)
    mean=np.einsum('tak,tkd->tad',freq.reshape(5,2,-1),x)
    if cosine:mean=unit(mean)
    for idx in np.flatnonzero(good)[1:]:
        # First-frame annotated A/B prototypes. Later labels only determine the readout.
        if cosine:
            pred=mean[0]@x[idx].T
            sims=mean[0]@mean[idx].T
            same=float(np.diag(sims).mean())
            diff=float((sims[0,1]+sims[1,0])/2)
            gap=same-diff
        else:
            pred=-np.linalg.norm(mean[0,:,None,:]-x[idx][None],axis=-1)
            same=diff=gap=None
        res=compare_map((pred[0]-pred[1]).reshape(16,28),*mass[idx])
        yield dict(scene=s,group='dev' if s in D['sources'] else 'new',kind=kind,step=step,
           frame=int(idx*4),pixels_A=int(presence[idx,0]),pixels_B=int(presence[idx,1]),
           same=same,different=diff,gap=gap,AUC=res['auc'],separation=res['sel'])

def extract(s):
    v=raw(s)
    meta=read(CACHE/(s+'.json'))
    assert len(meta['features'])==6 and meta['nfe']==2
    for j,i in enumerate(OPT['steps']):
        assert digest(v[j,0])==meta['velocities'][j]
        for b in OPT['blocks']:
            path=CACHE/f'{s}_s{i}_b{b}.npy'
            assert sha(path.read_bytes())==meta['features'][path.name]
            feat=np.load(path)
            assert feat.shape==(5,16,28,1536)
            yield from observations(s,feat,'L'+str(b),i)
        vel=v[j,0].reshape(16,5,16,2,28,2).transpose(1,2,4,0,3,5)
        yield from observations(s,vel,'v00',i)
    x=load(folder(s)/'src.npy')[::4].reshape(5,16,16,28,16,3).mean((2,4))/255
    yield from observations(s,x,'RGB',None)
    xy=np.stack(np.mgrid[0:16,0:28],axis=-1)
    yield from observations(s,np.repeat(xy[None],5,0),'XY',None)

def main():
    scenes=D['sources']+HOLDS
    DST.mkdir(parents=True,exist_ok=True)
    obs=list(chain.from_iterable(extract(s) for s in scenes))
    mean=lambda v,k:float(np.mean([u[k] for u in v])) if v[0][k]!=None else None
    grouped=[];result=[]
    keys=list(dict.fromkeys((u['kind'],u['step']) for u in obs))
    assert len(keys)==10
    for kind,i in keys:
        for s in scenes:
            sel=[v for v in obs if v['scene']==s and v['kind']==kind and v['step']==i]
            grouped.append(dict(scene=s,group=sel[0]['group'],kind=kind,step=i,n=len(sel),
                 **{k:mean(sel,k) for k in ['same','different','gap','AUC']},last_auc=sel[-1]['AUC']))
        for group in ('dev','new','all'):
            sub=[v for v in grouped if v['kind']==kind and v['step']==i and (group=='all' or v['group']==group)]
            res=dict(kind=kind,step=i,group=group,n=len(sub),
                  **{k:mean(sub,k) for k in ['same','different','gap','AUC','last_auc']})
            if sub[0]['gap']!=None:
                res['positive']=sum(v['gap']>0 for v in sub)
                if i==OPT['primary']['step'] and kind=='L'+str(OPT['primary']['block']) and group=='all':
                    res['sign_p']=float(binomtest(res['positive'],sum(v['gap']!=0 for v in sub),.5).pvalue)
                    for ctrl in ('RGB','XY','v00'):
                        controls=[v for v in obs if v['kind']==ctrl and v['step']==(i if ctrl=='v00' else None)]
                        arr=[v['AUC']-mean([z for z in controls if z['scene']==v['scene']],'AUC') for v in sub]
                        res['delta_'+ctrl]=float(np.mean(arr))
                        res['wins_'+ctrl]=int(sum(x>0 for x in arr))
            result.append(res)
            if group=='all':print(res)
    save(DST/'frames.csv',obs)
    save(DST/'scenes.csv',grouped)
    save(DST/'totals.csv',result)
    costs=[read(CACHE/(s+'.json')) for s in scenes]
    assert len(grouped)==100
    write(DST/'summary.json',dict(primary=next(z for z in result if 'sign_p' in z),
        scenes=len(scenes),nfe=sum(u['nfe'] for u in costs),seconds=sum(u['seconds'] for u in costs),
        peak_mib=max(u['peak_mib'] for u in costs),verified_velocities=2*len(scenes),tensors=6*len(scenes)))
if __name__=='__main__':main()
