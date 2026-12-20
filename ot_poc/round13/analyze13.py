"""Audit inputs, true endpoints, text controls, weight coverage, and diagnostic mask groups."""
from pathlib import Path
import sys,argparse
import numpy as np
ROOT=Path(__file__).resolve().parent
E=ROOT.parent/'round11'
P=ROOT.parent/'round8'
sys.path.insert(0,str(P))
from signals import load,digest,sha,read,write,rows,save,C
PLAN=read(ROOT/'design.json')
O=ROOT/'results'
REPORT=ROOT/'report'
FROZEN=['W0','BU','BM','H','RU','stop']
NEW=PLAN['arms']
TESTS=[('BM','BU'),('H','BU'),('NU','BU'),('NM','NU'),('M4','BU'),('M4','BM'),('TK','BU'),('TK','BM'),('T0','TK'),('T0','BU')]
def cases():
    for seed in PLAN['seeds']:
        for s in PLAN['sources']:yield s,seed
def repo(s,k):return E/'results'/f'{s}_{k}'
def loc(s,k):return O/f'{s}_{k}'
def filename(s,k,a):return (loc(s,k) if a in NEW else repo(s,k))/(a+'.npy')
def src(s):return E/'inputs'/s
def arr(s,n):return np.load(src(s)/(n+'.npy'),allow_pickle=False)
def region_masks(s):
    labels=arr(s,'labels')
    t=arr(s,'roi')
    other=((labels//1000)==1)&~t
    return t,other,labels==0
def reduced(x):
    return x[::4].astype('float32').reshape(5,32,8,56,8).mean(axis=(2,4))
def psnr(error):
    return -10*np.log10(max(float(error),1e-30))
def mmean(x,m):
    return float(np.sum(x*m)/m.sum()) if m.any() else None
def prefix(s,k):
    folder=repo(s,k)
    doc=read(sorted(folder.glob('batch_*.json'))[-1])
    assert sha((folder/'cache.npz').read_bytes())==doc['cache']
    mask=region_masks(s)
    t,o,n=map(reduced,mask)
    out=dict(scene=s,seed=k,event=doc['k'],area_target=mask[0].mean(),area_other=mask[1].mean(),
        multiple=bool(mask[1].mean()>=.01))
    with np.load(folder/'cache.npz',allow_pickle=False) as z:
        w=np.repeat(np.repeat(z['mask'][0],2,axis=1),2,axis=2)
        assert w.shape==t.shape and digest(z['mask'])==doc['weights']
        for name,m in zip(['target','other','unmarked'],[t,o,n]):
            out['M2_'+name]=mmean(w.astype('float64')**2,m)
            out['area_anchor_'+name]=float(m.mean())
        for i in range(len(doc['support'])):
            e=np.square(z['d'+str(i)].astype('float64')).sum(axis=1)[0]
            for name,m in zip(['target','other','unmarked'],[t,o,n]):
                out[f'e{i}_{name}']=np.sum(m*e)/e.sum()
                if i==doc['k']:out[f'ek_{name}']=np.sum(m*e)/e.sum()
    return out

def pix(s,k,a,reference,x,mask):
    f=filename(s,k,a)
    y=load(f)
    fp=digest(y)
    assert read(f.with_suffix('.json'))['rgb']==fp
    folder=ROOT/'metrics'
    folder.mkdir(exist_ok=True)
    key=sha((sha(Path(__file__).read_bytes())+fp+digest(x)+digest(reference)+''.join(map(digest,mask))).encode())
    p=folder/(key+'.json')
    if p.exists():return read(p)
    t,o,n=mask
    r=C(y)-C(x)
    g=C(y)-C(reference)
    rgb=(y.astype('float64')-x)/255.
    er=np.square(rgb).mean(-1)
    g0=g[t].mean()
    other=g[o].mean() if o.any() else None
    delta=np.array([a[m].mean() for a,m in zip(r,t)])
    row=dict(rgb=fp,G=g0,R=r[t].mean(),other_G=other,other_R=r[o].mean() if o.any() else None,
        other_area=o.mean(),selectivity=g0-other if other is not None else None,
        unmarked_G=g[n].mean(),unmarked_B=np.abs(r[n]).mean(),B=abs(r[~t]).mean(),
        B_white=abs(g[~t]).mean(),B_pos=np.maximum(r[~t],0.).mean(),B_neg=np.maximum(-r[~t],0.).mean(),
        MAE=abs(rgb[~t]).mean(),PSNR=psnr(er[~t].mean()),fg_PSNR=psnr(er[t].mean()),
        flicker=abs(np.diff(delta)).mean(),positive_frames=int((delta>0).sum()))
    write(p,row)
    return row
def make_case(s,k,partial):
    regs=region_masks(s)
    x=arr(s,'src')
    out={}
    for a in FROZEN+NEW:
        f=filename(s,k,a)
        if partial and not f.with_suffix('.json').exists():continue
        w='N0' if a.startswith('N') else 'W0'
        z=pix(s,k,a,load(filename(s,k,w)),x,regs)
        good=z['PSNR']>=15 if w==a else out[w]['PSNR']>=15
        score=bool(z['R']>0 and z['G']>=.05)
        multi=z['other_area']>=.01
        err=bool(multi and z['other_G']>z['G'] and z['other_G']>=.05)
        lab=read(f.with_suffix('.json'))
        out[a]=dict(scene=s,seed=k,arm=a,white=w,privileged=a in ('TK','T0'),
            event=lab.get('neutral_k',lab.get('cut',lab.get('k'))) if a not in ('W0','N0') else None,
            quality=bool(good),edit=score,success=bool(good and score),
            multiple=bool(multi),wrong=err,**z)
    return out
def test(s,k,record):
    for a,b in TESTS:
        if a not in record or b not in record:continue
        u,v=record[a],record[b]
        ok=bool(u['success'] and v['success'] and u['white']==v['white'] and abs(u['G']/v['G']-1)<=.05+1e-12)
        yield dict(scene=s,seed=k,a=a,ctrl=b,privileged=u['privileged'] or v['privileged'],
            same_reference=u['white']==v['white'],matched=ok,gain_recovered=u['success'] and not v['success'],
            success_lost=v['success'] and not u['success'],B_rel=u['B']/v['B']-1,unmarked_rel=u['unmarked_B']/v['unmarked_B']-1,
            **{'d'+n:u[n]-v[n] if v[n] is not None else None for n in ['G','R','B','other_G','selectivity','MAE','PSNR','fg_PSNR','flicker','unmarked_B']})
def describe(video):
    for a in FROZEN+NEW:
        v=[u for u in video if u['arm']==a]
        if not v:continue
        multi=[u for u in v if u['multiple']]
        h={s:sum(u['success'] for u in v if u['scene']==s) for s in PLAN['sources']}
        yield dict(arm=a,n=len(v),privileged=v[0]['privileged'],quality=sum(u['quality'] for u in v),
            edit=sum(u['edit'] for u in v),success=sum(u['success'] for u in v),
            scenes2=sum(n>=2 for n in h.values()),multiple=len(multi),
            wrong=sum(u['wrong'] for u in multi),target_lags=sum(u['selectivity']<0 for u in multi),
            **{n:float(np.mean([u[n] for u in v])) for n in ['G','R','B','unmarked_B','MAE','PSNR','fg_PSNR','flicker']},
            selectivity=float(np.mean([u['selectivity'] for u in multi])) if multi else None)
def run(partial=False):
    dest=ROOT/'progress' if partial else REPORT
    dest.mkdir(exist_ok=True)
    scores=[];plots=[];pairs=[];bills=[]
    for s,k in cases():
        old=repo(s,k)
        if partial and not (old/'stop.json').is_file():continue
        print('scoring',s,k,flush=True)
        plots.append(prefix(s,k))
        data=make_case(s,k,partial)
        scores.extend(data.values())
        pairs.extend(test(s,k,data))
        for f in sorted(loc(s,k).glob('*.json')):
            v=read(f)
            kind='prefix' if f.name.startswith('batch') else 'alias' if v.get('copy_of') else 'replay' if f.stem in ('BMcheck','NU_REPLAY') else 'new'
            bills.append(dict(scene=s,seed=k,name=f.stem,kind=kind,nfe=v['nfe'],seconds=v['seconds'],peak_mib=v['peak_mib']))
    group=list(describe(scores))
    for n,obj in [('videos',scores),('maps',plots),('pairs',pairs),('costs',bills),('totals',group)]:
        if obj:save(dest/(n+'.csv'),obj)
    if bills:
        result=dict(new=sum(x['kind']=='new' for x in bills),replay=sum(x['kind']=='replay' for x in bills),
            aliases=sum(x['kind']=='alias' for x in bills),nfe=sum(x['nfe'] for x in bills),
            seconds=sum(x['seconds'] for x in bills),peak_mib=max(x['peak_mib'] for x in bills))
        write(dest/'summary.json',result)
        print(result)
    for z in group:
        print(z['arm'],z['n'],z['quality'],z['success'],z['wrong'],round(z['G'],3),round(z['B'],4))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--partial',action='store_true')
    run(p.parse_args().partial)
