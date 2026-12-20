"""Audit the six new R12 policies relative to the R10 controls at the same seed."""
from pathlib import Path
import sys
import numpy as np
BASE=Path(__file__).resolve().parent
TEN=BASE.parent/'round10'
sys.path.insert(0,str(TEN))
from assess import (Scene,read,write,rows,save,digest,compare,load,source,result,reason,common)
from signals import sha
T=BASE/'report'
PLAN=read(BASE/'design.json')
NEW=PLAN['phases'][1]['arms']
SCENES=PLAN['phases'][1]['sources']
SEED=PLAN['phases'][1]['seeds'][0]
CTRL=['BU','BM','H','RU']
def path(s,a):
    folder=result(TEN if a in CTRL else BASE,s,SEED)
    return folder/(a+'.npy')
def avg(v,k):return np.mean([x[k] for x in v]) if v else None
def triples(s,values,pts,q,ref):
    for a in NEW+['H','BM','RU']:
        for b in ['BU','BM','H']:
            if a==b:continue
            u=values[a][ref];w=values[b][ref]
            status=reason(q,pts,a,b)
            yield dict(scene=s,seed=SEED,a=a,ctrl=b,ref=ref,matched=status=='matched',reason=status,
                triple=bool(q.eligible and common(pts,[a,b,'BU'])),Ga=u['G'],Gb=w['G'],Ba=u['B'],Bb=w['B'],
                **compare(u,w))
def run():
    scores=[];pairs=[];steps=[];ledger=[];scene_diffs=[]
    for s in SCENES:
        base=source(TEN,s);old=result(TEN,s,SEED);out=result(BASE,s,SEED)
        print('Reading',s,flush=True)
        q=Scene(base/'src.npy',old/'W0.npy',base/'roi.npy',old/'stop.npy')
        values={};pts={}
        prior=read(old/'H.json')
        k=prior['k']
        for a in CTRL+NEW:
            f=path(s,a);z=read(f.with_suffix('.json'));y=load(f)
            assert digest(y)==z['rgb'] and (z['scene'],z['seed'],z['k'])==(s,SEED,k)
            assert all(z[t]==prior[t] for t in ('control','noise','weights','branch_input','source'))
            fp=z['rgb'];pts[a]=q.point(y,a,z.get('q',1))
            data=values[a]=q.cached(y,TEN/'metrics' if a in CTRL else BASE/'metrics',fp)
            for ref,v in data.items():
                scores.append(dict(scene=s,seed=SEED,arm=a,ref=ref,k=k,psnr=q.psnr,success=q.eligible and pts[a].success(),
                    rgb=fp,standalone=z['standalone'],path=f.relative_to(BASE.parent).as_posix(),
                    **{u:x for u,x in v.items() if u!='per_frame'}))
            if a not in NEW:continue
            assert z['standalone']==(80-k if a in ['A','D','X'] else 60 if a=='F25' else 63 if a=='P3' else 61)
            assert z['nfe']==sum(2+int(r['c'])+int(r['d']) for r in z['steps'] if r['i']>k)
            assert [v['i'] for v in z['steps']]==list(range(k,20))
            if a=='P3':assert [v['i'] for v in z['steps'] if v['c']]==[k,k+5,k+10]
            for r in z['steps']:
                if 'norm_error' in r or 'alpha' in r:
                    if 'norm_error' in r:assert max(r['norm_error']+r['angle_error'])<1e-5
                    for j in range(5):
                        steps.append(dict(scene=s,arm=a,i=r['i'],latent_frame=j,**{t:v[j] for t,v in r.items() if isinstance(v,list)}))
        for r in ['source','white']:
            pairs.extend(triples(s,values,pts,q,r))
            v=lambda a:values[a][r]['B']
            scene_diffs.append(dict(scene=s,ref=r,all4=bool(q.eligible and common(pts,('A','D','H','BM'))),
                amplitude_distance=abs(v('A')-v('H'))+abs(v('D')-v('BM')),
                direction_distance=abs(v('D')-v('H'))+abs(v('A')-v('BM')),
                A_BM=v('A')-v('BM'),D_BM=v('D')-v('BM'),H_BM=v('H')-v('BM'),X_H=v('X')-v('H')))
        for f in sorted(out.glob('*.json')):
            z=read(f)
            if f.name=='H.json':
                assert s=='car-turn' and z['verified']
                np.testing.assert_array_equal(load(f.with_suffix('.npy')),load(old/'H.npy'))
            ledger.append(dict(scene=s,item=f.name,nfe=z['nfe'],seconds=z['seconds'],peak_mib=z['peak_mib']))
    aggregates=[]
    for r in ['source','white']:
        for a in NEW+['H','BM','RU']:
            for b in ['BU','BM','H']:
                if a==b:continue
                for mode in ('all','matched'):
                    sub=[u for u in pairs if u['ref']==r and u['a']==a and u['ctrl']==b and (mode=='all' or u['matched'])]
                    aggregates.append(dict(ref=r,a=a,ctrl=b,subset=mode,n=len(sub),wins=sum(x['B_rel']<0 for x in sub),
                        **{j:avg(sub,j) for j in ['B_rel','dB','dG','dPSNR','dSSIM','dflicker','dpositive','dnegative']}))
    T.mkdir(exist_ok=True)
    for name,v in [('pairs',pairs),('videos',scores),('checks',steps),('costs',ledger),('means',aggregates),('geometry',scene_diffs)]:save(T/(name+'.csv'),v)
    assert len(scores)==100 and len(pairs)==250 and len(steps)>1100
    assert sum(r['item']=='H.json' for r in ledger)==1
    info=dict(new=30,replay=1,nfe=sum(x['nfe'] for x in ledger),seconds=sum(x['seconds'] for x in ledger),peak_mib=max(x['peak_mib'] for x in ledger),
        max_norm_error=max(x.get('norm_error',0.) for x in steps),max_angle_error=max(x.get('angle_error',0.) for x in steps),
        fallback=sum(x.get('fallback',0.) for x in steps))
    write(T/'summary.json',info);print(info)
if __name__=='__main__':run()
