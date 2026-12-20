"""Paired, per-instance evaluation. No labels are read by anchoring.py."""
from pathlib import Path
import sys, argparse
import numpy as np
from scipy import ndimage as ndi
ROOT=Path(__file__).resolve().parent
POC=ROOT.parent
OLD=POC/'round11'
sys.path.insert(0,str(POC/'round8'))
from signals import rows,save,read,write,digest,sha,C,load,measure
from evaluate_edits import background,bg_scores
D=read(ROOT/'design.json')
LIMITS=D['params']
MAIN=['VAE','W0','BU','BM','Direct','Residual','ResidualM']
CONTROL=['E0','EulerBU','Plain0','Plain','Dual']
REF=dict(W0='W0',BU='W0',BM='W0',Direct='W0',Residual='VAE',ResidualM='VAE',VAE='VAE',
         E0='E0',EulerBU='E0',Plain0='Plain0',Plain='Plain0',Dual='VAE')
ALL=MAIN+CONTROL
SEEDS=D['seeds']
SOURCES=D['sources']
T=ROOT/'report'
OUT=ROOT/'results'
def file(s,k,arm):
    if arm=='VAE':return OUT/s/'VAE.npy'
    base=OLD/'results' if arm in D['reuse'] else OUT
    return base/f'{s}_{k}'/(arm+'.npy')
def arr(s,k,arm):
    f=file(s,k,arm)
    rgb=load(f)
    meta=read(f.with_suffix('.json'))
    assert meta['arm']==arm and meta['scene']==s
    assert (arm=='VAE' or meta['seed']==k) and digest(rgb)==meta['rgb']
    return rgb
def luma(rgb):
    return rgb.astype(np.float32)@np.array([.2126,.7152,.0722],np.float32)/255
def structure(x,y,t):
    # Original metric's Y SSIM on valid 11x11 target interiors.
    info=bg_scores(np.sum([background(a,b,m) for a,b,m in zip(x,y,t)],axis=0))
    X=luma(x);Y=luma(y)
    union=t[1:]|t[:-1]
    residual=Y-X
    return dict(target_ssim=info['bg_ssim_y'],temp_mae=float(abs(np.diff(residual,axis=0))[union].mean()),
                luma_mae=float(abs(residual[t]).mean()))
def criteria(R,G,psnr,worst):
    edit=bool(R>0 and G>=LIMITS['minimum_G'])
    guard=worst is None or G-worst>=LIMITS['m']
    return edit,bool(guard),bool(edit and guard and psnr>=LIMITS['p'])
def evaluate(x,y,z,labels,target,idspec):
    fg=labels==target
    other=(labels//1000==1)&~fg
    info,curve=measure(x,y,fg)
    scores=structure(x,y,fg)
    r=C(y)-C(x)
    g=C(y)-C(z)
    t=float(r[fg].mean())
    gain=float(g[fg].mean())
    assert abs(t-info['red_gain'])<1e-9
    pool=float(g[other].mean()) if other.any() else None
    multi=bool(other.mean()>=LIMITS['min_vehicle_fraction'])
    inst=[]
    for obj in np.unique(labels[other]):
        mask=labels==obj
        v=float(g[mask].mean())
        inst.append(dict(**idspec,id=int(obj),area=float(mask.mean()),frames=int(mask.any((1,2)).sum()),
                         R=float(r[mask].mean()),G=v,margin=gain-v,
                         material=bool(mask.mean()>=LIMITS['min_vehicle_fraction']),strong=v>gain and v>=.05))
    visible=[u['G'] for u in inst if u['material']]
    worst=max(visible,default=None)
    all_worst=max((u['G'] for u in inst),default=None)
    edit,guard,joint=criteria(t,gain,info['bg_psnr'],worst)
    _,_,joint_all=criteria(t,gain,info['bg_psnr'],all_worst)
    main=dict(**idspec,R=t,G=gain,zero_R=t-gain,edit=edit,PSNR=info['bg_psnr'],B=info['bg_red_abs'],
              MAE=info['bg_mae'],SSIM=info['bg_ssim'],flicker=info['flicker'],
              high=float(((y[...,0][fg]>234.6)&(C(y)[fg]>.5)).mean()),
              pos=info['positive_frames'],**scores,
              other_G=pool,other_R=float(r[other].mean()) if other.any() else None,
              multi=multi,wrong=bool(multi and pool>gain and pool>=.05),
              worst_G=worst,has_large=bool(visible),max_any=all_worst,
              max_wrong=bool(worst is not None and worst>gain and worst>=.05),
              selectivity=None if worst is None else gain-worst,guard=guard,
              final_bg=bool(info['bg_psnr']>=LIMITS['p']),joint=joint,joint_all=joint_all,
              unlabelled_B=float(abs(r[labels==0]).mean()))
    frames=[]
    for i in range(len(x)):
        a=other[i]
        frames.append(dict(**idspec,i=i,R=curve[i],G=g[i][fg[i]].mean(),
                     B=abs(r[i][~fg[i]]).mean(),other_G=g[i][a].mean() if a.any() else None))
    return dict(main=main,instances=inst,frames=frames)
def analysis(s,k,arms):
    p=OLD/'inputs'/s
    labels=np.load(p/'labels.npy')
    x=load(p/'src.npy')
    target=read(p/'source.json')['obj']
    assert np.array_equal(np.load(p/'roi.npy'),labels==target)
    key=sha((sha(Path(__file__).read_bytes())+sha((ROOT/'design.json').read_bytes())+
             digest(labels)+digest(x)).encode())
    results={}
    obs=[]
    cache=ROOT/'metrics'
    cache.mkdir(exist_ok=True)
    for a in arms:
        y=arr(s,k,a);z=arr(s,k,REF[a])
        name=dict(scene=s,seed=k,arm=a,zero=REF[a])
        stamp=sha((key+str(name)+digest(y)+digest(z)).encode())
        f=cache/(stamp+'.json')
        if not f.exists():
            data=evaluate(x,y,z,labels,target,name)
            write(f,data)
        data=read(f)
        info=data['main'];results[a]=info
        info['rgb']=digest(y)
        info['zero_psnr']=results[REF[a]]['PSNR']
        info['success']=bool(info['edit'] and info['zero_psnr']>=LIMITS['p'])
        info['legacy_joint']=bool(info['success'] and not info['wrong'])
        obs.append(data)
    return obs

def avg(v,k):
    z=[float(r[k]) for r in v if r[k] is not None]
    return float(np.mean(z)) if z else None

METRICS='R G zero_R PSNR SSIM B MAE flicker target_ssim temp_mae luma_mae high pos other_G worst_G selectivity unlabelled_B'.split()
EVENTS='edit success final_bg guard joint joint_all legacy_joint multi wrong has_large max_wrong'.split()
def summary(v):
    return dict(n=len(v),**{k:sum(r[k] for r in v) for k in EVENTS},**{k:avg(v,k) for k in METRICS})
def pairs(table):
    data=[]
    for (scene,seed),p in table.items():
        for a,b in [('VAE','W0'),('Direct','BU'),('Residual','BU'),('ResidualM','BU'),('ResidualM','BM'),
                    ('ResidualM','Residual'),('Residual','Direct'),('ResidualM','Direct'),('EulerBU','BU'),
                    ('Plain','EulerBU'),('Residual','Plain'),('Dual','EulerBU'),('Dual','Residual'),('Plain0','E0')]:
            if a not in p or b not in p:continue
            v,u=p[a],p[b]
            matched=bool(v['success'] and u['success'] and abs(v['G']/u['G']-1)<=.05+1e-12)
            data.append(dict(scene=scene,seed=seed,a=a,b=b,matched=matched,
                             G_a=v['G'],G_b=u['G'],joint_a=v['joint'],joint_b=u['joint'],
                             B_rel=v['B']/u['B']-1,**{'d'+k:float(v[k])-float(u[k])
                             for k in METRICS+['edit','success','joint','wrong'] if v[k]!=None and u[k]!=None}))
    return data
def paired_stats(data):
    seeds=np.random.default_rng(20261220)
    out=[];by=[]
    for a,b in sorted(set((r['a'],r['b']) for r in data)):
        for kind in ['all','seed42','matched']:
            d=[r for r in data if r['a']==a and r['b']==b and
               (kind=='all' or kind=='seed42' and r['seed']==42 or kind=='matched' and r['matched'])]
            if not d:continue
            case=dict(a=a,b=b,subset=kind)
            samples=[]
            for s in SOURCES:
                v=[r for r in d if r['scene']==s]
                if not v:continue
                means={k:avg(v,k) for k in ('B_rel','dPSNR','dG','dR','dSSIM','dMAE','dflicker',
                                           'dtarget_ssim','dtemp_mae','dedit','dsuccess','djoint','dwrong')}
                samples.append(means)
                by.append(dict(**case,scene=s,n=len(v),**means))
            n=len(samples)
            ids=seeds.integers(0,n,size=(10000,n))
            for key in samples[0]:
                vals=np.asarray([z[key] for z in samples])
                lo,hi=np.quantile(vals[ids].mean(axis=1),[.025,.975])
                out.append(dict(**case,metric=key,n=len(d),scenes=n,mean=vals.mean(),
                               pos=int((vals>0).sum()),neg=int((vals<0).sum()),
                               lo=lo if n>1 else None,hi=hi if n>1 else None))
    return out,by

def cost_records():
    out=[]
    for path in sorted(OUT.glob('k*/*.json')):
        m=read(path)
        tag=m.get('arm','prep' if path.name.startswith('prep_') else 'zero')
        out.append(dict(scene=m['scene'],seed=m['seed'],item=tag,nfe=m['nfe'],
                        standalone=m.get('standalone'),seconds=m['seconds'],peak_mib=m['peak_mib'],
                        stamp=m['stamp'],finished=m['finished']))
    return out

def main(partial):
    output=ROOT/'progress' if partial else T
    output.mkdir(exist_ok=True)
    table={};cases=[];models=[]
    for k in SEEDS:
        for s in SOURCES:
            ready=lambda a:file(s,k,a).with_suffix('.json').is_file()
            if not all(ready(a) for a in MAIN):
                if partial:continue
                raise ValueError('missing '+s+' '+str(k))
            arms=MAIN
            if k==LIMITS['seed_control'] and all(ready(a) for a in CONTROL):
                arms=ALL
                models.append(s)
            current=analysis(s,k,arms)
            cases.extend(current)
            table[s,k]={u['main']['arm']:u['main'] for u in current}
            print(s,k,len(arms),flush=True)
    if not cases:return
    videos=[u['main'] for u in cases]
    instances=[z for r in cases for z in r['instances']]
    detail=pairs(table)
    statistics,by=paired_stats(detail)
    totals=[];scenes=[]
    for arm in ALL:
        v=[r for r in videos if r['arm']==arm]
        if not v:continue
        totals.append(dict(arm=arm,**summary(v)))
        for s in SOURCES:
            group=[r for r in v if r['scene']==s]
            if group:scenes.append(dict(arm=arm,scene=s,**summary(group)))
    costs=cost_records()
    records={'videos':videos,'instances':instances,'frames':[u for r in cases for u in r['frames']],
             'pairs':detail,'comparisons':statistics,'scene_pairs':by,'scenes':scenes,'totals':totals,
             'costs':costs}
    for name,data in records.items():
        if data:save(output/(name+'.csv'),data)
    new=sum(r['item'] in ALL for r in costs)
    report=dict(cases=len(table),controls=len(models),new=new,nfe=sum(r['nfe'] for r in costs),
                seconds=sum(r['seconds'] for r in costs),peak_mib=max(r['peak_mib'] for r in costs))
    for v in totals:
        print(v['arm'],v['n'],'R G PSNR B',*[round(v[k],4) for k in ['R','G','PSNR','B']],
              'success joint wrong',v['success'],v['joint'],v['wrong'])
    if not partial:
        assert len(table)==21 and len(models)==7 and new==105 and len(set(r['stamp'] for r in costs))==1
        assert len(videos)==182 and len({(v['scene'],v['seed'],v['arm']) for v in videos})==len(videos)
        diff=lambda a,b,key:next(float(r['mean']) for r in statistics if r['a']==a and r['b']==b and r['metric']==key and r['subset']=='all')
        report['screen']=bool(diff('VAE','W0','dPSNR')>0 and diff('Residual','BU','djoint')>=-1e-12
                          and all(diff('Residual',b,k)>0 for b in ['BU','Plain'] for k in ('dPSNR','dR')))
    write(output/'summary.json',report)
    print(report)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--partial',action='store_true')
    main(parser.parse_args().partial)
