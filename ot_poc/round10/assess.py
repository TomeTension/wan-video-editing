"""R10/11. Repeated seeds stay nested inside a distinct source clip."""
from pathlib import Path
import sys,argparse
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'round8'))
from signals import Scene,Point,read,write,rows,C,load,digest,save,match_pair,compare
TESTS=[('BM','BU'),('H','BU'),('H','BM'),('C','BU'),('RM','RU'),('RU','BU'),('H','RU'),('stop','BU')]
REFS=('source','white')
TRIO=('BU','BM','H')
METRICS=['B_rel','dB','dpositive','dnegative','dG','dpad8','dPSNR','dSSIM','dMAE','dflicker','dhigh','dafter','dcancel']
def source(root,s):
    return (root/'inputs' if (root/'inputs').exists() else root.parent/'round6/validation')/s
def sequence(plan):
    return [(s,k) for k in plan['seeds'] for s in plan['sources']]
def tag(s,k):return f'{s}_{k}'
def result(root,s,k):return root/'results'/tag(s,k)
def common(pts,arms):
    nums=[pts[a].G for a in arms]
    return all(pts[a].success() for a in arms) and max(nums)<=min(nums)*(1.05+1e-12)
def reason(q,pt,u,v):
    if not q.eligible:return 'weak_W0'
    if not pt[v].success():return 'weak_control'
    if not pt[u].success():return 'weak_variant'
    return 'matched' if match_pair(pt[u],pt[v]) else 'strength_gap'
def extra_regions(q,labels,y):
    z=C(y)
    others=(labels//1000==1)&~q.mask
    a=labels==0
    diff=z-q.ref['white']
    g=diff[q.mask].mean()
    gx=diff[others].mean() if others.any() else None
    watch=bool(others.mean()>=.01)
    return dict(other_area=others.mean(),target_G=g,other_G=gx,other_large=watch,
        other_higher=bool(watch and gx>g),other_excess=bool(watch and gx>g and gx>=.05),
        unmarked_B=abs(z-q.ref['source'])[a].mean(),unmarked_W=abs(diff)[a].mean(),
        other_B=abs(z-q.ref['source'])[others].mean() if others.any() else None)
def scene(root,s,k,plan):
    base=source(root,s);out=result(root,s,k)
    q=Scene(base/'src.npy',out/'W0.npy',base/'roi.npy',out/'stop.npy')
    labels=np.load(base/'labels.npy') if (base/'labels.npy').exists() else None
    report={};vid=[];pairs=[];reg=[];frames=[];points={}
    for a in plan['arms']:
        f=out/(a+'.npy')
        meta=read(f.with_suffix('.json'))
        assert (s,k,a)==(meta['scene'],meta['seed'],meta['arm']) and not meta['replay']
        y=load(f)
        assert digest(y)==meta['rgb']
        values=q.cached(y,root/'metrics',meta['rgb'])
        report[a]=values
        p=points[a]=q.point(y,a,1)
        key=dict(scene=s,seed=k,event=meta['k'],valid=meta['k'] is not None,w0_psnr=q.psnr)
        z=dict(**key,arm=a,success=q.eligible and p.success(),path=f.relative_to(root).as_posix(),
            rgb=meta['rgb'],standalone=meta['standalone'])
        for r,v in values.items():
            vid.append(dict(**z,ref=r,**{u:x for u,x in v.items() if u!='per_frame'}))
        if labels is not None:reg.append(dict(**key,arm=a,**extra_regions(q,labels,y)))
        d=C(y)-q.ref['source'];w=C(y)-q.ref['white']
        for t,m in enumerate(q.mask):
            frames.append(dict(scene=s,seed=k,arm=a,frame=t,R=d[t,m].mean(),G=w[t,m].mean(),
                B=abs(d[t,~m]).mean(),W=abs(w[t,~m]).mean()))
    triple=q.eligible and common(points,TRIO)
    four=q.eligible and common(points,('BU','BM','RU','RM'))
    for a,v in TESTS:
        status=reason(q,points,a,v)
        for r in REFS:
            u,w=report[a][r],report[v][r]
            pairs.append(dict(**key,ref=r,a=a,ctrl=v,reason=status,matched=status=='matched',triple=triple,four=four,
                Ga=points[a].G,Gb=points[v].G,Ba=u['B'],Bb=w['B'],**compare(u,w)))
    return dict(videos=vid,pairs=pairs,regions=reg,frames=frames)
def avg(arr,k):
    values=[float(z[k]) for z in arr if z[k] not in ('',None)]
    return float(np.mean(values)) if values else None
def summary(pairs,plan):
    out=[];macro=[]
    for a,v in TESTS:
        for ref in REFS:
            for subset in ['all','matched']+(['triple'] if a in TRIO and v in TRIO else []):
                take=[z for z in pairs if z['ref']==ref and z['a']==a and z['ctrl']==v and (subset=='all' or z[subset])]
                key=dict(ref=ref,a=a,ctrl=v,subset=subset)
                grouped=[]
                for s in plan['sources']:
                    group=[z for z in take if s==z['scene']]
                    row=dict(**key,scene=s,n=len(group),wins=sum(u['B_rel']<0 for u in group),
                        **{k:avg(group,k) for k in METRICS})
                    out.append(row)
                    if group:grouped.append(row)
                for min_n in [1,2]:
                    groups=[g for g in grouped if g['n']>=min_n]
                    macro.append(dict(**key,min_seeds=min_n,scenes=len(groups),n=sum(z['n'] for z in groups),
                        scene_wins=sum(z['B_rel']<0 for z in groups),seed_wins=sum(z['wins'] for z in groups),
                        **{k:avg(groups,k) for k in METRICS}))
    return out,macro
def costs(root,plan):
    entries=[]
    for s,k in list(plan['replay'])+sequence(plan):
        for p in sorted(result(root,s,k).glob('*.json')):
            z=read(p)
            entries.append(dict(scene=s,seed=k,replay=z['replay'],item=p.name,nfe=z['nfe'],
               seconds=z['seconds'],peak_mib=z['peak_mib']))
    return entries

def run(root,warm=False):
    plan=read(root/'design.json')
    data={};done=0
    for s,k in sequence(plan):
        if warm and not all((result(root,s,k)/(a+'.json')).exists() for a in plan['arms']):continue
        print('Reading',s,k,flush=True)
        record=scene(root,s,k,plan);done+=1
        for name,items in record.items():
            if items:data.setdefault(name,[]).extend(items)
    print('Complete cases',done)
    if not data:return
    dest=root/('progress' if warm else 'report')
    dest.mkdir(exist_ok=True)
    if not warm:assert done==len(sequence(plan))
    data['by_source'],data['macro']=summary(data['pairs'],plan)
    data['costs']=costs(root,plan)
    for name,items in data.items():save(dest/(name+'.csv'),items)
    c=data['costs']
    info=dict(shapes={k:len(v) for k,v in data.items()},nfe=sum(z['nfe'] for z in c),
        seconds=sum(z['seconds'] for z in c),peak_mib=max(z['peak_mib'] for z in c),
        replay_nfe=sum(z['nfe'] for z in c if z['replay']),replay_seconds=sum(z['seconds'] for z in c if z['replay']))
    write(dest/'summary.json',info)
    print(info)
    for z in data['macro']:
        if z['ref']=='source' and z['min_seeds']==1 and z['scenes'] and (z['a'],z['ctrl']) in TESTS[:3]:
            print(z['a'],z['ctrl'],z['subset'],z['scene_wins'],z['scenes'],z['n'],round(100*z['B_rel'],2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--study',type=int,choices=[10,11],default=10)
    p.add_argument('--warm',action='store_true')
    a=p.parse_args()
    run(HERE.parent/f'round{a.study}',a.warm)
