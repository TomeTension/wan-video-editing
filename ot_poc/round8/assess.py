"""Frozen R8 foreground matching and offline background evaluation."""
import argparse, sys
from pathlib import Path
import itertools
import numpy as np
from signals import HERE,POC,Scene,read,write,digest,sha,save,rows,load,compare,analyze_cross,reduce_mask
from selection import Point,match_pair,select,refine,auxiliary

PLAN=read(HERE/'plan.json')
SRC=sha((HERE/'plan.json').read_bytes())
PRIMARY=PLAN['primary']
GRID=PLAN['multipliers']
OLD=POC/'round6'/'validation'
SEVEN=POC/'round7'/'results'
OUT=HERE/'results'
SCORES=HERE/'metrics'
SCENES=PLAN['sources']
REFS=['source','white']

def archives(s,phase):
    base=OLD/s/'arms'
    trace=read(base/'trace.json')
    for arm,key in [('W0','W0'),('stop','stop'),*PLAN['reuse'].items()]:
        p=base if key in trace['arms'] else SEVEN/s
        meta=trace['arms'][key] if p==base else read(p/(key+'.json'))
        yield p/(key+'.npy'),dict(scene=s,arm=arm,multiplier=0. if arm in ('W0','stop') else 1.,
            k=trace['event'],rgb=meta['rgb'],nfe=0,seconds=0.,standalone=meta['standalone'],phase='previous')
    for path in sorted((OUT/s).glob('*.json')):
        x=read(path)
        if phase=='grid' and x['phase']!='grid': continue
        assert x['plan']==SRC and x['scene']==s
        if x['arm']!='verify':yield path.with_suffix(".npy"),x

def input8(s):
    base=OLD/s
    return Scene(base/'src.npy',base/'arms/W0.npy',base/'roi.npy',base/'arms/stop.npy')

def get_points(s,phase,sample):
    pts={}
    files={}
    for f,x in archives(s,phase):
        y=load(f)
        assert digest(y)==x['rgb']
        key=x["arm"],x['multiplier']
        assert key not in files
        pts[key]=sample.point(y,*key)
        files[key]=f,x
    return pts,files

def matches(pts,sample):
    anchor=pts['BU',1]
    chosen,num=select(PRIMARY,pts.values(),anchor) if sample.eligible else ((),0)
    selected={pt.arm:pt.q for pt in chosen}
    if chosen:
        extra=auxiliary(pts.values(),anchor,chosen[1])
        if extra:selected['BG']=extra.q
    return selected,num

def expected(s,phase):
    count=6+16+5*int(s!=SCENES[-1])
    if phase=='refine':count+=sum(map(len,read(HERE/'refine.json')['new'][s].values()))
    return count

def plan_refinement():
    doc={"plan":SRC,"new":{},"matched":[]}
    for s in SCENES:
        sample=input8(s)
        pts,_=get_points(s,'grid',sample)
        assert len(pts)==expected(s,'grid')
        sel,num=matches(pts,sample)
        if num:doc["matched"].append(s)
        anchor=pts['BU',1]
        need=not num and sample.eligible and anchor.success()
        doc["new"][s]={a:refine(a,pts.values(),anchor) if need else [] for a in PRIMARY}
    if len(doc["matched"])>=3:
        print("No refinement prescribed",doc["matched"])
        return
    p=HERE/'refine.json'
    if p.exists():assert read(p)==doc
    else:write(p,doc)
    print("Primary matches",doc['matched'],"refinement",sum(len(qs) for rec in doc['new'].values() for qs in rec.values()),doc["new"])

def assess(phase,partial):
    target=HERE/("snapshot" if partial else phase)
    target.mkdir(exist_ok=True)
    scores=[];frames=[];grp=[];inter=[];pairs=[];extra=[];local=[]
    for s in SCENES:
        sample=input8(s)
        pts,files=get_points(s,phase,sample)
        full=len(pts)==expected(s,phase)
        assert full or partial
        selected,num=matches(pts,sample) if full else ({},0)
        anchor=pts['BU',1]
        status="incomplete" if not full else "W0" if not sample.eligible else "anchor_failed" if not anchor.success() else "matched" if num else "no_tuple"
        z=dict(scene=s,status=status,target=anchor.G,w0_psnr=sample.psnr,eligible=sample.eligible,
               actual=len(pts),viable=num,**{a: selected.get(a) for a in PRIMARY+['BG']})
        if num:
            gs=[pts[a,selected[a]].G for a in PRIMARY]
            z.update(maxgap=max(abs(g/anchor.G-1) for g in gs),spread=max(gs)/min(gs)-1)
        grp.append(z)
        print(s,len(pts),status,num,selected,flush=True)
        values={r:{} for r in REFS}
        fg=reduce_mask(sample.mask)
        for key,(f,x) in files.items():
            a,q=key
            pt=pts[key];y=load(f)
            vals=sample.cached(y,SCORES,x['rgb'])
            base=dict(scene=s,arm=a,q=q,phase=x['phase'],k=x['k'],selected=selected.get(a)==q,
                success=pt.success(),valid_target=anchor.success(),target=anchor.G,net=pt.G,source_gain=pt.R,
                eligible=sample.eligible,relative_G=pt.G/anchor.G-1 if anchor.success() else None,
                path=f.relative_to(POC).as_posix(),rgb=x['rgb'],nfe=x['nfe'],standalone=x['standalone'],seconds=x['seconds'])
            for ref,u in vals.items():
                values[ref][key]=u
                assert abs(u['G']-pt.G)<1e-11
                scores.append(dict(**base,ref=ref,**{k:v for k,v in u.items() if k!='per_frame'}))
                frames.extend(dict(scene=s,arm=a,q=q,ref=ref,frame=i,gain=g) for i,g in enumerate(u['per_frame']))
            if x['phase']=='previous':continue
            with np.load(f.with_suffix('.npz'),allow_pickle=False) as zfile:
                e=zfile['energy'].astype(float)
            assert e.shape==(20-x["k"],2,5,32,56)
            for step,z0 in enumerate(e,x['k']):
                info=dict(scene=s,arm=a,q=q,step=step)
                for k,t in zip(['raw','applied'],z0):
                    info.update({k+'_bg':t[~fg].sum(),k+'_fg':t[fg].sum(),k+'_ler':t[~fg].sum()/t.sum()})
                local.append(info)
            for z1 in x['gram']:
                for i in range(5):
                    extra.append(dict(scene=s,q=q,step=z1['i'],frame=i,**{k:v[i] for k,v in z1.items() if k!='i'}))
        for ref,u in values.items():
            for q in GRID:
                keys=[(a,q) for a in PRIMARY]
                for a,b in [('BM','BU'),('RM','RU'),('RU','BU'),('RM','BM'),('BM','BG')]:
                    if (a,q) not in u or (b,q) not in u:continue
                    p1=pts[a,q];p2=pts[b,q]
                    pairs.append(dict(scene=s,ref=ref,kind='same_q',arm=a,ctrl=b,q=q,q_control=q,
                       matched=sample.eligible and match_pair(p1,p2),Ga=p1.G,Gb=p2.G,**compare(u[a,q],u[b,q])))
                if all(k in u for k in keys):
                    valid=all(pts[k].success() for k in keys) and sample.eligible
                    gs=[pts[k].G for k in keys]
                    inter.append(dict(scene=s,ref=ref,kind='same_q',q=q,valid=valid,
                        internal=valid and max(gs)<=min(gs)*1.05,
                        both_pairs=valid and match_pair(pts[keys[1]],pts[keys[0]]) and match_pair(pts[keys[3]],pts[keys[2]]),
                        **analyze_cross(u,keys)))
            if num:
                keys=[(a,selected[a]) for a in PRIMARY]
                inter.append(dict(scene=s,ref=ref,kind='primary',q='',valid=True,internal=True,both_pairs=True,**analyze_cross(u,keys)))
                for a,b in [('BM','BU'),('RM','RU'),('RU','BU'),('RM','BM'),('BM','BG')]:
                    if b not in selected:continue
                    ka,kb=(a,selected[a]),(b,selected[b])
                    assert match_pair(pts[ka],pts[kb])
                    pairs.append(dict(scene=s,ref=ref,kind='primary',arm=a,ctrl=b,q=ka[1],q_control=kb[1],
                                 matched=True,Ga=pts[ka].G,Gb=pts[kb].G,**compare(u[ka],u[kb])))
    for name,body in [('videos',scores),('frames',frames),('selection',grp),('pairs',pairs),('interaction',inter),('energy',local),('gram',extra)]:
        if body:save(target/(name+'.csv'),body)
    main=[v for v in inter if v['ref']=='source' and v['kind']=='primary']
    new=[read(p) for s in SCENES for p in (OUT/s).glob('*.json') if phase=='refine' or read(p)['phase']=='grid']
    def billing(v):
        return dict(count=len(v),calls=sum(z['nfe'] for z in v),seconds=sum(z['seconds'] for z in v))
    summary=dict(phase=phase,partial=partial,plan=SRC,paired=len(main),reversals=sum(v['reversal'] for v in main),
        scenes=[v['scene'] for v in main],new=billing(new),peak_mib=max([z['peak_mib'] for z in new] or [0]),
        stages={k:billing([z for z in new if ('verify' if z['arm']=='verify' else 'BG' if z['arm']=='BG' else z['phase'])==k])
                for k in ['verify','grid','BG','refine']},
        max_gram_error=max([v[q] for v in extra for q in ('h_error','total_error','cross_error')] or [0.]),
        fallback=sum(v['fallback'] for v in extra))
    write(target/'summary.json',summary)
    print(summary)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--phase',default='grid',choices=['grid','refine'])
    parser.add_argument('--partial',action='store_true')
    parser.add_argument('--plan-refine',action='store_true')
    args=parser.parse_args()
    if args.plan_refine:plan_refinement()
    else:assess(args.phase,args.partial)
