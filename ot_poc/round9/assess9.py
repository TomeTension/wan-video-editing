"""Three histories, a shared bright mask, counterfactual masks, component factorial."""
import argparse,sys
from pathlib import Path
import numpy as np

BASE=Path(__file__).resolve().parent
EIGHT=BASE.parent/"round8"
sys.path.insert(0,str(EIGHT))
from signals import Scene,C,read,write,sha,digest,save,rows,load,compare,analyze_cross,Point,match_pair
from assess import SEVEN,OLD,PRIMARY
RULE=read(BASE/'design.json')
ROOT=BASE/'results'
T=BASE/'report'
SCENES=RULE['sources']
DOSES=RULE['q']
HIST='BRW'
REF=['source','white']
def file(s,h,a,q):
    if a=="stop" and h in 'BW':
        return OLD/s/'arms'/('W0.npy' if h=='W' else 'stop.npy')
    if h=='B' and a in PRIMARY:
        u,=[v for v in rows(EIGHT/'grid/videos.csv',ref='source',scene=s,arm=a) if float(v['q'])==q]
        return BASE.parent/u['path']
    p=ROOT/s/f'{h}_{a}_{round(q*100):03d}.json'
    doc=read(p)
    return (SEVEN/s/(doc['alias']+'.npy')) if doc.get('alias') else p.with_suffix('.npy')

def combinations():
    for h in HIST:
        yield h,'stop',0
        for q in DOSES:
            for a in PRIMARY+(['C','H'] if h=='B' else []):
                yield h,a,q
        if h!='W':
            for a in ('BX','RX'):yield h,a,1.

def stratify(P,V):
    # P, V are fixed-domain foreground-excluded arrays.
    out={}
    for name,mask in [('neg',P<0),('pos',P>0),('zero',P==0)]:
        p,v=P[mask],V[mask]
        count=mask.sum()
        term=abs(p)+abs(v)-abs(p+v)
        out[name+'_mass']=count/P.size
        out[name+'_C']=term.sum()/P.size
        out[name+'_V']=v.mean() if count else None
        out[name+'_abs']=abs(v).mean() if count else None
        out[name+'_cross']=np.mean(p*(p+v)<0) if count else None
        out[name+'_B']=abs(p+v).sum()/P.size
    cancel=2*np.mean(np.where(P*V<0,np.minimum(abs(P),abs(V)),0.))
    assert abs(out['neg_C']+out['pos_C']-cancel)<1e-10
    return out

def get_stats(s):
    vals={};base=OLD/s
    src=base/'src.npy'; w0=base/'arms/W0.npy'; roi=base/'roi.npy'
    m=np.load(roi).astype(bool); bg=~m
    refs={r:C(load(p))[bg] for r,p in zip(REF,[src,w0])}
    stop={h:C(load(file(s,h,'stop',0)))[bg] for h in HIST}
    p={(h,r):stop[h]-refs[r] for r in REF for h in HIST}
    videos=[];strata=[];rho=[];swaps=[];pairs=[];inter=[];factors=[];regions=[]
    for hist in HIST:
        sample=Scene(src,w0,roi,file(s,hist,'stop',0))
        cache=EIGHT/'metrics' if hist=='B' else BASE/'metrics'
        for h,a,q in combinations():
            if h!=hist: continue
            f=file(s,h,a,q)
            clip=load(f);fp=digest(clip)
            record=sample.cached(clip,cache,fp)
            item=dict(scene=s,h=h,arm=a,q=q,path=f.relative_to(BASE.parent).as_posix(),rgb=fp)
            for r,z in record.items():
                vals[h,r,a,q]=z
                videos.append(dict(**item,ref=r,**{k:v for k,v in z.items() if k!='per_frame'}))
            if a=='stop':continue
            Y=C(clip)[bg]
            V=Y-stop[h]
            for r in REF:
                u=stratify(p[h,r],V)
                assert abs(u["neg_C"]+u["pos_C"]-record[r]['cancel'])<1e-10
                strata.append(dict(scene=s,h=h,arm=a,q=q,ref=r,**u))
                if a in PRIMARY:
                    for other in HIST:
                        z=p[other,r]+V
                        swaps.append(dict(scene=s,ref=r,q=q,residual=other,suffix=h,arm=a,
                            B=abs(z).mean(),positive=np.maximum(z,0.).mean(),negative=np.maximum(-z,0.).mean()))
            if a in PRIMARY and h!='W':
                V0=C(load(file(s,'W',a,q)))[bg]-stop['W']
                D=stop[h]-stop['W'];norm=np.mean(D*D)
                inner=np.mean(D*(V-V0))
                rho.append(dict(scene=s,h=h,arm=a,q=q,D_sq=norm,num=-inner,rho=-inner/norm if norm>1.e-10 else None,
                    delta_V_sq=np.mean((V-V0)**2),delta_Y_abs=abs(D+V-V0).mean()))
            if a in ('BM','RM'):
                U=C(load(file(s,h,a[0]+'U',q)))[bg]
                for r in REF:
                    P=p[h,r];Vu=U-stop[h];dB=abs(Y-refs[r])-abs(U-refs[r])
                    opp=P*Vu<0
                    regions.append(dict(scene=s,h=h,arm=a,q=q,ref=r,opposite=opp.mean(),
                        dB=dB.mean(),dB_opp=(dB*opp).mean(),dB_other=(dB*~opp).mean()))
    for r in REF:
        for h in HIST:
            for q in DOSES:
                b={a:z for (hist,ref,a,mult),z in vals.items() if (hist,ref,mult)==(h,r,q)}
                pt={a:Point(a,q,vals[h,'source',a,q]['R'],z['G']) for a,z in b.items()}
                gs=[pt[a].G for a in PRIMARY]
                def good(u,v):return sample.eligible and match_pair(pt[u],pt[v])
                tests=[('BM','BU'),('RM','RU')]
                if h=='B':tests.extend([('H','BU'),('C','BU'),('H','BM'),('C','BM')])
                if q==1. and h!='W':tests.extend([('BX','BU'),('RX','RU'),('BX','BM'),('RX','RM')])
                for a,ctrl in tests:
                    pairs.append(dict(scene=s,h=h,ref=r,q=q,a=a,ctrl=ctrl,matched=good(a,ctrl),
                        Ga=pt[a].G,Gb=pt[ctrl].G,**compare(b[a],b[ctrl])))
                inter.append(dict(scene=s,h=h,ref=r,q=q,bright_usable=good('BM','BU'),red_usable=good('RM','RU'),
                    both=good('BM','BU') and good('RM','RU'),
                    all4=sample.eligible and all(pt[a].success() for a in PRIMARY) and max(gs)<=min(gs)*(1.05+1.e-12),
                    **analyze_cross(b,PRIMARY)))
                if h=='B':
                    for k in ('B','positive','negative','G','after','cancel','signed','pad8','PSNR','SSIM','high','flicker'):
                        bu,cc,hh,bm=[b[a][k] for a in ('BU','C','H','BM')]
                        factors.append(dict(scene=s,ref=r,q=q,outcome=k,BU=bu,C=cc,H=hh,BM=bm,
                           gate_c=cc-bu,gate_h=hh-bu,joint=bm-bu,interaction=bm-cc-hh+bu,
                           c_usable=good('C','BU'),h_usable=good('H','BU'),joint_usable=good('BM','BU')))
    return {'videos':videos,'strata':strata,'rho':rho,'residual_swap':swaps,'pairs':pairs,'interaction':inter,
            'factorial':factors,'opposite':regions}

def aggregate():
    out={}
    for s in SCENES:
        print('Reading',s,flush=True)
        record=get_stats(s)
        for name,v in record.items():out.setdefault(name,[]).extend(v)
    T.mkdir(exist_ok=True)
    for name,v in out.items():save(T/(name+'.csv'),v)
    bills=[]
    for s in SCENES:
        for f in sorted((ROOT/s).glob('*.json')):
            z=read(f)
            stage='prefix' if f.stem.startswith("batch") else 'alias' if z.get('alias') else 'replay' if z.get('verified') else 'suffix'
            bills.append(dict(scene=s,item=f.name,stage=stage,nfe=z['nfe'],seconds=z['seconds'],peak_mib=z['peak_mib']))
    save(T/'costs.csv',bills)
    result=dict(shapes={k:len(v) for k,v in out.items()},nfe=sum(z['nfe'] for z in bills),
        seconds=sum(z['seconds'] for z in bills),peak_mib=max(z['peak_mib'] for z in bills),
        stages={k:sum(z['stage']==k for z in bills) for k in ['prefix','replay','alias','suffix']})
    write(T/'summary.json',result);print(result)
    for r in out['interaction']:
        if r['q']==1 and r['ref']=='source':
            print(r['scene'],r['h'],f"{r['DB']:+.2%} {r['DR']:+.2%}", r['both'],r['all4'])

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--warm',nargs='+',choices=SCENES)
    args=cli.parse_args()
    if args.warm:
        for s in args.warm:print(s,len(get_stats(s)['videos']))
    else:aggregate()
