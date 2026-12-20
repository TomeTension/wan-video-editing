"""R14 independent prompt decomposition. Run --partial to inspect paired finished rows."""
from pathlib import Path
import sys,argparse
import numpy as np
BASE=Path(__file__).resolve().parent
R13=BASE.parent/'round13'
sys.path.insert(0,str(R13))
from analyze13 import (E,read,write,load,C,save,rows,arr,region_masks,reduced,sha,digest,filename)
PLAN=read(BASE/'design.json')
OUTPUT=BASE/'results'
T=BASE/'report'
SEED=PLAN['seed']
OLD={'OO':'BU','NN':'NU','WO':'W0','WN':'N0'}
ORDER=['OO','ON','NO','NN']
def folder(s):return OUTPUT/f'{s}_{SEED}'
def file(s,a):
    return filename(s,SEED,OLD[a]) if a in OLD else folder(s)/(a+'.npy')
def effects(v):
    oo,on,no,nn=[v[q] for q in ORDER]
    A=no-oo;D=on-oo;I=nn-no-on+oo
    assert abs(nn-oo-A-D-I)<1e-10
    return dict(OO=oo,ON=on,NO=no,NN=nn,change=nn-oo,base_O=A,direction_O=D,
        interaction=I,base_N=nn-on,direction_N=nn-no,avg_base=A+.5*I,avg_direction=D+.5*I)
def stats(s):
    p=folder(s);x=arr(s,'src');ch=C(x);fg,other,n=region_masks(s)
    labels={'T':fg,'O':other,'U':n}
    frames={a:load(file(s,a)) for a in ORDER+['WO','WN']}
    old=read(file(s,'OO').with_suffix('.json'))
    control=read(file(s,'NN').with_suffix('.json'))
    assert old['control']==control['control'] and old['noise']==control['noise']
    sig=sha((control['stamp']+sha((BASE/'cross.py').read_bytes())+sha((BASE/'design.json').read_bytes())).encode())
    for a,y in frames.items():
        z=read(file(s,a).with_suffix('.json'))
        assert digest(y)==z['rgb']
        assert all(z[f]==old[f] for f in ['source','noise','control','scene','seed'])
        if a in ('ON','NO'):
            assert z['stamp']==sig and z['O']==old['text'][:3] and z['N']==control['text']
            assert z['nfe']==76 and z['standalone']==80 and len(z['trace'])==20
    chroma={a:C(v) for a,v in frames.items()}
    item={};record=[];reference=[]
    for a in ['O','N']:
        d=(frames['W'+a].astype(np.float64)-x)/255
        reference.append(dict(scene=s,base=a,W=(chroma['W'+a]-ch)[fg].mean(),
            PSNR=-10*np.log10(np.mean(np.square(d[~fg]))),
            green=(d[...,1]-.5*(d[...,0]+d[...,2]))[~fg].mean()))
    psnr={v['base']:v['PSNR'] for v in reference}
    for a in ORDER:
        delta=chroma[a]-ch
        g=chroma[a]-chroma['W'+a[0]]
        front=g[fg].mean();val=delta[fg].mean()
        xx=frames[a].astype(np.float64)/255-x.astype(np.float64)/255
        ot=g[other].mean() if other.any() else None
        row=dict(scene=s,seed=SEED,arm=a,base=a[0],direction=a[1],
            R=val,G=front,W=(chroma['W'+a[0]]-ch)[fg].mean(),B=abs(delta[~fg]).mean(),
            unmarked_B=abs(delta[n]).mean(),PSNR=-10*np.log10(np.mean(np.square(xx[~fg]))),
            other_area=other.mean(),other_G=ot,success=bool(val>0 and front>=.05 and psnr[a[0]]>=15),
            wrong=bool(other.mean()>=.01 and ot>=.05 and ot>front))
        assert abs(val-row['W']-front)<1e-10
        record.append(row);item[a]=row
    ef=[]
    for u in ['R','G','B','unmarked_B','PSNR','other_G']:
        if u=='other_G' and other.mean()<.01:continue
        ef.append(dict(scene=s,outcome=u,**effects({a:item[a][u] for a in ORDER})))
    r,g=ef[:2]
    for k in ['direction_O','direction_N','interaction','avg_direction']:
        assert abs(r[k]-g[k])<1.e-10
    change=reference[1]['W']-reference[0]['W']
    assert abs(r['base_O']-change-g['base_O'])<1e-10
    with np.load(E/'results'/p.name/'cache.npz') as z:d0=z['d0']
    dn=np.load(p/'short_d0.npy')
    batch=read(sorted(p.glob('batch_*.json'))[-1])
    assert digest(dn)==batch['d0_N'] and digest(d0)==batch['d0_O'] and batch['nfe']==3
    maps=[]
    for label,m in [('all',np.ones((5,32,56))),*[(k,reduced(v)) for k,v in labels.items() if v.any()]]:
        d=d0[0].astype(float);e=dn[0].astype(float)
        a=np.sum(d*d*m);b=np.sum(e*e*m);dot=np.sum(d*e*m)
        if a<=0 or b<=0:continue
        maps.append(dict(scene=s,region=label,ratio=np.sqrt(b/a),cos=dot/np.sqrt(a*b),
            share_O=a/(d*d).sum(),share_N=b/(e*e).sum()))
    assert abs(maps[0]['ratio']-batch['ratio'])<1e-6 and abs(maps[0]['cos']-batch['cosine'])<1e-6
    return record,ef,reference,maps
def run(partial=False):
    dest=BASE/'progress' if partial else T
    dest.mkdir(exist_ok=True)
    complete=[];bills=[];data={k:[] for k in ['videos','effects','references','initial']}
    for s in PLAN['sources']:
        for f in folder(s).glob('*.json'):
            x=read(f)
            bills.append(dict(scene=s,item=f.name,seconds=x['seconds'],nfe=x['nfe'],peak_mib=x['peak_mib']))
        if not all((folder(s)/(t+'.json')).is_file() for t in ('ON','NO')):
            if partial:continue
            raise RuntimeError(s+' missing pair')
        complete.append(s)
        res=stats(s)
        for k,u in zip(data,res):data[k].extend(u)
    if not complete:return
    data['costs']=bills
    m=[]
    for a in ORDER:
        z=[u for u in data['videos'] if u['arm']==a]
        m.append(dict(arm=a,n=len(z),success=sum(r['success'] for r in z),wrong=sum(r['wrong'] for r in z),
            **{k:np.mean([r[k] for r in z]) for k in ('R','G','B','unmarked_B','PSNR')}))
    data['means']=m
    for k,z in data.items():save(dest/(k+'.csv'),z)
    info=dict(complete=complete,new=sum(x['item'].startswith(('ON','NO')) for x in bills),
        nfe=sum(x['nfe'] for x in bills),seconds=sum(x['seconds'] for x in bills),peak_mib=max(x['peak_mib'] for x in bills))
    write(dest/'summary.json',info)
    print(info)
    for x in m:print(x['arm'],x['success'],x['wrong'],*(round(x[k],5) for k in ('R','G','B')))
    for u in ['R','G','B']:
        z=[x for x in data['effects'] if x['outcome']==u]
        print(u,*(round(np.mean([x[k] for x in z]),5) for k in ['change','base_O','direction_O','interaction','avg_base','avg_direction']))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--partial',action='store_true')
    run(p.parse_args().partial)
