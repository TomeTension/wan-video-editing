"""End points per requested vehicle, same VAE reference and paired swaps."""
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parent
P=ROOT.parent
sys.path.insert(0,str(P/'round16'))
from score16 import read,write,load,rows,save,sha,digest,C,structure,arr,background,bg_scores,criteria,OLD
D=read(ROOT/'design.json')
NAMES=read(P/'round15'/'evaluation.json')
ARMS=list(D['arms'])
CONTROLS=['BU','BM','Residual','ResidualM']
SCENES=D['sources']
OUT=ROOT/'results'
T=ROOT/'report'
TARGET_B={'Swap','TextB'}

def rgb(s,a):
    if a in CONTROLS:return arr(s,42,a)
    f=OUT/s/(a+'.npy')
    x=load(f)
    rec=read(f.with_suffix('.json'))
    assert digest(x)==rec['rgb'] and rec['seed']==42 and rec['scene']==s and rec['arm']==a
    return x

def evaluate(s,a,src,y,vae,lab,roi):
    target,foil=NAMES[s]
    request='B' if a in TARGET_B else 'A'
    if request=='B':target,foil=foil,target
    t=lab==target
    assert np.array_equal(roi,lab==NAMES[s][0])
    assert t.any()
    all_cars=(lab//1000==1)
    other=all_cars&~t
    z=C(y)
    dr=z-C(src)
    dg=z-C(vae)
    def region(i,d):return float(d[lab==i].mean())
    inst=[]
    for idx in np.unique(lab[all_cars]):
        obj=lab==idx
        inst.append(dict(scene=s,arm=a,request=request,id=int(idx),target=bool(idx==target),
                       foil=bool(idx==foil),area=float(obj.mean()),R=region(idx,dr),G=region(idx,dg)))
    metrics=bg_scores(np.sum([background(x,u,~mask) for x,u,mask in zip(src,y,t)],axis=0))
    q=structure(src,y,t)
    g=region(target,dg);r=region(target,dr)
    fg=region(foil,dg)
    rival=max(v['G'] for v in inst if v['foil'] or (not v['target'] and v['area']>=.01))
    edit,guard,success=criteria(r,g,metrics['bg_psnr_db'],rival)
    pooled=float(dg[other].mean())
    frame_metrics=[]
    series=[]
    for i,valid in enumerate(t):
        visible=bool(valid.any())
        inner=float(dr[i][valid].mean()) if visible else None
        frame_metrics.append(dict(scene=s,arm=a,request=request,i=i,visible=visible,R=inner,
                            G=float(dg[i][valid].mean()) if visible else None,
                            B=float(abs(dr[i][~valid]).mean())))
        if visible and i>0 and t[i-1].any():series.append(abs(inner-float(dr[i-1][t[i-1]].mean())))
    a_id,b_id=NAMES[s]
    data=dict(scene=s,arm=a,request=request,target=target,foil=foil,visible_frames=int(t.any((1,2)).sum()),
            R=r,G=g,R_A=region(a_id,dr),R_B=region(b_id,dr),G_A=region(a_id,dg),G_B=region(b_id,dg),
            foil_G=fg,margin=g-fg,max_G=rival,worst_margin=g-rival,edit=edit,guard=guard,joint=success,
            wrong=bool(pooled>g and pooled>=.05),max_wrong=bool(rival>g and rival>=.05),
            B=float(abs(dr[~t]).mean()),B0=float(abs(dr[lab==0]).mean()),flicker=float(np.mean(series)),
            PSNR=metrics['bg_psnr_db'],SSIM=metrics['bg_ssim_y'],MAE=metrics['bg_mae']/255,**q)
    # External controls predate the new shared text. Report gains with their native reference separately.
    if a in ('BU','BM'):
        native=z-C(arr(s,42,'W0'))
        data.update(native_G=region(target,native),native_foil=region(foil,native))
    else:data.update(native_G=g,native_foil=fg)
    return dict(main=data,instances=inst,frames=frame_metrics)

def paired(videos):
    out=[]
    for s in sorted({r['scene'] for r in videos}):
        by={v['arm']:v for v in videos if v['scene']==s}
        for test,aa,bb in [('gated','Full','Swap'),('text','TextA','TextB'),('same','A','A')]:
            a,b=by[aa],by[bb]
            delta_a=a['G_A']-a['G_B']
            delta_b=b['G_B']-b['G_A']
            value=(delta_a+delta_b)*.5
            using_r=.5*(a['R_A']-a['R_B']+b['R_B']-b['R_A'])
            assert abs(value-using_r)<1e-9
            if test=='same':assert value==0
            out.append(dict(scene=s,kind=test,arm_A=aa,arm_B=bb,Binding=value,
                GA=a['G_A'],GB=b['G_B'],RA=a['R_A'],RB=b['R_B'],margin_A=delta_a,margin_B=delta_b,
                both_positive=bool(a['R_A']>0 and b['R_B']>0),both_prefer=bool(delta_a>0 and delta_b>0),
                both_joint=bool(test!='same' and a['joint'] and b['joint'])))
    return out
def statistics(videos,binding,folder):
    mean=lambda v,k:float(np.mean([x[k] for x in v]))
    total=[]
    for a in ARMS+CONTROLS:
        z=[r for r in videos if r['arm']==a]
        total.append(dict(arm=a,n=len(z),**{k:sum(x[k] for x in z) for k in
                 ['joint','wrong','max_wrong','edit','guard']},**{k:mean(z,k) for k in
                 ['G','R','foil_G','margin','worst_margin','B','B0','PSNR','SSIM','MAE','target_ssim',
                  'temp_mae','flicker','native_G','native_foil']}))
    save(folder/'totals.csv',total)
    samples=np.random.default_rng(20261220)
    pairs=[]
    scenes=sorted({r['scene'] for r in videos})
    ids=samples.integers(0,len(scenes),(10000,len(scenes)))
    table={(z['scene'],z['arm']):z for z in videos}
    def add(a,b,k,arr):
        arr=np.asarray(arr,dtype=float)
        lo,hi=np.quantile(arr[ids].mean(axis=1),[.025,.975])
        pairs.append(dict(arm=a,against=b,metric=k,mean=arr.mean(),n=len(arr),positive=int((arr>0).sum()),
                negative=int((arr<0).sum()),lo=lo if len(scenes)>1 else None,hi=hi if len(scenes)>1 else None))
    for comp in ('A','B','C','D','Cap2','Shift','Ponly','Position','Instance','TextA','ResidualM'):
        for key in ('R','G','margin','PSNR','B','B0','SSIM','joint','max_wrong'):
            add('Full',comp,key,[float(table[s,'Full'][key])-float(table[s,comp][key]) for s in scenes])
    for effect,terms in [('cap',{'C':.5,'B':-.5,'Full':.5,'D':-.5}),
                         ('prox',{'D':.5,'B':-.5,'Full':.5,'C':-.5}),
                         ('interaction',{'Full':1,'B':1,'D':-1,'C':-1})]:
        for key in ('G','margin','PSNR','B','joint'):
            add(effect,'factorial',key,[sum(co*float(table[s,a][key]) for a,co in terms.items()) for s in scenes])
    summary={}
    for kind in ('gated','text'):
        z=[u for u in binding if u['kind']==kind]
        add(kind,'no_switch','Binding',[u['Binding'] for u in z])
        summary[kind]=dict(Binding=mean(z,'Binding'),pos=sum(u['Binding']>0 for u in z),
               both_joint=sum(u['both_joint'] for u in z),both_prefer=sum(u['both_prefer'] for u in z))
    add('gated','text','Binding',[next(r['Binding'] for r in binding if r['kind']=='gated' and r['scene']==s)-
              next(r['Binding'] for r in binding if r['kind']=='text' and r['scene']==s) for s in scenes])
    save(folder/'comparisons.csv',pairs)
    n={v['arm']:v['joint'] for v in total}
    g=summary['gated']
    if len(scenes)==5:
        summary['binding_criterion']=bool(g['Binding']>0 and g['pos']>=3 and g['both_joint']>=3 and
                                    n['Full']>max(n['Shift'],n['Position']))
    return summary

def run(partial=False):
    dest=ROOT/'progress' if partial else T
    dest.mkdir(exist_ok=True)
    cache=ROOT/'metrics'
    cache.mkdir(exist_ok=True)
    cases=[];costs=[];norms=[]
    for s in SCENES:
        f=OUT/s
        if partial and not all((f/(a+'.json')).exists() for a in ARMS):continue
        p=OLD/'inputs'/s
        x=load(p/'src.npy')
        lab=np.load(p/'labels.npy')
        roi=np.load(p/'roi.npy')
        vae=arr(s,42,'VAE')
        for arm in ARMS+CONTROLS:
            y=rgb(s,arm)
            token=sha((digest(y)+digest(x)+digest(lab)+digest(vae)+sha(Path(__file__).read_bytes())+
                  sha((P/'round16'/'score16.py').read_bytes())+str(D)+str(NAMES)+s+arm).encode())
            path=cache/(token+'.json')
            if not path.exists():
                write(path,evaluate(s,arm,x,y,vae,lab,roi))
            cases.append(read(path))
        for logfile in sorted(f.glob('*.json')):
            rec=read(logfile)
            a=rec.get('arm','prefix')
            costs.append(dict(scene=s,arm=a,nfe=rec['nfe'],seconds=rec['seconds'],
                         standalone=rec.get('standalone'),peak_mib=rec['peak_mib'],finished=rec['finished']))
            if a=='prefix':continue
            for st in rec['trace']:
                norms.append(dict(scene=s,arm=a,**st))
        print('Read',s,flush=True)
    if not cases:return
    videos=[r['main'] for r in cases]
    pairs=paired(videos)
    for name,items in [('videos',videos),('binding',pairs),('steps',norms),('costs',costs),
                       ('instances',[z for r in cases for z in r['instances']]),
                       ('frames',[z for r in cases for z in r['frames']])]:
        save(dest/(name+'.csv'),items)
    summary=statistics(videos,pairs,dest)
    n=len(videos)//len(ARMS+CONTROLS)
    summary.update(scenes=n,new=n*(len(ARMS)-1),zero=n,seconds=sum(c['seconds'] for c in costs),
               nfe=sum(c['nfe'] for c in costs),peak_mib=max(c['peak_mib'] for c in costs))
    write(dest/'summary.json',summary)
    print(summary)
if __name__=='__main__':
    complete=all((OUT/s/(a+'.json')).exists() for s in SCENES for a in ARMS)
    if not complete:
        print('Generation in progress. Scoring only complete clips in progress/.')
    run('--partial' in sys.argv or not complete)
