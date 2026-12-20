"""Use the exact R17 outcomes plus joint A/B response matrices. Labels for scoring only."""
from diagnose import R,P,D,Z,read,rows,save,digest,C,load,sha,matrix
import sys,datetime
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Z))
import score17 as prior
from signals import write
OUT=R/'results'
T=R/'report'
OLD=P/'round11/inputs'
HOLDS=['h%02d'%c['seq'] for c in read(R/'selection.json')]
FOILS={'h%02d'%c['seq']:c['ab'] for c in read(R/'selection.json')}
NAME={**prior.NAMES,**FOILS}
prior.NAMES.update(FOILS)
prior.TARGET_B.update(k+'B' for k in D['arms'])
def folder(s):return (OLD if s in D['sources'] else R/'inputs')/s
def path(s,a):
    if s in D['sources']:
        if a.startswith('B0'):return Z/'results'/s/('Text'+a[-1]+'.npy')
        if a=='VAE':return P/'round16/results'/s/(a+'.npy')
    return OUT/s/(a+'.npy')
def rgb(s,a):
    f=path(s,a)
    x=load(f)
    ref=read(f.with_suffix('.json'))
    assert ref['rgb']==digest(x) and ref['scene']==s and (a=='VAE' or ref['seed']==42)
    return x
def entry(s,arm,x,v,lab):
    y=rgb(s,arm)
    token=sha((s+arm+digest(y)+digest(x)+digest(lab)+digest(v)+str(NAME[s])+sha(Path(__file__).read_bytes())+
        sha((Z/'score17.py').read_bytes())+sha((P/'round16/score16.py').read_bytes())).encode())
    dest=R/'metrics'/(token+'.json')
    dest.parent.mkdir(exist_ok=True)
    if dest.is_file():return read(dest)
    result=prior.evaluate(s,arm,x,y,v,lab,lab==NAME[s][0])
    a=result['main']
    assert a['request']==arm[-1] and a['target']==NAME[s][int(arm[-1]=='B')]
    if s in D['sources'] and arm.startswith('B0'):
        old=rows(Z/'report/videos.csv',scene=s,arm='Text'+arm[-1])[0]
        for k in ['G_A','G_B','G','PSNR','R']:assert abs(float(old[k])-a[k])<1.e-9
        assert a['joint']==(old['joint']=='True')
    rival=lab==a['foil']
    target=lab==a['target']
    dg=C(y)-C(v)
    dr=C(y)-C(x)
    def rgb_shift(z):return float(np.abs(y[rival].astype(float)-z[rival]).mean()/255)
    a.update(mode=arm[:-1],reused=arm.startswith('B0') and s in D['sources'],
        foil_R=float(dr[rival].mean()),foil_abs_R=float(abs(dr[rival]).mean()),
        foil_abs_G=float(abs(dg[rival]).mean()),foil_RGB=rgb_shift(x),foil_RGB_VAE=rgb_shift(v),
        foil_neg=bool(a['foil_G']<=-.05),foil_affected=bool(abs(a['foil_G'])>=.05),
        neutral_success=bool(a['joint'] and abs(a['foil_G'])<.05),
        clipped_margin=a['G']-max(0,a['foil_G']))
    for f in result['frames']:
        i=f['i']
        for obj,kind in zip(NAME[s],'AB'):
            region=lab[i]==obj
            f['G_'+kind]=float(dg[i][region].mean()) if region.any() else None
            f['x_'+kind]=float(np.where(region)[1].mean()) if region.any() else None
            f['area_'+kind]=int(region.sum())
    write(dest,result)
    return result

def pair(s,k,a,b):
    r=matrix(a,b)
    assert abs((a['R_A']-a['R_B']+b['R_B']-b['R_A'])/2-r['K'])<1.e-9
    both=bool(a['joint'] and b['joint'])
    if both:assert r['both_margin'] and r['both_drive']
    return dict(scene=s,mode=k,**r,joint_A=a['joint'],joint_B=b['joint'],both=both,
            guarded_both=bool(a['neutral_success'] and b['neutral_success']),
            joint=int(a['joint'])+int(b['joint']),
            **{m:float(np.mean([a[m],b[m]])) for m in
                ['G','R','PSNR','SSIM','B','B0','flicker','foil_G','foil_abs_G','foil_RGB','foil_RGB_VAE']})

def summarize(arms,vid,pairs):
    result=[]
    for k in arms:
        group=[p for p in pairs if p['mode']==k]
        views=[v for v in vid if v['mode']==k]
        total=lambda g,m:sum(int(x[m]) for x in g)
        avg=lambda g,m:float(np.mean([x[m] for x in g]))
        assert len(views)==2*len(group)>0
        result.append(dict(mode=k,scenes=len(group),joint=total(views,'joint'),
           **{j:total(group,j) for j in ['joint_A','joint_B','both','guarded_both','both_prefer','both_margin','both_drive']},
           **{j:avg(group,j) for j in ['K','U','absU','WorstBinding','Gmin','clipped_worst']},
           **{m:total(views,m) for m in ['edit','guard','max_wrong','foil_neg','foil_affected','neutral_success']},
           **{m:avg(views,m) for m in ['R','G','PSNR','SSIM','MAE','B','B0','target_ssim','flicker','temp_mae',
                                      'foil_G','foil_R','foil_abs_R','foil_abs_G','foil_RGB','foil_RGB_VAE']}))
    return result

def select(totals):
    def key(x):
        return (*(x[m] for m in ['both','joint','both_margin','clipped_worst','Gmin']),-int(x['mode'][1]))
    best=lambda group:max((x for x in totals if x['mode'] in group),key=key)['mode']
    return ['B0',best(['B2','B3','B4','B5']),best(['C1','C2','C3','C4'])]

def compare(scenes,arms,pairs):
    obs={(u['scene'],u['mode']):u for u in pairs}
    n=len(scenes)
    ids=np.random.default_rng(20261220).integers(0,n,(20000,n))
    comp=[]
    contrasts=[(a,'B0') for a in arms if a!='B0']
    for a,b in [('B5','B4'),('B5','B6'),('B3','B2'),('B5','B3'),('B4','B2'),('C2','C1'),('C3','C1'),('C4','C2')]:
        if a in arms and b in arms:contrasts.append((a,b))
    fields=['K','absU','WorstBinding','Gmin','clipped_worst','joint','both','both_prefer','both_margin',
            'both_drive','guarded_both','R','G','PSNR','B','B0','SSIM','foil_G','foil_abs_G','foil_RGB']
    for a,b in contrasts:
        for k in fields:
            arr=np.array([float(obs[s,a][k])-float(obs[s,b][k]) for s in scenes])
            lo,hi=np.quantile(arr[ids].mean(1),[.025,.975])
            comp.append(dict(arm=a,against=b,metric=k,delta=arr.mean(),n=n,up=int((arr>0).sum()),
                down=int((arr<0).sum()),lo=lo,hi=hi))
    return comp
def costs(scenes,dest):
    cost=[];records=[];replays=[]
    for s in scenes:
        for f in sorted((OUT/s).glob('*.json')):
            rec=read(f)
            a=rec.get('arm','prefix')
            cost.append(dict(scene=s,arm=a,nfe=rec['nfe'],seconds=rec['seconds'],
                 standalone=rec.get('standalone'),peak_mib=rec['peak_mib'],finished=rec['finished']))
            for v in rec.get('trace',[]):
                data=dict(scene=s,arm=a,**v)
                if a=='Full_replay':
                    replays.append(data)
                else:
                    records.append(data)
    for nm,values in [('costs',cost),('steps',records),('replays',replays)]:
        if values:save(dest/(nm+'.csv'),values)
    return dict(nfe=sum(x['nfe'] for x in cost),seconds=sum(x['seconds'] for x in cost),
               peak_mib=max([x['peak_mib'] for x in cost],default=0))

def run(hold=False,partial=False):
    arms=read(R/'locked.json')['arms'] if hold else list(D['arms'])
    scenes=HOLDS if hold else D['sources']
    name='holdout' if hold else 'development'
    group={}
    for s in scenes:
        if not path(s,'VAE').exists():continue
        found=[k for k in arms if all(path(s,k+t).with_suffix('.json').exists() for t in 'AB')]
        if found:group[s]=found
    if not all(group.get(s)==arms for s in scenes):
        assert partial,'Wait until all clips are ready or use --partial'
    dest=(R/'progress' if partial else T)/name
    dest.mkdir(exist_ok=True,parents=True)
    cases=[];pairs=[]
    for s,keys in group.items():
        x=load(folder(s)/'src.npy')
        lab=np.load(folder(s)/'labels.npy')
        v=rgb(s,'VAE')
        for k in keys:
            aa,bb=[entry(s,k+t,x,v,lab) for t in 'AB']
            cases.extend((aa,bb))
            pairs.append(pair(s,k,aa['main'],bb['main']))
        print('Read',s,len(keys),'pairs',flush=True)
    videos=[x['main'] for x in cases]
    if not videos:return
    for filename,items in [('videos',videos),('pairs',pairs),
            ('instances',[v for x in cases for v in x['instances']]),
            ('frames',[v for x in cases for v in x['frames']])]:save(dest/(filename+'.csv'),items)
    full=[s for s in scenes if group.get(s)==arms]
    if full:
        table=summarize(arms,[x for x in videos if x['scene'] in full],[x for x in pairs if x['scene'] in full])
        save(dest/'totals.csv',table)
        save(dest/'comparisons.csv',compare(full,arms,pairs))
        for v in table:
            print(v['mode'],v['joint'],v['both'],*[round(v[m],5) for m in ('K','absU','WorstBinding','Gmin','PSNR')])
    if partial:return
    meta=costs(scenes,dest)
    if not hold:
        lock=dict(arms=select(table),design=sha((R/'design.json').read_bytes()),ranking=D['select'],
               development=sha((dest/'totals.csv').read_bytes()),inputs=sha((R/'selection.json').read_bytes()))
        f=R/'locked.json'
        if f.exists():assert all(read(f)[k]==value for k,value in lock.items())
        else:write(f,dict(**lock,created=datetime.datetime.now().astimezone().isoformat(timespec='seconds')))
        print('Selection',lock['arms'])
    summary=dict(scenes=scenes,arms=arms,new=sum(not x['reused'] for x in videos),references=5 if hold else 0,
                 reused=sum(x['reused'] for x in videos),**meta)
    write(dest/'summary.json',summary)
    print(summary)
if __name__=='__main__':run('--holdout' in sys.argv,'--partial' in sys.argv)
