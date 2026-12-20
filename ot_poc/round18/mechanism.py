"""Endpoint and proxy diagnostics. Offline only."""
from score18 import *
from diagnose import weight
from rules import components,signed,maps
def raw(s):
    return np.load(P/'round15/results/main'/(s+'.npy') if s in D['sources'] else OUT/s/'velocity.npy')
def spatial(s):
    # Equal scene, full pixel area per 8x8 site at the five latent frame indices.
    lab=np.load(folder(s)/'labels.npy')
    levels=np.load(OUT/s/'maps.npz')
    p,q,da,db=components(raw(s))
    for t,d in [('A',da),('B',db)]:
        m=(d*d).sum((0,1))
        H=levels['H'].reshape(m.shape).astype(float)
        a,b=NAME[s] if t=='A' else NAME[s][::-1]
        for nm,key in [('B2','pos'),('B3','cf'),('B4','pos'),('B5','cf'),('B6','shift')]:
            score=levels[key+t].reshape(m.shape).astype(float)
            avg=np.sum(m*H*score,(1,2),keepdims=True)/np.maximum(np.sum(m*H,(1,2),keepdims=True),1.e-12)
            amp=(1-D['gamma']*H*score)**2 if nm in ('B2','B3') else (1.-D['gamma']*H*(score-avg))
            for name,mask in [('target',lab==a),('rival',lab==b),('background',lab==0),('all',np.ones_like(lab,bool))]:
                w=weight(mask)
                if (w*m).sum()<=1.e-12:continue
                yield dict(scene=s,request=t,mode=nm,region=name,mean_H=(w*H).sum()/w.sum(),
                  mean_b=(w*score).sum()/w.sum(),raw_energy=(m*w).sum(),
                  fraction=(m*w).sum()/m.sum(),energy_ratio=(w*m*amp).sum()/(w*m).sum())

def mechanism(scenes,dest):
    # Fresh trace statistics on generated endpoints. Proxy descent evaluated at the current edited state.
    energy=[]
    for s in scenes:
        for p in sorted((OUT/s).glob('[BC][0-9][AB].json')):
            rec=read(p)
            trace=rec['trace']
            mode=rec['arm'][:-1]
            ratios=[i['injected']/i['drive'] for i in trace]
            item=dict(scene=s,arm=rec['arm'],mode=mode,nfe=rec['nfe'],retention=float(np.mean(ratios)),
                  max_norm_error=float(abs(np.array(ratios)-1).max()),fallback=sum(i['fallback'] for i in trace))
            if mode in ('B4','B5','B6'):
                item.update(max_frame_error=max(i['max_frame_error'] for i in trace),
                     identity_error=max(i['identity_error'] for i in trace),
                     cost_drop=1.-sum(i['cost_after'] for i in trace)/sum(i['cost_before'] for i in trace),
                     descent=sum(i['cost_after']<i['cost_before'] for i in trace))
            if mode.startswith('C'):
                item.update(switch_common=float(np.mean([i['switch']/i['common'] for i in trace])),
                            mean_scale=float(np.mean([i['scale'] for i in trace])))
            energy.append(item)
    info={}
    for mode in sorted(set(x['mode'] for x in energy)):
        arr=[v for v in energy if v['mode']==mode]
        info[mode]=dict(n=len(arr),fallback=sum(v['fallback'] for v in arr))
        for k in arr[0]:
            if k in ['scene','arm','mode','fallback']:continue
            vals=[v[k] for v in arr]
            info[mode][k]=float(max(vals) if k.endswith('_error') else np.mean(vals))
    save(dest/'energy.csv',energy)
    write(dest/'energy.json',info)
    proxy=[x for s in scenes for x in spatial(s)]
    save(dest/'spatial.csv',proxy)

def trajectory(scenes,dest):
    pairs=rows(dest/'pairs.csv')
    arms=read(dest/'summary.json')['arms']
    by={(v['scene'],v['mode']):v for v in pairs}
    curve=[]
    for s in scenes:
        a=by[s,'B0']
        for mode in [k for k in arms if k.startswith('C')]:
            b=by[s,mode]
            mult=2 if mode in ['C1','C3'] else 4
            expect=mult*float(a['K'])-float(a['absU'])
            curve.append(dict(scene=s,mode=mode,kappa=mult,norm=mode in ['C3','C4'],
                    linear_raw=expect,actual=float(b['WorstBinding']),delta_K=float(b['K'])-float(a['K']),
                    delta_absU=float(b['absU'])-float(a['absU']),
                    dGmin=float(b['Gmin'])-float(a['Gmin']),both=b['both']))
    save(dest/'linear.csv',curve)
    # Changes in measured identity as the position order flips, or as the second car reappears.
    # Area-weight each object within each phase, not across the two requests.
    if 'h07' in scenes:
        out=[]
        phases={'h01':{'enter':range(0,2),'almost_hidden':range(2,3),'reappear':range(3,17)},
                'h07':{'before':range(14),'after':range(14,17)}}
        tab=rows(dest/'frames.csv')
        for s,intervals in phases.items():
            for phase,indices in intervals.items():
                for mode in arms:
                    values=[]
                    for t in 'AB':
                        fs=[v for v in tab if v['arm']==mode+t and v['scene']==s and int(v['i']) in indices]
                        assert len(fs)==len(indices)
                        means={}
                        for obj in 'AB':
                            area=[int(f['area_'+obj]) for f in fs]
                            vals=[float(f['G_'+obj]) if f['G_'+obj] else 0 for f in fs]
                            means['G_'+obj]=float(np.average(vals,weights=area))
                        values.append(means)
                    out.append(dict(scene=s,mode=mode,phase=phase,first=min(indices),last=max(indices),**matrix(*values)))
        save(dest/'phases.csv',out)
def repeat_checks():
    st=rows(R/'diagnosis/steps.csv',arm='Full')
    results=[]
    for s in D['sources']:
        a=read(OUT/s/'Full_replay.json')
        traces=a['trace']
        for r in traces:
            v=next(w for w in st if w['scene']==s and int(w['i'])==r['i'])
            assert float(v['ratio_lo'])-1.e-6<=r['ratio']<=float(v['ratio_hi'])+1.e-6
            assert abs(float(v['inj'])-r['injected'])<1.e-7 and r['err']<1.e-5
        last=traces[-1]
        results.append(dict(scene=s,ratio=np.mean([v['ratio'] for v in traces]),
             last_ratio=last['ratio'],sem=last['sem'],feedback=last['fb'],cos=last['cos'],
             final_sem_ratio=last['after']/last['sem'],max_error=max(x['err'] for x in traces)))
    save(R/'diagnosis/replay.csv',results)

if __name__=='__main__':
    repeat_checks()
    for nm,scenes in [('development',D['sources']),('holdout',HOLDS)]:
        dest=T/nm
        if '--development' in sys.argv and nm=='holdout':break
        mechanism(scenes,dest)
        trajectory(scenes,dest)
        print(nm,read(dest/'summary.json'))
