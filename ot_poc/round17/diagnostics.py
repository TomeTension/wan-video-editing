"""Additional descriptive checks. No change to trajectories, prompts, tests or thresholds."""
from score17 import *
def main():
    videos=rows(T/'videos.csv')
    trace=rows(T/'steps.csv')
    group=[];by=[]
    for s in SCENES:
        folder=OUT/s
        lab=np.load(OLD/'inputs'/s/'labels.npy')
        ids=NAMES[s]
        with np.load(folder/'masks.npz') as masks:
            for a in ARMS:
                u=read(folder/(a+'.json'))
                m=masks[u['gate']].astype(float)
                fg,other=ids[::-1] if a in TARGET_B else ids
                # Fixed mask attenuation at each site for a hypothetical initial perturbation
                # with zero subsequent feedback or injection, not an endpoint prediction.
                keep=np.ones_like(m)
                for r in u['trace']:
                    keep/=1.+u['lam']*abs(r['dt'])*(1.-m)**2
                def avg(w,obj):
                    freq=(lab[::4]==obj).reshape(5,32,8,56,8).sum((2,4))
                    return float((w*freq).sum()/freq.sum())
                seq=[r for r in trace if r['scene']==s and r['arm']==a]
                assert len(seq)==20
                def path(k):
                    return sum(float(r[k])*abs(float(r['dt'])) for r in seq)
                def total(k):return sum(float(r[k]) for r in seq)
                def mean(k):return total(k)/len(seq)
                endpoint=next(v for v in videos if v['scene']==s and v['arm']==a)
                group.append(dict(scene=s,arm=a,G=float(endpoint['G']),joint=int(endpoint['joint']=='True'),
                            weight=m.mean(),target_weight=avg(m,fg),other_weight=avg(m,other),
                            unmarked_weight=avg(m,0),hypothetical_retention=avg(keep,fg),
                            local_scale=mean('a'),delta_last=float(seq[-1]['delta']),
                            applied_ratio=path('injected')/path('drive') if a!='Q0' else 0.,
                            pre_total=total('pre'),post_total=total('post'),
                            cap_steps=sum(float(r['a'])==u['cap'] for r in seq) if u['cap'] is not None else 0,
                            feedback_path=path('feedback'),drive_path=path('injected')*D['eta']))
    def mean(rows,k):return np.mean([r[k] for r in rows])
    for arm in ARMS:
        sel=[r for r in group if r['arm']==arm]
        by.append(dict(arm=arm,n=len(sel),hits=sum(r['joint'] for r in sel),
                   at_cap=sum(r['cap_steps'] for r in sel),
                   **{k:mean(sel,k) for k in ('G','weight','target_weight','other_weight','unmarked_weight',
                                      'hypothetical_retention','local_scale','delta_last','applied_ratio',
                                      'feedback_path','drive_path')},
                   pooled_shrink=1.-mean(sel,'post_total')/mean(sel,'pre_total') if mean(sel,'pre_total')>0 else None))
    save(T/'mechanism.csv',group)
    save(T/'mechanism_summary.csv',by)
    print('OK applied norms and proximal contractions at',len(trace),'steps')
    for u in by:
        print(u['arm'],*[round(u[k],5) for k in ('target_weight','other_weight','local_scale','applied_ratio','G')],u['at_cap'])
if __name__=='__main__':main()
