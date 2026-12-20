"""R9 history, component and mask crossover interventions."""
import argparse
from rollout import (HERE,R8,PREV,VAL,torch,sha,read,write,check,hash_arr,init,prefix,version,
                     fork_history,start_clock,bill_prefix,persist,done,run_suffix,time_check,np)

RULE=read(HERE/'design.json')
OUT=HERE/'results'
def key(h,arm,q):
    return f'{h}_{arm}_{round(q*100):03d}'
def jobs(s):
    for hist in ('R','W'):
        if hist=='R':yield hist,'stop',0
        for q in (1.,.8,1.25):
            for arm in ('RU','RM','BU','BM'):yield hist,arm,q
    for q in (1.,.8,1.25):
        for arm in ('C','H'):yield 'B',arm,q
    for h in ['B','R']:
        for arm in ('BX','RX'):yield h,arm,1.
def alias(s,h,a,q):
    if h=='R' and q==1:
        if a=='RU':return 'red'
        if a=='RX' and read(PREV/s/'red.json')['red_event']==RULE['k'][RULE['sources'].index(s)]:
            return 'red_mask'
    return None

def signature():
    return sha((version()+sha((HERE/'design.json').read_bytes())+sha((HERE/'generate9.py').read_bytes())).encode())
@torch.inference_mode()
def main(until):
    time_check(until,150)
    m,b=init(OUT/'init')
    stamp=signature()
    for s,k0 in zip(RULE['sources'],RULE['k']):
        dest=OUT/s;dest.mkdir(exist_ok=True)
        todo=[(h,a,q) for h,a,q in jobs(s) if not done(dest,key(h,a,q),stamp)]
        if not todo: continue
        time_check(until,120)
        t=start_clock()
        n0=m.count
        st,k,MB,v,d,c=prefix(m,b,s)
        check(k==k0,'k changed')
        packs={'B':(b.copy_state(st),k,MB,v,d,c)}
        packs['R'],red_cov=fork_history(m,b,k,'R',s)
        check(np.allclose(red_cov,read(PREV/s/'red.json')['support'][:k+1],atol=1e-7,rtol=0),'red prefix')
        packs['W'],_=fork_history(m,b,k,'W',s)
        MR=packs['R'][2]
        support={h:hash_arr(p[0][1]) for h,p in packs.items()}
        gate_hash={'B':hash_arr(MB),'R':hash_arr(MR)}
        bill_prefix(dest,dict(scene=s,k=k,nfe=m.count-n0,stamp=stamp,forks=support,maps=gate_hash,
                    mean_absolute_difference=float((MB-MR).abs().mean())),t)
        for h,a,q in todo:
            time_check(until,80)
            tag=key(h,a,q)
            old=alias(s,h,a,q)
            info=dict(scene=s,hist=h,arm=a,q=q,k=k,seed=42,stamp=stamp,branch_input=support[h],
                      mask_source='R' if a.endswith('X') else 'B' if a.endswith('M') or a in ('C','H') else None)
            if old is not None and not(s=='car-turn' and old=='red'):
                path=PREV/s/(old+'.npy')
                rgb=hash_arr(np.load(path,allow_pickle=False))
                check(rgb==read(path.with_suffix('.json'))['rgb'],'alias hash')
                write(dest/(tag+'.json'),dict(**info,rgb=rgb,alias=old,nfe=0,seconds=0.,peak_mib=0))
                print(s,tag,'reuse',old,flush=True)
                continue
            start=start_clock()
            y,nfe,stats=run_suffix(m,b,packs[h],MB,MR,a,q,until)
            if old:check(np.array_equal(y,np.load(PREV/s/(old+'.npy'))),'ordinary-red replay')
            persist(dest,tag,y,dict(**info,nfe=nfe,steps=stats,alias=None,verified=old),start)
    print("R9 NFE this process",m.count,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--until')
    main(p.parse_args().until)
