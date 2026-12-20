"""All 21 contexts, same-state first-step support audit. No images generated."""
import time
from cross import (BASE,ELEVEN,THIRTEEN,encode_short,signature13,init,check,sha,read,write,record,
                   np,torch,hash_arr,time_check,v6,identical_noise,start_clock,now,ETA)
from signals import save
PLAN=read(BASE/'early.json')
DEST=BASE/'early'
def measure(x,y):
    x=x.double();y=y.double()
    den=torch.linalg.vector_norm(x)
    num=torch.linalg.vector_norm(y)
    return float(num/den),float((x*y).sum()/(den*num))
@torch.inference_mode()
def main(until):
    time_check(until,130)
    started=time.perf_counter()
    text=encode_short()
    m,b=init(DEST/'init')
    m.text=text
    rows=[]
    stamp=sha((signature13()+sha((BASE/'early.json').read_bytes())+sha((BASE/'early.py').read_bytes())).encode())
    for k in PLAN['seeds']:
        for s in PLAN['inputs']:
            name=f'{s}_{k}'
            f=DEST/(name+'.json')
            if f.exists():
                u=read(f);check(u['stamp']==stamp,'changed probe')
                rows.append(u);continue
            time_check(until,14)
            n=m.count;start=start_clock()
            old=ELEVEN/'results'/name
            doc=read(next(old.glob('batch_*.json')))
            short=read(THIRTEEN/'results'/name/'NU.json')
            check(short['stamp']==signature13() and record(text)==short['text'],'short signature')
            rgb=np.load(ELEVEN/'inputs'/s/'src.npy',allow_pickle=False)
            identical_noise(m,k)
            v6.control(m,rgb)
            check(hash_arr(rgb)==doc['source'] and hash_arr(m.control.float())==doc['control'] and
                  hash_arr(m.x0)==doc['noise'],'input')
            check(doc['cache']==sha((old/'cache.npz').read_bytes()),'cache')
            with np.load(old/'cache.npz',allow_pickle=False) as z:
                vo,do,do1=[torch.from_numpy(z[j]).cuda() for j in ('v0','d0','d1')]
            st=b.start()
            wn,neg,rn=[b.velocity(st,0,j) for j in (3,1,2)]
            dn=rn-wn
            check(abs(b.support(dn)-short['coverage'][0])<1e-7,'first support')
            if k==42:
                first=BASE/'results'/name/'short_d0.npy'
                if first.is_file():check(np.array_equal(dn.cpu().numpy(),np.load(first)),'seed 42 direction')
            st=b.advance(st,0,vo+ETA*do)
            w,r=[b.velocity(st,1,j) for j in (3,2)]
            dn1=r-w
            a0,a1=doc['support'][:2];n0,n1=short['coverage'][:2];nx=float(b.support(dn1))
            old_tau=doc['threshold'];cross_tau=.6*(n0+nx);new_tau=short['threshold']
            same=cross_tau-old_tau;state=new_tau-cross_tau
            check(abs(old_tau-.6*(a0+a1))<1e-9 and abs(new_tau-.6*(n0+n1))<1e-9,'observed thresholds')
            check(abs(new_tau-old_tau-same-state)<1e-9 and m.count-n==5,'decomposition')
            r0,c0=measure(do,dn);r1,c1=measure(do1,dn1)
            check(abs(b.support(do1)-a1)<1e-7,'O cache')
            v=dict(scene=s,seed=k,stamp=stamp,O0=a0,N0=n0,O1=a1,N1=n1,N1_at_O=nx,
                orig=old_tau,mixed=cross_tau,short=new_tau,contrast_change=same,state_change=state,
                ratio0=r0,cosine0=c0,ratio1=r1,cosine1=c1,diff_norm=float(torch.linalg.vector_norm(rn-wn)),
                nfe=m.count-n,seconds=start_clock()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20)
            write(f,v)
            rows.append(v);save(DEST/'support.csv',rows)
            print(now(),name,'tau',*(round(v[t],4) for t in ['orig','mixed','short']),flush=True)
    assert len(rows)==21 and len(set((r['scene'],r['seed']) for r in rows))==21
    summary=dict(cases=len(rows),nfe=sum(x['nfe'] for x in rows),seconds=sum(x['seconds'] for x in rows),
        peak_mib=max(x['peak_mib'] for x in rows),elapsed_with_init=time.perf_counter()-started,
        unreachable={k:sum(x[k]>=1 for x in rows) for k in ['orig','mixed','short']},
        avg={k:np.mean([x[k] for x in rows]) for k in ('orig','mixed','short','contrast_change','state_change','ratio0','cosine0','ratio1','cosine1')})
    write(DEST/'summary.json',summary)
    print(summary,flush=True)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--until')
    main(p.parse_args().until)
