"""R13. Separate text and timing controls from explicitly privileged diagnostics."""
from pathlib import Path
import sys,argparse,gc
HERE=Path(__file__).resolve().parent
TEN=HERE.parent/'round10'
ELEVEN=HERE.parent/'round11'
sys.path.insert(0,str(TEN))
from fresh import (np,torch,check,sha,read,write,hash_arr,time_check,signature,init,CFG,ETA,
                   v6,identical_noise,white,bill_prefix,persist,start_clock,done,now)
from rollout import engine,run_suffix,expand
PLAN=read(HERE/'design.json')
OUT=HERE/'results'

def signature13():
    return sha((signature(ELEVEN)+sha((HERE/'diagnose.py').read_bytes())+sha((HERE/'design.json').read_bytes())).encode())

def occupancy(src):
    # Only TK and T0 are allowed to read this diagnostic input.
    m=np.load(src/'roi.npy',allow_pickle=False)
    check(m.dtype==bool and m.shape==(17,256,448),'diagnostic labels')
    return m[::4].astype(np.float32).reshape(1,1,5,32,8,56,8).mean(axis=(4,6))

def update_terms(b,st,i):
    w,n,r=[b.velocity(st,i,t) for t in (3,1,2)]
    return n+CFG*(w-n),r-w

def cached_fork(b,z,doc,q):
    st=b.start()
    tensor=lambda key:torch.from_numpy(z[key]).cuda()
    for i in range(q+1):
        if doc['k']==i:check(hash_arr(st[1])==doc['branch_input'],'R11 branch state')
        if 'v'+str(i) in z:v,d=tensor(f'v{i}'),tensor(f'd{i}')
        else:v,d=update_terms(b,st,i)
        if i==q:return b.copy_state(st),q,tensor('mask'),v,d,None
        st=b.advance(st,i,v+ETA*d)
    raise ValueError('cut')

def neutral(m,b,until):
    st=b.start()
    cv=[];fork=None
    for i in range(20):
        time_check(until,4)
        v,d=update_terms(b,st,i)
        cv.append(float(b.support(d)))
        if i==0:first=d
        if i==1:
            M,o=b.gate(first,d)
            threshold=1.2*sum(cv[:2])/2
        if i>=2 and fork is None and cv[i]>threshold and o is not None:
            fork=(b.copy_state(st),i,M,v,d,None)
        st=b.advance(st,i,v+ETA*d)
    info=dict(neutral_k=fork[1] if fork else None,threshold=threshold,coverage=cv,overlap=o,
              gate=hash_arr(M),event_input=hash_arr(fork[0][1]) if fork else None)
    return m.decode(st[1]),fork,info

def apply_labels(m,b,pack,p,until):
    st,k,M,v,d,_=pack
    stats=[]
    for i in range(k,20):
        time_check(until,4)
        if i>k:v,d=update_terms(b,st,i)
        u=p*d
        scale=float(torch.linalg.vector_norm(u)/torch.linalg.vector_norm(d).clamp_min(1e-12))
        stats.append(dict(step=i,retained_norm=scale))
        st=b.advance(st,i,v+ETA*u)
    return m.decode(st[1]),stats

def encode_short():
    prompts=list(engine.PROMPTS[:2])+PLAN['new_text']
    enc=torch.cat(engine.encode_prompts(prompts)).split(1)
    gc.collect()
    torch.cuda.empty_cache()
    return enc

def batch(m,b,orig,short,s,seed,actions,stamp,until):
    name=f'{s}_{seed}'
    src=ELEVEN/'inputs'/s
    ref=ELEVEN/'results'/name
    dest=OUT/name;dest.mkdir(exist_ok=True)
    jobs=[a for a in actions if not done(dest,a,stamp)]
    if not jobs:return
    if 'NM' in jobs and 'NU' not in jobs:jobs.insert(0,'NU_REPLAY')
    time_check(until,85)
    t=start_clock();start_n=m.count
    m.text=orig
    doc=read(sorted(ref.glob('batch_*.json'))[-1])
    check(doc['stamp']==signature(ELEVEN) and doc['scene']==s and doc['seed']==seed,'R11 identity')
    x=np.load(src/'src.npy',allow_pickle=False)
    check(hash_arr(x)==doc['source'],'source')
    identical_noise(m,seed)
    v6.control(m,x)
    check(hash_arr(m.x0)==doc['noise'] and hash_arr(m.control.float())==doc['control'],'control and noise')
    check([hash_arr(t) for t in orig[1:]]==doc['text'][:3],'orig text')
    check(sha((ref/'cache.npz').read_bytes())==doc['cache'],'R11 cache')
    k=doc['k']
    common={u:doc[u] for u in ['scene','seed','source','noise','control','cache','k','branch_input','weights']}
    common['stamp']=stamp
    check(m.count==start_n,'setup')
    bill_prefix(dest,dict(**common,nfe=0,jobs=jobs),t)
    with np.load(ref/'cache.npz',allow_pickle=False) as z:
        check(hash_arr(z['mask'])==doc['weights'],'M')
        for a in jobs:
            time_check(until,65)
            started=start_clock()
            n=m.count
            is_neutral=a.startswith('N')
            m.text=short if is_neutral else orig
            info=dict(**common,arm=a,short=is_neutral,privileged=a in ('TK','T0'),text=[hash_arr(t) for t in m.text[1:]])
            if a=='N0':
                y=m.decode(white(b,until))
                info.update(standalone=40)
                expected=40
            elif a in ('NU','NU_REPLAY'):
                y,fork,new=neutral(m,b,until)
                info.update(standalone=60,**new)
                expected=60
                if a=='NU_REPLAY':check(np.array_equal(y,np.load(dest/'NU.npy')),'neutral resume')
            elif a=='NM':
                if fork is not None:y,_,_=run_suffix(m,b,fork,fork[2],None,'BM',1.,until)
                else:y=np.load(dest/'NU.npy',allow_pickle=False)
                info.update(standalone=60,**new,copy_of='NU' if fork is None else None)
                expected=0 if fork is None else 3*(19-fork[1])
            elif a in ('T0','TK'):
                raw=occupancy(src)
                q=0 if a=='T0' else k
                if q is not None:
                    pack=cached_fork(b,z,doc,q)
                    y,log=apply_labels(m,b,pack,torch.from_numpy(raw).cuda(),until)
                    expected=3*(19-q)
                else:
                    y=np.load(ref/'BU.npy');log=[];expected=0
                    info.update(copy_of='BU')
                info.update(standalone=60,cut=q,occupancy_sha256=hash_arr(raw),mass=float(raw.mean()),trace=log)
            elif a in ('M4','BMcheck'):
                q=4 if a=='M4' else k
                if a=='M4' and k==4:
                    y=np.load(ref/'BM.npy',allow_pickle=False)
                    check(hash_arr(y)==read(ref/'BM.json')['rgb'],'R11 alias')
                    expected=0;info.update(copy_of='BM')
                else:
                    pack=cached_fork(b,z,doc,q)
                    y,_,_=run_suffix(m,b,pack,pack[2],None,'BM',1.,until)
                    expected=3*(19-min(q,k if k is not None else 19))
                if a=='BMcheck':check(np.array_equal(y,np.load(ref/'BM.npy')),'BM replay')
                info.update(standalone=60,cut=q)
            else:raise ValueError(a)
            check(m.count-n==expected,f'{a} count')
            persist(dest,a,y,dict(**info,nfe=m.count-n),started)
    m.text=orig

@torch.inference_mode()
def main(until):
    time_check(until,210)
    short=encode_short()
    m,b=init(OUT/'init')
    orig=m.text
    check(all(torch.equal(orig[i],short[i]) for i in (0,1)),'batch context')
    check(all(not torch.equal(orig[i],short[i]) for i in (2,3)),'neutral text')
    stamp=signature13()
    print('Valid prompts',now(),flush=True)
    batch(m,b,orig,short,PLAN['sources'][0],PLAN['seeds'][0],['BMcheck'],stamp,until)
    for phase in [PLAN['arms'][:5],['M4']]:
        for seed in PLAN['seeds']:
            for s in PLAN['sources']:
                batch(m,b,orig,short,s,seed,phase,stamp,until)
    print(now(),'R13 process NFE',m.count)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--until')
    main(p.parse_args().until)
