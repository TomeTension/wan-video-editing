"""R10/11 fresh noise, fresh sources and R6 event. No mask annotations or scores."""
from pathlib import Path
import argparse, sys, os
HERE=Path(__file__).resolve().parent
NINE=HERE.parent/'round9'
sys.path.insert(0,str(NINE))
from rollout import (torch,np,read,write,check,hash_arr,sha,time_check,init,version,identical_noise,
    start_clock,run_suffix,persist,done,bill_prefix,now,VAL,PREV,CFG,ETA,STEPS,v6)
from trial import provenance
from branches import arr,save_array

def signature(root):
    return sha((version()+provenance()+sha((HERE/'fresh.py').read_bytes())+sha((root/'design.json').read_bytes())).encode())
def white(b,until):
    st=b.start()
    for i in range(STEPS):
        time_check(until,3)
        w,n=(b.velocity(st,i,c) for c in (3,1))
        st=b.advance(st,i,n+CFG*(w-n))
    return st[1]

def fork(b,until):
    st=b.start()
    cv=[];cache={}
    for i in range(STEPS):
        time_check(until,4)
        w,n,r=[b.velocity(st,i,c) for c in (3,1,2)]
        d=r-w;v=n+CFG*(w-n)
        cache[f'v{i}']=arr(v)
        cache[f'd{i}']=arr(d)
        cv.append(float(b.support(d)))
        if i==0:first=d
        if i==1:
            M,overlap=b.gate(first,d)
            threshold=1.2*sum(cv)/2
        if i>=2 and cv[i]>threshold and overlap is not None:
            c=b.velocity(st,i,4)-w
            cache['c']=arr(c)
            return (b.copy_state(st),i,M,v,d,c),cv,threshold,overlap,cache,None
        st=b.advance(st,i,v+ETA*d)
    return (None,None,M,None,None,None),cv,threshold,overlap,cache,st[1]

def standalone(a,k):
    if a=='W0':return 40
    if k is None:return 60
    if a in ('H','C'):return 60+(20-k)
    if a=='stop':return 40+k+1
    if a in ('RU','RM'):return 61
    return 60

def prior(s,a):
    if a in ('W0','BU','BM','stop'):
        return VAL/s/'arms'/({'BU':'T2','BM':'mask'}.get(a,a)+'.npy')
    if a in ('RU','RM'):return PREV/s/('late_red'+('_mask' if a=='RM' else '')+'.npy')
    return NINE/'results'/s/f'B_{a}_100.npy'
def new_batch(m,b,root,s,seed,arms,stamp,replay,until):
    out=root/'results'/f'{s}_{seed}'
    out.mkdir(exist_ok=True)
    todo=[a for a in arms if not done(out,a,stamp)]
    if not todo:return
    time_check(until,120)
    start=start_clock()
    n=m.count
    srcfolder=(root/'inputs' if (root/'inputs').exists() else VAL)/s
    src=np.load(srcfolder/'src.npy',allow_pickle=False)
    check(src.dtype==np.uint8 and src.shape==(17,256,448,3),'input')
    identical_noise(m,seed)
    v6.control(m,src)
    common=dict(scene=s,seed=seed,stamp=stamp,replay=replay,source=hash_arr(src),control=hash_arr(m.control.float()),
        noise=hash_arr(m.x0),text=[hash_arr(x) for x in (m.text[1],m.text[2],m.text[3],b.red)])
    if srcfolder.parent==VAL:
        prev=read(PREV/s/'identity.json')
        check(prev['source']==common['source'] and prev['control']==common['control'],'archived control')
    else:check(common['source']==read(srcfolder/'source.json')['source'],'new source integrity')
    pack,cv,threshold,overlap,cache,fallback=fork(b,until)
    st,k,M,*_=pack
    nf=m.count-n
    check(nf==(3*(k+1)+1 if k is not None else 60),'fork count')
    common.update(k=k,branch_input=hash_arr(st[1]) if st is not None else None,weights=hash_arr(M))
    for path in out.glob('batch_*.json'):
        doc=read(path)
        check(all(doc[u]==v for u,v in common.items()),'inconsistent resumed branch')
    cache['mask']=arr(M)
    with (out/'cache.part').open('wb') as f:np.savez(f,**cache)
    os.replace(out/'cache.part',out/'cache.npz')
    bill_prefix(out,dict(**common,nfe=nf,support=cv,threshold=threshold,overlap=overlap,
        cache=sha((out/'cache.npz').read_bytes())),start)
    print(s,seed,'cut',k,'threshold',round(threshold,4),'fallback',k is None)
    for a in todo:
        time_check(until,85)
        start=start_clock()
        before=m.count
        detail=[]
        if a=='W0':
            y=m.decode(white(b,until))
            check(m.count-before==40,'W0')
        elif k is None:
            y=m.decode(fallback) if a=='BU' else np.load(out/'BU.npy',allow_pickle=False)
        else:
            y,_,detail=run_suffix(m,b,pack,M,None,a,1.,until)
        if replay:
            check(np.array_equal(y,np.load(prior(s,a),allow_pickle=False)),'replay '+a)
        z=dict(**common,nfe=m.count-before,arm=a,standalone=standalone(a,k),steps=detail,
            fallback_to='BU' if k is None and a not in ('BU','W0') else None)
        persist(out,a,y,z,start)

@torch.inference_mode()
def main(root,until,*,only_replay=False):
    rule=read(root/'design.json')
    check(rule['q']==1 and (STEPS,CFG,ETA)==(20,5.,2.8125),'protocol')
    check(not read(VAL.parent/'protocol.json')['astd'],'astd disabled')
    time_check(until,200)
    m,b=init(root/'results'/'init')
    stamp=signature(root)
    orig=read(PREV/'car-turn'/'identity.json')
    check([hash_arr(m.text[i]) for i in (1,2,3)]==orig['text'] and hash_arr(b.red)==orig['red_key'],'text')
    check(provenance()==orig['version'],'older code changed')
    jobs=[(s,k,True) for s,k in rule['replay']]
    if not only_replay:jobs+=[(s,k,False) for k in rule['seeds'] for s in rule['sources']]
    for s,k,replay in jobs:
        new_batch(m,b,root,s,k,rule['arms'],stamp,replay,until)
    print(now(),root.name,'process NFE',m.count)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--study',type=int,choices=[10,11],default=10)
    p.add_argument('--until')
    p.add_argument('--only-replay',action='store_true')
    a=p.parse_args()
    main(HERE.parent/f'round{a.study}',a.until,only_replay=a.only_replay)
