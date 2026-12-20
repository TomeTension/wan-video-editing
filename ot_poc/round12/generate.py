"""Independent R12 suffix interventions. Only R10 RGB input, forecast cache and setup."""
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
TEN=ROOT.parent/'round10'
sys.path.insert(0,str(TEN))
from fresh import (signature,VAL,PREV,init,read,write,check,hash_arr,sha,time_check,identical_noise,
                   v6,start_clock,bill_prefix,persist,done,np,CFG,ETA,now,torch)
from rollout import expand
from geometry import direction,needs,mult,standalone
OUT=ROOT/'results'
def stamp12():
    return sha((signature(TEN)+''.join(sha((ROOT/f).read_bytes()) for f in ('design.json','geometry.py','generate.py'))).encode())

def recovered(m,b,input_dir):
    doc=read(sorted(input_dir.glob('batch_*.json'))[-1])
    check(doc['stamp']==signature(TEN),'R10 stamp')
    s,k,seed=doc['scene'],doc['k'],doc['seed']
    src=np.load(VAL/s/'src.npy',allow_pickle=False)
    check(hash_arr(src)==doc['source'],'source')
    identical_noise(m,seed)
    v6.control(m,src)
    check(hash_arr(m.x0)==doc['noise'] and hash_arr(m.control.float())==doc['control'],'control/noise')
    check(doc['text']==[hash_arr(x) for x in (m.text[1],m.text[2],m.text[3],b.red)],'text')
    cache=input_dir/'cache.npz'
    check(doc['cache']==sha(cache.read_bytes()),'prefix cache')
    st=b.start()
    if k is None:return None,doc
    with np.load(cache,allow_pickle=False) as z:
        def tensor(name):return torch.from_numpy(z[name]).to('cuda')
        for i in range(k):st=b.advance(st,i,tensor(f'v{i}')+ETA*tensor(f'd{i}'))
        check(hash_arr(st[1])==doc['branch_input'] and hash_arr(z['mask'])==doc['weights'],'fork')
        return (b.copy_state(st),k,expand(tensor('mask')),tensor(f'v{k}'),tensor(f'd{k}'),tensor('c')),doc

def intervene(m,b,pack,a,until):
    state,k,M,vk,dk,ck=pack
    st=b.copy_state(state)
    alpha=None;stats=[]
    before=m.count
    for i in range(k,20):
        time_check(until,4)
        use_d,use_c=needs(a,i,k)
        if i==k:v,d,c=vk,dk,ck
        else:
            w,n=(b.velocity(st,i,j) for j in (3,1))
            v=n+CFG*(w-n)
            d=b.velocity(st,i,2)-w if use_d else None
            c=b.velocity(st,i,4)-w if use_c else None
        u,alpha,log=direction(a,d if use_d else None,c if use_c else None,M,i,k,alpha)
        st=b.advance(st,i,v+(ETA*mult(a))*u)
        stats.append(dict(i=i,d=use_d,c=use_c,**log))
    n=m.count-before
    check(torch.isfinite(st[1]).all().item(),'latent')
    check(n==standalone(a,k)-3*(k+1)-int(needs(a,k,k)[1]),'standalone work')
    return m.decode(st[1]),stats
def tag(s,k):return f'{s}_{k}'
def run_batch(m,b,s,seed,arms,sig,until):
    dest=OUT/tag(s,seed);dest.mkdir(exist_ok=True)
    base=TEN/'results'/dest.name
    todo=[a for a in arms if not done(dest,a,sig)]
    if not todo:return
    start=start_clock()
    n=m.count
    pack,doc=recovered(m,b,base)
    k=doc['k']
    common={j:doc[j] for j in ['scene','seed','control','weights','k','noise','source','branch_input','cache']}
    common['stamp']=sig
    check(n==m.count,'recover forward calls')
    bill_prefix(dest,dict(**common,nfe=0),start)
    for a in todo:
        time_check(until,75)
        start=start_clock()
        n0=m.count
        if k is None:y,stats=np.load(base/'BU.npy',allow_pickle=False),[]
        else:y,stats=intervene(m,b,pack,a,until)
        if a=='H':check(np.array_equal(y,np.load(base/'H.npy',allow_pickle=False)),'cached H replay')
        meta=dict(**common,arm=a,standalone=standalone(a,k),nfe=m.count-n0,steps=stats,
            q=mult(a),verified=a=='H',fallback=k is None)
        persist(dest,a,y,meta,start)
@torch.inference_mode()
def main(until):
    time_check(until,190)
    plan=read(ROOT/'design.json');sig=stamp12()
    m,b=init(OUT/'init')
    for phase in plan['phases']:
        for seed in phase['seeds']:
            for s in phase['sources']:
                run_batch(m,b,s,seed,phase['arms'],sig,until)
    print(now(),'R12 process NFE',m.count,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--until')
    main(p.parse_args().until)
