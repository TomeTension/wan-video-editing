"""R14 2 x 2 prompt crossover, RGB only. Both axes evaluated at each branch's own state."""
from pathlib import Path
import sys,argparse
BASE=Path(__file__).resolve().parent
THIRTEEN=BASE.parent/'round13'
sys.path.insert(0,str(THIRTEEN))
from diagnose import (np,torch,read,sha,write,hash_arr,check,persist,start_clock,bill_prefix,done,now,time_check,
                      ELEVEN,encode_short,signature13,init,identical_noise,v6,CFG,ETA,update_terms)
RULE=read(BASE/'design.json')
OUT=BASE/'results'
def version14():
    return sha((signature13()+sha((BASE/'cross.py').read_bytes())+sha((BASE/'design.json').read_bytes())).encode())
def record(t):
    return [hash_arr(v) for v in t[1:]]
def both(s,seed,m,b,text,sig,until):
    key=f'{s}_{seed}'
    folder=OUT/key;folder.mkdir(exist_ok=True)
    tasks=[a for a in RULE['arms'] if not done(folder,a,sig)]
    if not tasks:return
    time_check(until,55*len(tasks)+10)
    start=start_clock()
    ns=m.count
    old=ELEVEN/'results'/key
    short=THIRTEEN/'results'/key
    o=read(old/'BU.json');u=read(short/'NU.json')
    x=np.load(ELEVEN/'inputs'/s/'src.npy',allow_pickle=False)
    check(hash_arr(x)==u['source']==o['source'],'input')
    identical_noise(m,seed)
    v6.control(m,x)
    check(record(text['O'])==o['text'][:3] and record(text['N'])==u['text'],'prompt')
    check(u['stamp']==signature13(),'R13 provenance')
    check(hash_arr(m.x0)==u['noise']==o['noise'] and hash_arr(m.control.float())==u['control']==o['control'],'condition')
    check(sha((old/'cache.npz').read_bytes())==u['cache'],'initial R11 cache')
    with np.load(old/'cache.npz',allow_pickle=False) as z:
        vo,do=[torch.from_numpy(z[k]).cuda() for k in ('v0','d0')]
    m.text=text['N']
    vn,dn=update_terms(b,b.start(),0)
    check(abs(b.support(dn)-u['coverage'][0])<1e-7,'short replay')
    check(m.count-ns==3,'shared first step')
    init_v={'O':vo,'N':vn};init_d={'O':do,'N':dn}
    v=do.double();w=dn.double()
    norm=lambda x:float(torch.linalg.vector_norm(x))
    common=dict(scene=s,seed=seed,stamp=sig,source=o['source'],control=o['control'],noise=o['noise'],
        O=record(text['O']),N=record(text['N']))
    # Cache step-0 contrasts only for separate offline analysis.
    np.save(folder/'short_d0.npy',dn.cpu().numpy(),allow_pickle=False)
    bill_prefix(folder,dict(**common,nfe=3,cosine=float((v*w).sum())/(norm(v)*norm(w)),
                ratio=norm(w)/norm(v),d0_N=hash_arr(dn),d0_O=hash_arr(do)),start)
    for arm in tasks:
        time_check(until,54)
        a,h=arm
        check(a!=h,'not a cross')
        start=start_clock()
        before=m.count
        state=b.start()
        trace=[]
        for i in range(20):
            time_check(until,5)
            if i==0:base,d=init_v[a],init_d[h]
            else:
                m.text=text[a]
                wa,n=[b.velocity(state,i,j) for j in (3,1)]
                base=n+CFG*(wa-n)
                m.text=text[h]
                wh,br=[b.velocity(state,i,j) for j in (3,2)]
                d=br-wh
            trace.append(dict(i=i,magnitude=norm(d)))
            state=b.advance(state,i,base+ETA*d)
        check(torch.isfinite(state[1]).all().item(),'nonfinite')
        y=m.decode(state[1])
        check(m.count-before==76,'cross condition cost')
        persist(folder,arm,y,dict(**common,nfe=76,standalone=80,arm=arm,trace=trace),start)
@torch.inference_mode()
def main(until):
    time_check(until,175)
    short=encode_short()
    m,b=init(OUT/'init')
    text={'O':m.text,'N':short}
    check(torch.equal(text['O'][1],text['N'][1]),'shared negative condition')
    sig=version14()
    for s in RULE['sources']:
        both(s,RULE['seed'],m,b,text,sig,until)
    print(now(),'R14 process NFE',m.count)
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--until')
    main(cli.parse_args().until)
