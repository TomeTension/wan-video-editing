"""R18 development sampling. Follow the R17 source path without reading any instance mask."""
from rules import R,D,edit,maps
import sys,time
sys.path[:0]=[str(R.parent/f'round{n}') for n in (17,16,15)]
from source_path import *
from anchoring import legacy
from probe import captions,PLAN,fingerprint
from run17 import signature17
import binding
from rules import D
Z=POC/'round17'
OUT=R/'results'
ARMS=list(D['arms'])[1:]
def stamp18():
    return sha((signature17()+''.join(sha((R/f).read_bytes()) for f in
                ('design.json','rules.py','run18.py'))).encode())

def tensor(x):return torch.as_tensor(x,device='cuda',dtype=torch.float32).reshape(1,1,5,32,56)
def norm(x):return float(torch.linalg.vector_norm(x.double()))
def cosine(x,y):
    return float((x.double()*y.double()).sum())/max(norm(x)*norm(y),1.e-30)
def budget(mode):
    # Conventional calls without shared source. The s map shares two v00 with the source path.
    return 80 if mode[0]=='C' else 60 if mode=='B0' else 72 if mode in ('B3','B5','B6') else 66

def sample(m,z,src,initial,masks,folder,jobs,base):
    for arm in jobs:
        t=start_clock()
        n=m.count
        mode,req=arm[:-1],arm[-1]
        contrast=mode.startswith('C')
        cue=1 if req=='A' else 2
        delta=torch.zeros_like(z)
        trace=[]
        for i,sigma in enumerate(m.sigmas[:-1]):
            dt=m.sigmas[i+1]-sigma
            if i==0:
                v=src[i]
                d=initial[cue]-v
                alt=initial[3-cue]-v if contrast else None
            else:
                xe=path_state(m,z,i)+delta
                v=m.v(xe,i,0)
                d=m.v(xe,i,cue)-v
                alt=m.v(xe,i,3-cue)-v if contrast else None
            u,report=edit(d,alt,masks,mode,req)
            feedback=v-src[i]
            delta=delta+dt*(feedback+ETA*u)
            check(torch.isfinite(delta).all().item(),'stable')
            trace.append(dict(i=i,dt=dt,sigma=sigma,feedback=norm(feedback),cosine=cosine(feedback,u),
                              delta=norm(delta),**report))
        nfe=m.count-n
        check(nfe==(57 if contrast else 38),'trial budget')
        y=m.decode(z+delta)
        persist(folder,arm,y,dict(**base,arm=arm,nfe=nfe,standalone=budget(mode),
                     trace=trace,final_latent=hash_arr(z+delta)),t)

def replay(m,z,src,initial,folder,base):
    # Sum the two contributions along this exact trajectory. These are not open-loop counterfactuals.
    n=m.count
    t=start_clock()
    old=Z/'results'/base['scene']
    ref=read(old/'Full.json')
    M=tensor(np.load(old/'masks.npz')['M'])
    check(hash_arr(M)==ref['gate_hash'] and ref['stamp']==signature17(),'R17 M')
    delta=torch.zeros_like(z)
    sem=torch.zeros_like(z)
    fb=torch.zeros_like(z)
    trace=[]
    for i,sigma in enumerate(m.sigmas[:-1]):
        dt=m.sigmas[i+1]-sigma
        xe=path_state(m,z,i)+delta
        v=src[i] if i==0 else m.v(xe,i,0)
        d=(initial[3] if i==0 else m.v(xe,i,3))-v
        feedback=v-src[i]
        new,r=binding.step(delta,feedback,d,M,dt,ref['cap'],ref['lam'])
        check(all(abs(x-ref['trace'][i][k])<1.e-6 for k,x in r.items()),'trace R17')
        u=r['a']*(M*d)
        raw=delta+dt*(feedback+ETA*r['a']*(M*d))
        den=1.+ref['lam']*abs(dt)*(1.-M).square()
        check(torch.equal(raw/den,new),'numerical replay')
        sem=(sem+dt*ETA*u)/den
        fb=(fb+dt*feedback)/den
        trace.append(dict(i=i,before=norm(raw),after=norm(new),ratio=norm(new)/norm(raw),
            injected=r['injected']/r['drive'],sem=norm(sem),fb=norm(fb),cos=cosine(sem,fb),
            err=norm(new-sem-fb)/norm(new)))
        delta=new
    check(m.count-n==38 and hash_arr(m.decode(z+delta))==ref['rgb'],'RGB replay')
    write(folder/'Full_replay.json',dict(**base,arm='Full_replay',rgb=ref['rgb'],trace=trace,
            seconds=start_clock()-t,nfe=m.count-n,peak_mib=torch.cuda.max_memory_allocated()/2**20,finished=now()))
    print(now(),folder.name,'Full replay RGB identical',flush=True)
def trial(m,s,signature):
    folder=OUT/s
    folder.mkdir(exist_ok=True,parents=True)
    jobs=[k+r for k in ARMS for r in 'AB' if not done(folder,k+r,signature)]
    replay_needed=not (folder/'Full_replay.json').is_file()
    if not jobs and not replay_needed:return
    t=start_clock()
    before=m.count
    z,info=source(m,s,D['seed'])
    path=BASE/'results/main'/(s+'.npy')
    prior=read(path.with_suffix('.json'))
    ref=read(next((Z/'results'/s).glob('common_*.json')))
    check(prior['file']==sha(path.read_bytes()) and prior['stamp']==fingerprint(),'R15 raw')
    check(ref['stamp']==signature17() and all(ref[k]==prior[k]==y for k,y in info.items()),'matched reference')
    check([hash_arr(x) for x in m.text]==ref['text']==prior['embeddings'],'same instructions')
    check([hash_arr(path_state(m,z,i)) for i in D['sigmas']]==prior['states'],'aligned states')
    raw=np.load(path)
    side='right' if 'right' in PLAN['records'][s][1] else 'left'
    masks={k:tensor(x) for k,x in maps(raw,side).items()}
    masks['H'],wh=legacy(s,D['seed'])
    check(masks['H'].shape==masks['posA'].shape and masks['H'].dtype==torch.float32,'H')
    src={i:torch.from_numpy(raw[j,0]).cuda()[None] for j,i in enumerate(D['sigmas'])}
    for i in range(20):
        if i not in src:src[i]=m.v(path_state(m,z,i),i,0)
    check([hash_arr(src[i]) for i in range(20)]==ref['source_v'],'R17 reference velocity path')
    initial={c:m.v(path_state(m,z,0),0,c) for c in range(1,4 if replay_needed else 3)}
    check(m.count-before==18+len(initial),'prefix')
    base=dict(**info,stamp=signature,text=ref['text'],raw=prior['file'],legacy=wh,
              masks={k:hash_arr(x) for k,x in masks.items()})
    np.savez_compressed(folder/'maps.npz',**{k:x.cpu().numpy() for k,x in masks.items()})
    write(folder/f'prep_{time.time_ns()}.json',dict(**base,nfe=m.count-before,seconds=start_clock()-t,
          peak_mib=torch.cuda.max_memory_allocated()/2**20,finished=now()))
    if replay_needed:replay(m,z,src,initial,folder,base)
    sample(m,z,src,initial,masks,folder,jobs,base)

@torch.inference_mode()
def main():
    t=time.perf_counter()
    sig=stamp18()
    check(D['sources']==PLAN['multi'] and D['eta']==ETA and not D['astd'] and not D['prox'],'settings')
    words=[w for s in PLAN['records'] for w in captions(s,'main')]
    emb=[x.cpu() for x in encode_list(words)]
    m,b=init(OUT/'init')
    print(now(),'R18 setup',round(time.perf_counter()-t,2),sig,flush=True)
    for s in D['sources']:
        i=list(PLAN['records']).index(s)*4
        m.text=[x.cuda() for x in emb[i:i+4]]
        trial(m,s,sig)
    print(now(),'R18 development NFE',m.count,'wall',round(time.perf_counter()-t,2),flush=True)
if __name__=='__main__':main()
