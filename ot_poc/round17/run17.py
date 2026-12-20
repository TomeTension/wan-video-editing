"""R17 full trajectories. Shared source computations only. No evaluation code in this module."""
from binding import ROOT,D,MODES,build,spec,step
import sys, time, argparse
sys.path.insert(0,str(ROOT.parent/'round15'))
from source_path import *
from probe import captions,fingerprint,PLAN
SIXTEEN=POC/'round16'
OUT=ROOT/'results'

def signature17():
    return sha((fingerprint()+''.join(sha((ROOT/f).read_bytes()) for f in
                ['design.json','binding.py','run17.py'])).encode())

def check_admission():
    a=read(BASE/'report/summary.json')
    b=read(SIXTEEN/'report/summary.json')
    check(a['binding_screen'] and b['screen'],'R15 and R16 checks required for full run')
    check(a['nfe']==176 and b['cases']==21 and b['controls']==7,'prior controls')
    check(D['sources']==PLAN['multi'] and PLAN['seed']==D['seed']==42,'input set')
    check(D['eta']==ETA and D['steps']==20 and D['astd'] is False,'schedule')

def prepare(m,s,sig,folder):
    t=start_clock()
    n=m.count
    z,info=source(m,s,D['seed'])
    root=BASE/'results'/'main'
    ref=read(root/(s+'.json'))
    path=root/(s+'.npy')
    check(ref['stamp']==fingerprint() and sha(path.read_bytes())==ref['file'],'R15 archive')
    check(all(ref[k]==info[k] for k in info),'R15 inputs')
    check([hash_arr(t) for t in m.text]==ref['embeddings'],'R15 caption embeddings')
    check(ref['states']==[hash_arr(path_state(m,z,i)) for i in D['sigmas']],'R15 exact source states')
    raw=np.load(path)
    side='right' if 'right' in PLAN['records'][s][1] else 'left'
    gates=build(raw,side)
    masks={k:torch.tensor(x,device='cuda',dtype=torch.float32)[None,None] for k,x in gates.items()}
    archive={i:torch.from_numpy(raw[j,0]).cuda()[None] for j,i in enumerate(D['sigmas'])}
    src={}
    for i in range(20):
        src[i]=archive[i] if i in archive else m.v(path_state(m,z,i),i,0)
    x0=path_state(m,z,0)
    first={j:m.v(x0,0,j) for j in [1,2,3]}
    check(m.count-n==21,'18 uncached source + 3 initial drives')
    common=dict(**info,text=ref['embeddings'],stamp=sig,prior=ref['file'])
    np.savez_compressed(folder/'masks.npz',**{k:np.asarray(v,np.float32) for k,v in gates.items()})
    record=dict(**common,nfe=m.count-n,seconds=start_clock()-t,finished=now(),
                peak_mib=torch.cuda.max_memory_allocated()/2**20,
                source_v=[hash_arr(src[i]) for i in range(20)],masks={k:hash_arr(v) for k,v in masks.items()})
    write(folder/f'common_{time.time_ns()}.json',record)
    return z,common,masks,src,first

def sample(m,s,sig):
    folder=OUT/s
    folder.mkdir(exist_ok=True,parents=True)
    jobs=[a for a in MODES if not done(folder,a,sig)]
    if not jobs:return
    z,common,masks,src,first=prepare(m,s,sig,folder)
    for a in jobs:
        t=start_clock()
        before=m.count
        key,cap,lam,cue=spec(a)
        M=masks[key]
        delta=torch.zeros_like(z)
        trace=[]
        for i,sigma in enumerate(m.sigmas[:-1]):
            dt=m.sigmas[i+1]-sigma
            if i==0:
                feedback=src[i]-src[i]
                drive=first[cue]-src[i]
            elif a=='Q0':
                check(torch.count_nonzero(delta).item()==0 and torch.count_nonzero(M).item()==0,'Q0')
                feedback=src[i]-src[i]
                # An exact zero map annihilates any finite drive. No call is needed here.
                drive=torch.zeros_like(src[i])
            else:
                xe=path_state(m,z,i)+delta
                v=m.v(xe,i,0)
                feedback=v-src[i]
                drive=m.v(xe,i,cue)-v
            delta,info=step(delta,feedback,drive,M,dt,cap,lam)
            trace.append(dict(i=i,**info))
        n=m.count-before
        check(n==(0 if a=='Q0' else 38),'suffix NFE')
        if a=='Q0':
            check(torch.equal(z+delta,z),'Q0 identity')
            rgb=np.load(SIXTEEN/'results'/s/'VAE.npy')
            check(hash_arr(rgb)==read(SIXTEEN/'results'/s/'VAE.json')['rgb'],'VAE archive')
        else:
            rgb=m.decode(z+delta)
        nominal=0 if a=='Q0' else 60 if key=='off' else 68
        doc=dict(**common,arm=a,gate=key,gate_hash=hash_arr(M),cap=cap,lam=lam,cue=cue,
                 nfe=n,standalone=nominal,trace=trace,reuse=a=='Q0')
        persist(folder,a,rgb,doc,t)

@torch.inference_mode()
def main():
    check_admission()
    t=time.perf_counter()
    words=[w for s in PLAN['records'] for w in captions(s,'main')]
    embeds=[x.cpu() for x in encode_list(words)]
    m,b=init(OUT/'init')
    sig=signature17()
    print(now(),'R17 setup',round(time.perf_counter()-t,2),sig,flush=True)
    for s in D['sources']:
        idx=list(PLAN['records']).index(s)*4
        m.text=[v.cuda() for v in embeds[idx:idx+4]]
        sample(m,s,sig)
    print(now(),'R17 NFE',m.count,'wall',round(time.perf_counter()-t,2),flush=True)
if __name__=='__main__':main()
