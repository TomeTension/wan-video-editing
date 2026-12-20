"""R18-D. No annotations or selection metadata loaded during inference."""
from run18 import *
CONFIG=R/'prompts.json'
def version():
    return sha((stamp18()+sha(CONFIG.read_bytes())+sha((R/'locked.json').read_bytes())+
                sha(Path(__file__).read_bytes())).encode())
def build_h(m,b):
    # Exact first two steps used by R11, including the state after the CFG-guided first step.
    st=b.start()
    for i in (0,1):
        w,n,r=[b.velocity(st,i,c) for c in (3,1,2)]
        d=r-w
        if i==0:
            first=d
            st=b.advance(st,i,(n+CFG*(w-n))+ETA*d)
        else:
            small,_=b.gate(first,d)
            H=expand(small).reshape(1,1,5,32,56)
            check(H.dtype==torch.float32 and float(H.min())>=0 and float(H.max())<=1,'H')
            return H

def prepare(m,s,hash_rgb):
    rgb=np.load(R/'inputs'/s/'src.npy',allow_pickle=False)
    check(rgb.shape==(17,256,448,3) and rgb.dtype==np.uint8 and hash_arr(rgb)==hash_rgb,'RGB')
    identical_noise(m,D['seed'])
    frames,mask,refs=m.pipe.preprocess_conditions([Image.fromarray(f) for f in rgb],
                           None,None,1,256,448,17,torch.float32,'cuda')
    check(float(mask.min())==1 and not refs[0],'full control')
    c=m.pipe.prepare_video_latents(frames,mask,refs,None,'cuda')
    check(c.dtype==torch.float32 and c.shape==(1,32,5,32,56),'VAE')
    z=c[:,16:32].contiguous().clone()
    m.control=torch.cat([c,m.pipe.prepare_masks(mask,refs,None)],dim=1).to(torch.bfloat16)
    return z,dict(scene=s,seed=D['seed'],source=hash_rgb,noise=hash_arr(m.x0),
                  control=hash_arr(m.control.float()),latent=hash_arr(z),mirror=False)

def captions18(row):
    a,A,b,B=row['record']
    words=[]
    for i,j in ('00','10','01','11'):
        x='bright red' if i=='1' else a
        y='bright red' if j=='1' else b
        words.append(f'A street scene. The {A} is {x}. The {B} is {y}.')
    check(len(set(words))==4 and row['side'] in A,'unique prompt contrasts')
    return words
def generate(m,b,s,cue,default,emb,arms,sig):
    folder=OUT/s
    folder.mkdir(exist_ok=True,parents=True)
    jobs=[k+r for k in arms for r in 'AB' if not done(folder,k+r,sig)]
    vae=not done(folder,'VAE',sig)
    if not jobs and not vae:return
    t=start_clock()
    n=m.count
    m.text=default
    z,info=prepare(m,s,cue['rgb'])
    H=build_h(m,b)
    check(m.count-n==6,'two-step H')
    m.text=[v.cuda() for v in emb]
    src={i:m.v(path_state(m,z,i),i,0) for i in range(20)}
    initial={j:m.v(path_state(m,z,0),0,j) for j in [1,2]}
    # Archive both states as an independent mechanism check even if position wins.
    raw=np.stack([np.stack([src[i][0].cpu().numpy()]+
            [m.v(path_state(m,z,i),i,c)[0].cpu().numpy() for c in (1,2,3)]) for i in D['sigmas']])
    check(m.count-n==34 and raw.shape==(2,4,16,5,32,56),'prefix')
    masks={k:tensor(v) for k,v in maps(raw,cue['side']).items()}
    masks['H']=H
    record=dict(**info,stamp=sig,text=[hash_arr(t) for t in m.text],words=captions18(cue),
                raw=hash_arr(raw),masks={k:hash_arr(x) for k,x in masks.items()},
                source_v=[hash_arr(src[i]) for i in range(20)])
    for f in folder.glob('prep_*.json'):
        a=read(f)
        check(all(a[k]==v for k,v in record.items()),'identical resume')
    np.save(folder/'velocity.npy',raw,allow_pickle=False)
    np.savez_compressed(folder/'maps.npz',**{k:x.cpu().numpy() for k,x in masks.items()})
    write(folder/f'prep_{time.time_ns()}.json',dict(**record,nfe=m.count-n,seconds=start_clock()-t,
          peak_mib=torch.cuda.max_memory_allocated()/2**20,finished=now()))
    if vae:
        t=start_clock()
        persist(folder,'VAE',m.decode(z),dict(**record,arm='VAE',nfe=0,standalone=0),t)
    sample(m,z,src,initial,masks,folder,jobs,record)

@torch.inference_mode()
def main():
    t=time.perf_counter()
    sig=version()
    plan=read(CONFIG)
    lock=read(R/'locked.json')
    arms=lock['arms']
    check(len(arms)==3 and arms[0]=='B0' and arms[1] in ('B2','B3','B4','B5')
              and arms[2] in ('C1','C2','C3','C4'),'one global winner per family')
    check(lock['design']==sha((R/'design.json').read_bytes()) and len(plan)==5,'frozen rules')
    words=[w for row in plan.values() for w in captions18(row)]
    emb=[x.cpu() for x in encode_list(words)]
    m,b=init(OUT/'initD')
    default=m.text
    print(now(),'R18 holdout setup',round(time.perf_counter()-t,2),sig,arms,flush=True)
    for j,(s,row) in enumerate(plan.items()):
        generate(m,b,s,row,default,emb[4*j:4*j+4],arms,sig)
    print(now(),'R18 holdout NFE',m.count,'wall',round(time.perf_counter()-t,2),flush=True)
if __name__=='__main__':main()
