"""Probe four conditions on two noised source states. No labels in inference."""
from source_path import *
import argparse
PLAN=read(BASE/'design.json')
OUT=BASE/'results'

def captions(scene, mode):
    a,A,b,B=PLAN['records'][scene]
    if mode=='mirror':
        def flip(s):
            return s.replace('right','@@R').replace('left','right').replace('@@R','left')
        A,B=flip(A),flip(B)
    texts=[]
    for i,j in PLAN['conditions']:
        x='bright red' if i=='1' else a
        y='bright red' if j=='1' else b
        if mode=='reverse':
            t=f'In the street video, the {B} is {y}. The {A} is {x}.'
        elif mode=='balanced':
            u='bright red' if i=='1' else 'unchanged'
            v='bright red' if j=='1' else 'unchanged'
            t=f'The original {a} {A} is now {u}. The original {b} {B} is now {v}.'
        else:
            t=f'A street scene. The {A} is {x}. The {B} is {y}.'
        texts.append(t)
    check(len(set(texts))==4,'caption contrast')
    return texts

def fingerprint():
    return sha((base_version()+sha(Path(__file__).read_bytes())+sha((BASE/'design.json').read_bytes())).encode())

@torch.inference_mode()
def run(modes):
    t0=time.perf_counter()
    stamp=fingerprint()
    tasks=[]
    for mode in modes:
        for scene in (PLAN['records'] if mode=='main' else PLAN['multi']):
            folder=OUT/mode
            folder.mkdir(exist_ok=True,parents=True)
            p=folder/(scene+'.json')
            if p.exists():
                prev=read(p)
                check(prev['stamp']==stamp and prev['file']==sha(p.with_suffix('.npy').read_bytes()),'stale probe')
            else:
                tasks.append((mode,scene,captions(scene,mode)))
    if not tasks:return
    print(now(),'encoding',len(tasks)*4,'captions',flush=True)
    # Split text encoding into small batches. Keep only the embeddings until VACE is loaded.
    vectors=[]
    for i in range(0,len(tasks),7):
        emb=encode_list([x for _,_,part in tasks[i:i+7] for x in part])
        vectors.extend([x.detach().cpu() for x in emb])
        del emb
    m,b=init(OUT/'init')
    steps=[int(np.argmin(abs(np.array(m.sigmas[:-1])-x))) for x in PLAN['sigma']]
    check(steps==[9,15], 'grid mismatch')
    print(now(),'setup',round(time.perf_counter()-t0,2),flush=True)
    for k,(mode,scene,words) in enumerate(tasks):
        started=start_clock()
        before=m.count
        z,info=source(m,scene,PLAN['seed'],mode=='mirror')
        m.text=[x.cuda() for x in vectors[4*k:4*k+4]]
        stack=[]
        coords=[]
        for i in steps:
            xs=path_state(m,z,i)
            coords.append(hash_arr(xs))
            vals=torch.stack([m.v(xs,i,j)[0] for j in range(4)])
            check(torch.isfinite(vals).all().item(),'velocity')
            stack.append(vals.cpu().numpy())
        raw=np.stack(stack)
        check(raw.shape==(2,4,16,5,32,56) and m.count-before==8,'budget')
        f=OUT/mode/(scene+'.npy')
        save_array(f,raw)
        meta=dict(**info,stamp=stamp,words=words,embeddings=[hash_arr(t) for t in m.text],
                  mode=mode,steps=steps,sigmas=[m.sigmas[i] for i in steps],states=coords,
                  file=sha(f.read_bytes()),nfe=m.count-before,seconds=start_clock()-started,
                  peak_mib=torch.cuda.max_memory_allocated()/2**20,finished=now())
        write(f.with_suffix('.json'),meta)
        print(now(),mode,scene,meta['nfe'],round(meta['seconds'],2),flush=True)
    print(now(),'R15 NFE',m.count,'wall',round(time.perf_counter()-t0,2),flush=True)
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('modes',choices=PLAN['variants'],nargs='+')
    run(cli.parse_args().modes)
