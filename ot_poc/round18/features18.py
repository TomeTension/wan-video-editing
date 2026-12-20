"""Pre-graph exploratory check. Extract exact 00 main block outputs. No labels or edits."""
from holdout import R,CONFIG,prepare,captions18,OUT
from run18 import source,path_state,encode_list,captions,PLAN,D,init,read,write,sha,hash_arr,check,now,time,np,torch,BASE,start_clock
from pathlib import Path
OPT=read(R/'features.json')
CACHE=R/'features'
def probe(m,s,hold,stamp):
    f=CACHE/(s+'.json')
    if f.exists():
        doc=read(f)
        check(doc['stamp']==stamp and all(sha((CACHE/k).read_bytes())==h for k,h in doc['features'].items()),'cached tap')
        return
    start=start_clock()
    n=m.count
    if hold:
        ref=read(next((OUT/s).glob('prep_*.json')))
        z,info=prepare(m,s,read(CONFIG)[s]['rgb'])
        expected=ref['text']
        raw=np.load(OUT/s/'velocity.npy')
        check(hash_arr(raw)==ref['raw'],'holdout archive')
    else:
        path=BASE/'results/main'/(s+'.npy')
        ref=read(path.with_suffix('.json'))
        check(sha(path.read_bytes())==ref['file'],'dev archive')
        z,info=source(m,s,D['seed'])
        expected=ref['embeddings']
        raw=np.load(path)
    check([hash_arr(t) for t in m.text]==expected and all(v==ref[k] for k,v in info.items()),'input')
    blocks=m.pipe.transformer.blocks
    check(len(blocks)==30 and tuple(m.pipe.transformer.config.patch_size)==(1,2,2),'token layout')
    features={}
    velocities=[]
    for j,i in enumerate(OPT['steps']):
        taps={}
        def copy_block(k):
            def hook(module,args,x):
                check(x.shape==(1,2240,1536),'shape')
                taps[k]=x.detach().cpu().float().reshape(5,16,28,1536).numpy()
            return hook
        handles=[blocks[k-1].register_forward_hook(copy_block(k)) for k in OPT['blocks']]
        try:
            v=m.v(path_state(m,z,i),i,0)
        finally:
            for h in handles:h.remove()
        check(np.array_equal(v[0].cpu().numpy(),raw[j,0]),'exact v00 replay with read-only hooks')
        velocities.append(hash_arr(v))
        check(set(taps)==set(OPT['blocks']),'hooks')
        for k,x in taps.items():
            check(np.isfinite(x).all(),'finite')
            path=CACHE/f'{s}_s{i}_b{k}.npy'
            np.save(path,x,allow_pickle=False)
            features[path.name]=sha(path.read_bytes())
    check(m.count-n==2,'feature budget')
    write(f,dict(**info,stamp=stamp,features=features,velocities=velocities,nfe=m.count-n,
           seconds=start_clock()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20,finished=now()))
    print(now(),s,'matched 00, 2 calls',flush=True)
@torch.inference_mode()
def main():
    t=time.perf_counter()
    sig=sha(Path(__file__).read_bytes()+(R/'features.json').read_bytes()+(R/'prompts.json').read_bytes())
    CACHE.mkdir(exist_ok=True)
    plan=read(CONFIG)
    dev=[w for s in PLAN['records'] for w in captions(s,'main')]
    hoi=[w for row in plan.values() for w in captions18(row)]
    batches=[[x.cpu() for x in encode_list(words)] for words in (dev,hoi)]
    m,b=init(CACHE/'init')
    print(now(),'feature setup',round(time.perf_counter()-t,2),sig,flush=True)
    for hold,group in enumerate([D['sources'],list(plan)]):
        for s in group:
            i=list(plan if hold else PLAN['records']).index(s)*4
            m.text=[x.cuda() for x in batches[hold][i:i+4]]
            probe(m,s,hold,sig)
    print(now(),'feature NFE',m.count,'wall',round(time.perf_counter()-t,2),flush=True)
if __name__=='__main__':main()
