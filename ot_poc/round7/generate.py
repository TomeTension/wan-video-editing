"""R7 Wan adapter. Place round7/ next to round6/ in ot_poc.
--example-plan needs no project files or torch. --plan inspects R6 traces.
"""
import argparse
import copy
import importlib
import inspect
import json
from pathlib import Path
import sys
import time
from contextlib import contextmanager

import numpy as np
from branches import (ETA, CFG, STEPS, ALL, CORE, PLAIN, LATE, EVENTS,
                      arr, hash_arr, sha, check, read, write, save_array,
                      plan, shared_experiment)

HERE=Path(__file__).resolve().parent
DEFAULT_TEXT="A bright red car driving along a road surrounded by trees."


def digest_file(p):
    return sha(Path(p).read_bytes())


def layout(poc,scene):
    return poc/'round6'/'validation'/scene


def parse():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--poc',type=Path,default=HERE.parent)
    parser.add_argument('--out',type=Path,default=HERE/'results')
    parser.add_argument('--scenes',nargs='+')
    parser.add_argument('--arms',nargs='+',choices=ALL,default=list(CORE))
    parser.add_argument('--probe',action='store_true',help='Also measure red at 0 and k-1 on bright prefix.')
    parser.add_argument('--probe-only',action='store_true',help='Measure red at 0,k-1,k without generating videos.')
    parser.add_argument('--full-red',action='store_true',help='Add both full plain-red arms.')
    parser.add_argument('--timing-swap',action='store_true',help='Add a fixed permutation of trigger times across five R6 clips.')
    parser.add_argument('--example-plan',action='store_true',help='Dry budget from the five published events, no project imports.')
    parser.add_argument('--plan',action='store_true',help='Dry budget from local R6 traces, ignoring R7 hits.')
    parser.add_argument('--red-text',type=Path,help='Override red embedding from the R6 encoder: .npy or .npz with --red-key')
    parser.add_argument('--red-key',help='Explicit embedding array key in --red-text .npz')
    parser.add_argument('--bright-prompt',default=DEFAULT_TEXT,help='Exact R6 positive string. Used for automatic paired encoding.')
    args=parser.parse_args()
    if args.probe_only:
        args.probe=True
        args.arms=[]
    else:
        if args.full_red:
            args.arms.extend(PLAIN)
        if args.timing_swap:
            args.arms.append('timing_swap')
    args.arms=list(dict.fromkeys(args.arms))
    args.poc=args.poc.resolve()
    args.out=args.out.resolve()
    return args


def needs_text(arms,probe):
    return probe or any(k in (*PLAIN,*LATE) for k in arms)


def get_inputs(args):
    if args.example_plan:
        return {s:{'event':EVENTS[s],"overlap":1.0} for s in (args.scenes or EVENTS)}
    r6=args.poc/'round6'
    protocol=r6/'protocol.json'
    rule=read(protocol)
    actual=tuple(rule[k] for k in ('edit_seed','cfg','steps','eta','block','minimum_step','coverage_multiplier','first_off_fixed'))
    check(actual==(42,5,20,2.8125,2,2,1.2,4) and not rule['astd'],"Expected frozen R6 protocol.")
    scenes=args.scenes or rule['inputs']
    check(len(set(scenes))==len(scenes) and set(scenes)<=set(rule['inputs']),"Select distinct R6 input names.")
    traces={}
    for scene in scenes:
        folder=layout(args.poc,scene)
        t=read(folder/'arms/trace.json')
        check(t['protocol']==digest_file(protocol),f'{scene}: R6 protocol hash mismatch.')
        expected=next((i for i,s in enumerate(t['support']) if i>=2 and s>t['threshold']),None)
        check(len(t['support'])==20 and expected==t['event'],f'{scene}: inconsistent trigger log.')
        check(t['fallback']==(t['event'] is None or t['overlap'] is None),'Inconsistent R6 fallback.')
        check(hash_arr(np.load(folder/'src.npy',allow_pickle=False))==t['source'],'R6 source hash mismatch.')
        for arm in ('W0','T2','mask'):
            check(hash_arr(np.load(folder/f'arms/{arm}.npy',allow_pickle=False))==t['arms'][arm]['rgb'],
                  f'R6 {arm} RGB mismatch.')
        traces[scene]=t
    return traces


def print_plan(args,traces):
    total=0
    maximum=0
    for s,t in traces.items():
        rec=plan(s,t['event'],args.arms,args.probe,t['overlap'] is not None)
        total+=rec['new_min']
        maximum+=rec['max_extra_if_both']
        print(json.dumps(rec,ensure_ascii=False))
    print('Cold R7 budget ignoring resumed arms and existing R7 prefixes:',total,'to',total+maximum,'condition calls.')


@contextmanager
def capture_text(enabled,bright):
    """One-time text encoding during a normal Wan setup if the pipeline releases its T5.
    Originals are returned unchanged. Only the exact prompt is re-encoded separately.
    No call to the video transformer. The class method is restored before sampling.
    """
    store={}
    if not enabled:
        yield store
        return
    try:
        from diffusers import WanVACEPipeline
        original=WanVACEPipeline.encode_prompt
        signature=inspect.signature(original)
    except (ImportError,AttributeError,ValueError):
        yield store
        return
    def wrapped(*a,**kw):
        result=original(*a,**kw)
        if store:
            return result
        params=signature.bind(*a,**kw)
        p=params.arguments.get('prompt')
        strings=p if isinstance(p,(list,tuple)) else [p]
        if bright not in strings:
            return result
        # Match exact tokenization, length, dtype and device of the normal positive.
        j=strings.index(bright)
        alt=[s.replace('bright red','red',1) if s==bright else s for s in strings]
        params.arguments['prompt']=alt[0] if isinstance(p,str) else type(p)(alt)
        other=original(*params.args,**params.kwargs)
        def pos(t):
            emb=t[0] if isinstance(t,(tuple,list)) else t
            return emb[j:j+1].detach().cpu().clone()
        store.update(bright=pos(result),red=pos(other))
        return result
    WanVACEPipeline.encode_prompt=wrapped
    try:
        yield store
    finally:
        WanVACEPipeline.encode_prompt=original


def plain_embedding(args,m,torch,captured):
    template=m.text[2]
    def match_shape(a):
        if a.ndim==template.ndim+1 and a.shape[0]==1:
            a=a[0]
        elif a.ndim+1==template.ndim and template.shape[0]==1:
            a=a[None]
        check(tuple(a.shape)==tuple(template.shape),'Red embedding and m.text[2] have different shapes.')
        return a.to(device=template.device,dtype=template.dtype)
    if args.red_text is not None:
        if args.red_text.suffix.lower()=='.npz':
            check(bool(args.red_key),'Supply an explicit --red-key for the *embedding*, not a velocity.')
            with np.load(args.red_text,allow_pickle=False) as bank:
                value=bank[args.red_key].copy()
        else:
            value=np.load(args.red_text,allow_pickle=False)
        r=match_shape(torch.as_tensor(value))
        path='explicit:'+digest_file(args.red_text)+'#'+str(args.red_key)
    else:
        if not captured:
            check(getattr(m.pipe,'text_encoder',None) is not None and callable(getattr(m.pipe,'encode_prompt',None)),
                  'No live encoder. Export the plain red embedding from R6 prompts.py and pass --red-text red.npy.')
            encode=m.pipe.encode_prompt
            def get(p):
                opt={'prompt':p,'do_classifier_free_guidance':False,'device':template.device,
                     'max_sequence_length':int(template.shape[-2]),'num_videos_per_prompt':1}
                out=encode(**{k:v for k,v in opt.items() if k in inspect.signature(encode).parameters})
                return out[0] if isinstance(out,(list,tuple)) else out
            captured={'bright':get(args.bright_prompt),'red':get(args.bright_prompt.replace('bright red','red',1))}
        check(torch.equal(match_shape(captured['bright']),template),
              'Automatic bright encoding does not reproduce m.text[2]. Use --red-text from R6 prompts.py.')
        r=match_shape(captured['red'])
        path='same_encoder'
    check(torch.isfinite(r).all().item() and not torch.equal(r,template) and not torch.equal(r,m.text[3]),
          'Invalid or identical plain red embedding.')
    return r,path


class WanBackend:
    def __init__(self,wan,core,red):
        self.m,self.r6,self.red=wan,core,red

    def start(self):
        self.m.sch.set_timesteps(STEPS,device='cuda')
        return self.m.sch,self.m.x0.clone()

    def copy_state(self,state):
        return copy.deepcopy(state[0]),state[1].clone()

    def advance(self,state,i,pred):
        sch,x=state
        self.m.sch=sch
        return sch,sch.step(pred,sch.timesteps[i],x,return_dict=False)[0]

    def velocity(self,state,i,c):
        sch,x=state
        self.m.sch=sch
        if c!=4:
            return self.m.v(x,i,c)
        check(self.red is not None,'Missing ordinary red embedding')
        old=self.m.text
        if self.r6.torch.is_tensor(old):
            replaced=old.clone()
        elif isinstance(old,dict):
            replaced=dict(old)
        else:
            replaced=list(old)
        replaced[2]=self.red
        self.m.text=tuple(replaced) if isinstance(old,tuple) else replaced
        try:
            return self.m.v(x,i,2)
        finally:
            self.m.text=old

    def restore(self,a,x):
        return self.r6.torch.as_tensor(a,device=x.device,dtype=self.r6.torch.float32)

    def support(self,d):
        return self.r6.ad.support(d,2)

    def gate(self,a,b):
        return self.r6.gate(a,b)

    def weighted(self,d,M,kind):
        return self.r6.weighted(d,M,kind)[0]

    def shift(self,M):
        return self.r6.torch.roll(M,shifts=M.shape[-1]//2,dims=-1)


def generate(args,traces):
    import torch
    r6=args.poc/'round6'
    check(not any(args.out.is_relative_to(args.poc/x) for x in ('joint','round6','round5','round4','round3','round2','run')),
          'Use an R7 result directory separate from the original archives.')
    sys.path[:0]=[str(r6),str(args.poc),str(args.poc.parent)]
    v6=importlib.import_module('validate')
    core=sys.modules['run']
    for mod,k in ((v6,'validate'),(core,'run')):
        check(Path(mod.__file__).resolve()==r6/(k+'.py'),'R6 module path conflict.')
    check((v6.SEED,core.CFG,core.STEPS,core.T2,core.BLOCK)==(42,CFG,STEPS,ETA,2),'R6 settings mismatch')
    code=[HERE/'generate.py',HERE/'branches.py',r6/'run.py',r6/'validate.py',
          Path(sys.modules['experiment'].__file__),Path(sys.modules['engine'].__file__),Path(core.ad.__file__)]
    version=sha(''.join(digest_file(x) for x in code).encode())
    args.out.mkdir(parents=True,exist_ok=True)
    init=args.out/'wan_setup'
    init.mkdir(exist_ok=True)
    need=needs_text(args.arms,args.probe)
    check(not need or 'bright red' in args.bright_prompt,'--bright-prompt must include bright red.')
    with torch.inference_mode():
        with capture_text(need and args.red_text is None,args.bright_prompt) as captured:
            m=core.Wan(init)
        red,embedding_source=plain_embedding(args,m,torch,captured) if need else (None,None)
        backend=WanBackend(m,core,red)
        text_hash=[hash_arr(m.text[i]) for i in (1,2,3)]
        total=0
        for scene,tr in traces.items():
            folder=layout(args.poc,scene)
            dest=args.out/scene
            dest.mkdir(parents=True,exist_ok=True)
            src=np.load(folder/'src.npy',allow_pickle=False)
            v6.control(m,src)
            check(hash_arr(m.x0)==tr['noise'] and hash_arr(m.control.float())==tr['control'],
                  f'{scene}: noise/control changed. Use the same R6 model and preprocessing.')
            weights=np.load(folder/'arms/weights.npy',allow_pickle=False)
            base={k:tr[k] for k in ('source','protocol','control','noise')}
            base.update(text=text_hash,version=version,weights=hash_arr(weights),
                        r6_trace=digest_file(folder/'arms/trace.json'),torch=str(torch.__version__),
                        device=torch.cuda.get_device_name())
            identity=dict(base_key=sha(json.dumps(base,sort_keys=True).encode()),red_key=hash_arr(red) if need else None)
            if (dest/'identity.json').exists():
                prev=read(dest/'identity.json')
                check(prev['base_key']==identity['base_key'],'Run identity changed. Choose a fresh --out.')
                if need and prev['red_key'] is not None:
                    check(prev['red_key']==identity['red_key'],'Plain red changed. Choose a fresh --out.')
                if not need:
                    identity['red_key']=prev['red_key']
            write(dest/'identity.json',dict(**base,**identity))
            todo=[]
            for arm in args.arms:
                npy=dest/(arm+'.npy')
                meta=dest/(arm+'.json')
                if meta.exists() or npy.exists():
                    check(meta.is_file() and npy.is_file(),f'Incomplete R7 arm {scene}/{arm}')
                    old=read(meta)
                    check(old['base_key']==identity['base_key'] and old['rgb']==hash_arr(np.load(npy,allow_pickle=False)),
                          f'R7 archive mismatch for {scene}/{arm}')
                    if arm in PLAIN+LATE:
                        check(old['red_key']==identity['red_key'],'R7 text mismatch')
                else:
                    todo.append(arm)
            def emit(name,x,record,alias):
                if alias:
                    path=folder/'arms'/(alias+'.npy') if alias in ('mask','T2') else dest/(alias+'.npy')
                    rgb=np.load(path,allow_pickle=False)
                else:
                    rgb=m.decode(x)
                check(isinstance(rgb,np.ndarray) and rgb.dtype==np.uint8 and rgb.shape==src.shape,'Unexpected Wan.decode output')
                if name=='verify_mask':
                    check(hash_arr(rgb)==tr['arms']['mask']['rgb'],
                          'Replayed R6 mask RGB differs. Check model weights, precision, solver and decoding.')
                    print(scene,'R6 mask reproduced byte for byte.')
                meta=dict(**record,**identity,**{k:tr[k] for k in ('source','protocol','control','noise')},
                          scene=scene,arm=name,alias=alias,rgb=hash_arr(rgb),r6_event=tr['event'],
                          red_text_source=embedding_source,eta=ETA,code=version,seed=42)
                save_array(dest/(name+'.npy'),rgb)
                write(dest/(name+'.json'),meta)
                print('Saved',scene,name,'branch NFE',record['nfe'],flush=True)
            if not todo and not args.probe:
                print(scene,'already complete')
                continue
            torch.cuda.synchronize()
            t=time.perf_counter()
            n0=m.count
            bill=shared_experiment(backend,scene,tr,weights,todo,dest,identity,emit,args.probe)
            torch.cuda.synchronize()
            check(bill['new_calls']==m.count-n0,'Backend NFE counter mismatch.')
            total+=bill['new_calls']
            write(dest/f'batch_{time.time_ns()}.json',dict(**bill,seconds=time.perf_counter()-t,requested=args.arms,executed=todo,
                 probe=args.probe,version=version,peak_mib=torch.cuda.max_memory_allocated()/2**20))
            print(scene,bill['new_calls'],'new calls,',bill['cache_hits'],'prediction hits.',flush=True)
        print('Total new conditional calls:',total)


if __name__=='__main__':
    opt=parse()
    sys.dont_write_bytecode=True
    traces=get_inputs(opt)
    print_plan(opt,traces)
    if not (opt.example_plan or opt.plan):
        generate(opt,traces)
