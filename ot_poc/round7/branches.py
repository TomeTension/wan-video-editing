"""R7 shared-prefix experiment. No ROI or metric code in this module.
State is (scheduler, latent). backend.velocity, .start, .advance, .gate,
.support, .weighted and .copy_state are implemented by a Wan or CPU test adapter.
"""
from pathlib import Path
import hashlib
import json
import os

import numpy as np

STEPS,ETA,CFG = 20,2.8125,5
CORE=('scalar','frame','shift_frame','fixed4','late_red','late_red_mask')
PLAIN=('red','red_mask')
LATE=('late_red','late_red_mask')
ALL=CORE+PLAIN+('timing_swap','verify_mask')
EVENTS={'car-turn':3,'car-shadow':5,'s101':3,'s102':2,'s103':2}
SWAP={'car-turn':2,'car-shadow':2,'s101':5,'s102':3,'s103':3}


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def arr(x):
    if isinstance(x,np.ndarray):
        return x
    return x.detach().float().cpu().numpy()


def sha(x):
    return hashlib.sha256(x).hexdigest()


def hash_arr(x):
    return sha(np.ascontiguousarray(arr(x)).tobytes())


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def write(p,data):
    p=Path(p)
    tmp=p.with_suffix(p.suffix+'.part')
    tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf-8')
    os.replace(tmp,p)


def save_array(p,x):
    p=Path(p)
    tmp=p.with_suffix('.part')
    with tmp.open('wb') as fh:
        np.save(fh,x,allow_pickle=False)
    os.replace(tmp,p)


def get_cut(arm,k,scene):
    if arm=='fixed4':
        return 4
    if arm=='timing_swap':
        check(scene in SWAP and EVENTS[scene]==k,'timing_swap only for the five specified R6 events')
        return SWAP[scene]
    return k


def plan(scene,k,arms,probe=False,valid=True):
    """Fresh run, no R7 hits. Optional full-red pair uses its own unknown event."""
    starts={a:get_cut(a,k,scene) for a in arms if a not in PLAIN}
    active={a:i for a,i in starts.items() if i is not None and valid
            and not (a in ('fixed4','timing_swap') and i==k)}
    # All five R6 inputs have valid events. A missing event makes event arms aliases.
    cuts={i for i in active.values()}
    if probe and k is not None:
        cuts.add(k)
    end=max(cuts,default=-1)
    extra=set()
    if k is not None and valid and any(a in active for a in LATE):
        extra.add(k)
    if probe and k is not None:
        extra.update({0,k-1,k})
    b=3*(end+1)
    suffix={a:3*(19-i) for a,i in active.items()}
    plain=any(a in arms for a in PLAIN)
    full_base=(60-2*int(end>=0)-int(0 in extra)) if plain else 0
    # If only red_mask is requested, the plain branch stops at its own event.
    paired=all(a in arms for a in PLAIN)
    return dict(scene=scene,event=k,last_prefix=end,prefix=b,event_red_and_probes=len(extra),
                suffix=suffix,red_base=full_base,new_min=b+len(extra)+sum(suffix.values())+full_base,
                red_mask_extra_if_both='3*(19-k_red) if triggered, else 0' if paired else None,
                max_extra_if_both=51 if paired else 0)


def frame_norm(x):
    u=arr(x).astype(np.float64,copy=False)
    check(u.ndim==5 and u.shape[0]==1,'Expected 1,C,F,H,W')
    return np.sqrt(np.sum(u*u,axis=(0,1,3,4)))


def frame_control(d,aligned,displaced=None,tiny=1.e-12):
    """Frame scalar or frame-matched shifted gate. No comparison to another trajectory."""
    raw,tgt=frame_norm(d),frame_norm(aligned)
    src=d if displaced is None else displaced
    den=frame_norm(src)
    use_raw=den<=tiny
    s=np.divide(tgt,den,out=np.zeros_like(den),where=~use_raw)
    f=np.divide(tgt,raw,out=np.zeros_like(raw),where=raw>tiny)
    u=s.reshape(1,1,-1,1,1)
    fallback=np.where(use_raw,f,0.).reshape(1,1,-1,1,1)
    if isinstance(d,np.ndarray):
        out=src*u.astype(d.dtype)+d*fallback.astype(d.dtype)
    else:
        out=src*src.new_tensor(u)+d*d.new_tensor(fallback)
    check(np.allclose(frame_norm(out),tgt,rtol=2e-5,atol=2.e-7),'Frame norm check failed.')
    return out,dict(multiplier=s.tolist(),zero_fallback=np.flatnonzero(use_raw).tolist())


def transform(b,d,M,mode):
    if mode=='none':
        return d,{}
    aligned=b.weighted(d,M,'mask')
    info={}
    if mode=='mask':
        out=aligned
    elif mode=='scalar':
        out=b.weighted(d,M,'scalar')
    elif mode in ('frame','shift_frame'):
        displaced=b.weighted(d,b.shift(M),'mask') if mode=='shift_frame' else None
        out,info=frame_control(d,aligned,displaced)
    else:
        raise ValueError(mode)
    raw,tgt,applied=map(frame_norm,(d,aligned,out))
    check(np.isclose(np.linalg.norm(tgt),np.linalg.norm(applied),rtol=2.e-5,atol=2.e-7),
          'State-local total norm check failed')
    info.update(raw_by_frame=raw.tolist(),target_by_frame=tgt.tolist(),applied_by_frame=applied.tolist())
    return out,info


class Predictor:
    """Numerical FP32 velocity cache. Always re-execute solver history. Never load pickle."""
    def __init__(self,b,root,identity):
        self.b,self.root,self.identity=b,Path(root),identity
        self.new=self.hit=0

    def __call__(self,state,i,c,cache=False):
        if cache:
            key=[self.identity['base_key'],i,c,hash_arr(state[1])]
            if c==4:
                key.append(self.identity['red_key'])
            loc=self.root/(sha(json.dumps(key).encode())+'.npz')
            if loc.exists():
                with np.load(loc,allow_pickle=False) as data:
                    v=data['v']
                    check(hash_arr(v)==str(data['hash'].item()) and tuple(v.shape)==tuple(state[1].shape),
                          f'Invalid cache entry {loc}')
                self.hit+=1
                return self.b.restore(v,state[1])
        v=self.b.velocity(state,i,c)
        self.new+=1
        if cache:
            a=arr(v)
            check(a.dtype==np.float32,'Prefix predictions must be FP32')
            self.root.mkdir(exist_ok=True,parents=True)
            with loc.with_suffix('.part').open('wb') as f:
                np.savez(f,v=a,hash=hash_arr(a))
            os.replace(loc.with_suffix('.part'),loc)
        return v


def shared_experiment(b,scene,trace,expected_gate,arms,dest,identity,emit,probe=False):
    """Only uncomputed arms should be passed. emit(name, x, metadata, alias) persists results."""
    k=trace['event']
    valid=trace['overlap'] is not None
    check(k is None or 2<=k<STEPS,'Bad R6 event')
    plan0=plan(scene,k,arms,probe,valid)
    last=plan0['last_prefix']
    pred=Predictor(b,Path(dest)/'prefix',identity)
    base_arms=[a for a in arms if a not in PLAIN]
    splits={a:get_cut(a,k,scene) for a in base_arms}
    saved={}
    aux={}
    energy={}
    support=[]
    M=None
    event=None
    if last>=0:
        state=b.start()
        for i in range(last+1):
            w,n,r=(pred(state,i,c,True) for c in (3,1,2))
            v=n+CFG*(w-n)
            d=r-w
            energy[f'e_{i}']=np.sum(arr(d)[0].astype(np.float64)**2,axis=0)
            s=float(b.support(d))
            support.append(s)
            check(abs(s-float(trace['support'][i]))<=1.e-5,f'{scene} R6 support mismatch at {i}')
            if i==0:
                d0=d
            if i==1:
                M,overlap=b.gate(d0,d)
                check(np.array_equal(arr(M),expected_gate),f'{scene} weights mismatch, cannot reuse R6.')
                check((overlap is not None)==valid,'R6 overlap validity changed.')
                threshold=1.2*sum(support)/2
                check(abs(threshold-float(trace['threshold']))<1.e-5,'R6 threshold mismatch')
            if i>=2 and event is None and s>threshold:
                event=i
            needs_plain=(k is not None and ((probe and i in (0,k-1,k)) or
                         (valid and i==k and any(a in base_arms for a in LATE))))
            cdir=None
            if needs_plain:
                r0=pred(state,i,4,True)
                cdir=r0-w
                # Same state, same white, no ROI. Keep primitive terms for an offline check.
                aux[f'c_{i}']=arr(cdir).copy()
                aux[f'h_{i}']=arr(r-r0).copy()
                aux[f'd_{i}']=arr(d).copy()
            if i in splits.values():
                saved[i]=(b.copy_state(state),v,d,cdir)
            if i<last:
                state=b.advance(state,i,v+ETA*d)
        check(event==(k if k is not None and k<=last else None),'R6 event mismatch')
        p=Path(dest)/'prefix_energy.npz'
        if p.is_file():
            with np.load(p,allow_pickle=False) as old:
                for name in old.files:
                    if name in energy:
                        check(np.array_equal(old[name],energy[name]),'Conflicting T2 prefix energy')
                    else:
                        energy[name]=old[name]
        with p.with_suffix('.part').open('wb') as stream:
            np.savez(stream,**energy)
        os.replace(p.with_suffix('.part'),p)
    if aux:
        # Keep earlier extended probe rows if this is a later, smaller resumption.
        p=Path(dest)/('probe_'+identity['red_key']+'.npz')
        if p.is_file():
            with np.load(p,allow_pickle=False) as old:
                for key in old.files:
                    if key in aux:
                        check(np.array_equal(old[key],aux[key]),'Conflicting same-state lexical cache')
                    else:
                        aux[key]=old[key]
        with p.with_suffix('.part').open('wb') as stream:
            np.savez(stream,**aux)
        os.replace(p.with_suffix('.part'),p)
    shared=pred.new

    def suffix(name,pack,i0,mode,mask,plain):
        start=pred.new
        state=b.copy_state(pack[0])
        details=[]
        for i in range(i0,STEPS):
            if i==i0:
                v=pack[1]
                d=pack[3] if plain else pack[2]
                check(d is not None,'Red fork unavailable')
            else:
                w,n,r=(pred(state,i,c) for c in (3,1,4 if plain else 2))
                v,d=n+CFG*(w-n),r-w
            out,info=transform(b,d,mask,mode)
            details.append(dict(step=i,mode=mode,**info))
            state=b.advance(state,i,v+ETA*out)
        check(pred.new-start==3*(19-i0),'Suffix call count mismatch')
        return state[1],dict(cut=i0,nfe=pred.new-start,steps=details,plain=plain,
                             standalone=61 if name in LATE else 60,branch_input=hash_arr(pack[0][1]))

    for a in base_arms:
        cut=splits[a]
        if cut is None or not valid:
            emit(a,None,dict(nfe=0,cut=None,standalone=60,reason='R6 fallback'),'T2')
        elif a in ('timing_swap','fixed4') and cut==k:
            emit(a,None,dict(nfe=0,cut=cut,standalone=60,reason='identical schedule'),'mask')
        else:
            mode={'late_red':'none','late_red_mask':'mask','timing_swap':'mask','fixed4':'mask','verify_mask':'mask'}.get(a,a)
            x,record=suffix(a,saved[cut],cut,mode,M,a in LATE)
            emit(a,x,record,None)

    # Optional full plain-red pair. Recompute both M and event on the plain-red path.
    # For red_mask alone immediately switch within the same trajectory at the event.
    if any(a in arms for a in PLAIN):
        state=b.start()
        start=pred.new
        e=None
        fork=None
        ss=[]
        details=[]
        for i in range(STEPS):
            w,n,r=(pred(state,i,c,True) for c in (3,1,4))
            d,v=r-w,n+CFG*(w-n)
            ss.append(float(b.support(d)))
            if i==0:
                first=d
            if i==1:
                m2,overlap=b.gate(first,d)
                th=1.2*sum(ss)/2
            if i>=2 and e is None and ss[i]>th and overlap is not None:
                e=i
                fork=(b.copy_state(state),v,None,d)
            if 'red' not in arms and e is not None:
                d,info=transform(b,d,m2,'mask')
                details.append(dict(step=i,mode='mask',**info))
            state=b.advance(state,i,v+ETA*d)
        trace_red=dict(red_event=e,threshold=th,overlap=overlap,support=ss,plain=True)
        if 'red' in arms:
            emit('red',state[1],dict(nfe=pred.new-start,cut=0,standalone=60,**trace_red),None)
        if 'red_mask' in arms:
            if 'red' not in arms:
                emit('red_mask',state[1],dict(nfe=pred.new-start,cut=e,standalone=60,steps=details,**trace_red),None)
            elif e is None:
                emit('red_mask',None,dict(nfe=0,cut=None,standalone=60,**trace_red),'red')
            else:
                x,record=suffix('red_mask',fork,e,'mask',m2,True)
                emit('red_mask',x,dict(**record,red_event=e,threshold=th,overlap=overlap),None)
    return dict(new_calls=pred.new,prefix_new_calls=shared,cache_hits=pred.hit,plan=plan0,
                bright_event=k,checked_support=support)
