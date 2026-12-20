"""Independent RGB, support, mask, budget and scene nesting checks. CPU only."""
from assess import *
from signals import sha

def close(x,y,tol=2e-10):
    if not abs(float(x)-float(y))<=tol:raise AssertionError((x,y))
def chroma(x):
    v=x.astype('float64')/255.
    return v[...,0]-.5*v[...,1]-.5*v[...,2]
def power(x):
    _,c,t,h,w=x.shape
    return np.mean(np.square(x.astype('float64').reshape(c,t,h//2,2,w//2,2)),axis=(0,3,5),keepdims=False)[None]
def endpoints(out,s,a):
    root=HERE.parent
    if a in ('BU','BM','stop','W0'):
        return root/'round6/validation'/s/'arms'/({'BU':'T2','BM':'mask'}.get(a,a)+'.npy')
    if a in ('RU','RM'):
        return root/'round7/results'/s/('late_red'+('_mask' if a=='RM' else '')+'.npy')
    return root/'round9/results'/s/f'B_{a}_100.npy'

def validate(root,replay_only=False):
    ok=[]
    def passed(label):
        ok.append(label)
        print('OK',label,flush=True)
    t=root/'report';plan=read(root/'design.json')
    old=read(HERE.parent/'round7/results/car-turn/identity.json')
    rev=sha((HERE.parent/'round9/rollout.py').read_bytes()+(HERE.parent/'round8/trial.py').read_bytes())
    sig=sha((rev+old['version']+sha((HERE/'fresh.py').read_bytes())+sha((root/'design.json').read_bytes())).encode())
    seq=[] if replay_only else sequence(plan)
    total=len(seq);arms=plan['arms'];jobs=plan['replay']+seq
    assert jobs and len(arms)==8 and plan['q']==1
    assert len(set(map(tuple,jobs)))==len(jobs)
    if not replay_only:
        pairs=rows(t/'pairs.csv');vid=rows(t/'videos.csv')
        assert len(pairs)==total*len(TESTS)*2 and len(vid)==total*8*2
        assert len(rows(t/'frames.csv'))==17*total*8
        data={(u['scene'],int(u['seed']),u['arm'],u['ref']):u for u in vid}
        assert len(data)==len(vid)
    passed('declared grid, no duplicated seed or overlap with replays')
    noise={};ctrl={};ks=[];billing=0
    for s,seed in jobs:
        out=result(root,s,seed);base=source(root,s)
        src=load(base/'src.npy')
        mask=np.load(base/'roi.npy')
        assert mask.dtype==bool and mask.shape==(17,256,448)
        if plan['round']==11:
            z=read(base/'source.json');assert digest(src)==z['source'] and digest(mask)==z['roi']
            assert np.array_equal(np.load(base/'labels.npy')==z['obj'],mask)
            assert len(z['frames'])==17
        batches=[read(f) for f in sorted(out.glob('batch_*.json'))]
        b=batches[-1];k=b['k']
        assert b['source']==digest(src) and b['text']==old['text']+[old['red_key']] and b['stamp']==sig
        assert b['noise']==noise.setdefault(seed,b['noise']) and b['control']==ctrl.setdefault(s,b['control'])
        assert b['cache']==sha((out/'cache.npz').read_bytes())
        assert b['replay']==([s,seed] in plan['replay'])
        if seed==42:assert b['noise']==old['noise']
        ks.append(k)
        billing+=sum(j['nfe'] for j in batches)
        with np.load(out/'cache.npz',allow_pickle=False) as z:
            cov=b['support']
            ps=[power(z[f'd{j}']) for j in range(len(cov))]
            for p,m in zip(ps,cov):
                if p.sum()>0:close(np.sqrt(p).sum()**2/(p.size*p.sum()),m,2e-6)
            close(1.2*sum(cov[:2])/2,b['threshold'])
            event=next((j for j,m in enumerate(cov) if j>=2 and m>b['threshold']),None)
            assert k==(event if b['overlap'] is not None else None)
            if b['overlap'] is not None:
                maskscore=np.sqrt((ps[0]/ps[0].sum())*(ps[1]/ps[1].sum()))
                np.testing.assert_allclose(np.minimum(1.,maskscore*maskscore.size),z['mask'],atol=2e-6)
                close(maskscore.sum(),b['overlap'],2e-6)
            assert digest(z['mask'])==b['weights']
        assert b['nfe']==(3*(k+1)+1 if k is not None else 60)
        refs={'source':chroma(src),'white':chroma(load(out/'W0.npy'))}
        for a in arms:
            u=read(out/(a+'.json'))
            y=load(out/(a+'.npy'))
            billing+=u['nfe']
            assert u['arm']==a and all(u[field]==b[field] for field in ('source','stamp','scene','seed','k','control','branch_input','weights','noise','text'))
            assert digest(y)==u['rgb']
            cost=40 if a=='W0' else 60 if k is None else 40+k+1 if a=='stop' else 61 if a in ('RU','RM') else 80-k if a in ('H','C') else 60
            assert u['standalone']==cost
            assert u['nfe']==(40 if a=='W0' else 0 if k is None else (19-k)*(4 if a in ('C','H') else 2 if a=='stop' else 3))
            if u['replay']:
                np.testing.assert_array_equal(y,load(endpoints(out,s,a)))
                continue
            cy=chroma(y);g=(cy-refs['white'])[mask].mean()
            for ref,base_ch in refs.items():
                z=data[s,seed,a,ref];assert z['rgb']==u['rgb']
                dv=cy-base_ch;res=dv[~mask]
                close(g,z['G']);close(dv[mask].mean(),z['R'])
                close(abs(res).mean(),z['B']);close(np.maximum(res,0).mean(),z['positive'])
                close(np.maximum(-res,0).mean(),z['negative'])
                close(float(z['stop_B'])+float(z['after'])-float(z['cancel']),z['B'])
    assert len(set(noise.values()))==len(noise) and len(set(ctrl.values()))==len(ctrl)
    passed('source, input controls, noise hashes and text equality')
    passed('fresh reconstruction of support, strict crossing, early map and cache')
    passed('all schedules, branch hashes and per-arm standalone work')
    if plan['replay']:passed('eight exact RGB replays from R6, R7 and R9')
    if replay_only:return
    passed('every pixel input independently re-scored with source and W0 references')
    for z in pairs:
        key=(z['scene'],int(z['seed']))
        def v(a,ref='source'):return data[(*key,a,ref)]
        def success(a):return float(v(a)['G'])>=.05 and float(v(a)['R'])>0 and float(v(a)['w0_psnr'])>=15
        a,b=z['a'],z['ctrl']
        match=success(a) and success(b) and abs(float(v(a)['G'])/float(v(b)['G'])-1)<=.05+1e-12
        gs=[float(v(j)['G']) for j in TRIO]
        triple=all(success(j) for j in TRIO) and max(gs)<=(1.05+1e-12)*min(gs)
        assert match==(z['matched']=='True') and triple==(z['triple']=='True')
        close(float(v(a,z['ref'])['B'])/float(v(b,z['ref'])['B'])-1,z['B_rel'])
    passed('effective controls, strength eligibility and triple overlap')
    for row in rows(t/'macro.csv'):
        take=[z for z in pairs if all(z[k]==row[k] for k in ['a','ctrl','ref']) and
              (row['subset']=='all' or z[row['subset']]=='True')]
        values=[[float(z['B_rel']) for z in take if z['scene']==s] for s in plan['sources']]
        groups=[x for x in values if len(x)>=int(row['min_seeds'])]
        assert int(row['scenes'])==len(groups) and int(row['n'])==sum(map(len,groups))
        if groups:close(np.mean([np.mean(g) for g in groups]),row['B_rel'])
        else:assert row['B_rel']==''
    passed('equal source means including minimum seed requirements')
    ledger=read(t/'summary.json')
    assert ledger['nfe']==billing==sum(int(u['nfe']) for u in rows(t/'costs.csv'))
    close(ledger['seconds'],sum(float(u['seconds']) for u in rows(t/'costs.csv')))
    passed('prefix, suffix and replay cost ledger')
    if plan['round']==11:
        reg=rows(t/'regions.csv')
        assert len(reg)==len(seq)*len(arms)
        for s,seed in seq:
            out=result(root,s,seed);base=source(root,s)
            ids=np.load(base/'labels.npy')
            car=(ids>=1000)&(ids<2000)&~np.load(base/'roi.npy')
            w0=chroma(load(out/'W0.npy'));src=chroma(load(base/'src.npy'))
            for r in reg:
                if r['scene']!=s or int(r['seed'])!=seed:continue
                cy=chroma(load(out/(r['arm']+'.npy')))
                close(r['unmarked_B'],abs(cy-src)[ids==0].mean())
                if car.any():close((cy-w0)[car].mean(),r['other_G'])
                else:assert r['other_G']==''
                assert (r['other_large']=='True')==(car.mean()>=.01)
        passed('MOTS instances, non-target cars and unmarked-pixel metrics')
    print(root.name,len(ok),'checks passed')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--study',type=int,choices=[10,11],default=10)
    p.add_argument('--replay-only',action='store_true')
    a=p.parse_args()
    validate(HERE.parent/f'round{a.study}',a.replay_only)
