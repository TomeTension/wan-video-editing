"""Read-only R9 integrity checks. Run after assess9.py. No CUDA session."""
from assess9 import *
def same(u,v):np.testing.assert_allclose(float(u),float(v),atol=2e-10,rtol=1e-10)
def chroma(path):
    a=load(path).astype(np.float64)/255
    return a[...,0]-.5*(a[...,1]+a[...,2])
def run():
    note=[]
    def passed(s):
        note.append(s)
        print('OK',s,flush=True)
    tables={f.stem:rows(f) for f in T.glob('*.csv')}
    assert len(SCENES)==4 and len(list(combinations()))==49 and len(set(combinations()))==49
    n={'videos':392,'pairs':304,'interaction':72,'factorial':288,'strata':368,'opposite':144,
        'rho':96,'residual_swap':864}
    assert {k:len(tables[k]) for k in n}==n
    passed('complete factorial and declared sensitivity grids')
    sig=sha((sha((BASE/'rollout.py').read_bytes()+(EIGHT/'trial.py').read_bytes())+
        sha((BASE/'design.json').read_bytes())+sha((BASE/'generate9.py').read_bytes())).encode())
    index={};replays=aliases=0
    for s,k in zip(SCENES,RULE['k']):
        base=ROOT/s;cache=SEVEN/s
        runs=[read(f) for f in base.glob('batch_*.json')]
        assert len(runs)>=1
        for x in runs:
            assert x['stamp']==sig and x['nfe']==2*k+3 and len(set(x['forks'].values()))==3
            assert x['maps']==runs[0]['maps'] and x['forks']==runs[0]['forks']
            assert x['maps']['B']==read(cache/'identity.json')['weights']
            assert x['forks']['B']==read(cache/'late_red.json')['branch_input']
        for h,a,q in combinations():
            vid=file(s,h,a,q)
            fp=digest(load(vid))
            index[s,h,a,float(q)]=fp
            if (h=='B' and a in PRIMARY+['stop']) or (h=='W' and a=='stop'):
                assert not vid.is_relative_to(ROOT)
                continue
            z=read(base/f'{h}_{a}_{round(q*100):03d}.json')
            assert (z['scene'],z['hist'],z['arm'],z['q'],z['seed'],z['k'])==(s,h,a,q,42,k)
            assert z['stamp']==sig and z['branch_input']==x['forks'][h] and z['rgb']==fp
            m='R' if a in ['BX','RX'] else 'B' if a in ['BM','RM','C','H'] else None
            assert z['mask_source']==m
            if z['alias']:
                assert h=='R' and a in ('RX','RU') and q==1 and z['nfe']==0
                if a=='RX':assert read(cache/'red.json')['red_event']==k
                assert read(vid.with_suffix('.json'))['rgb']==fp
                aliases+=1
            else:
                calls=2 if a=='stop' else 4 if a in ('C','H') else 3
                assert z['nfe']==(19-k)*calls
                assert [j['i'] for j in z['steps']]==([] if a=='stop' else list(range(k,20)))
                if z['verified']:
                    assert s=='car-turn' and z['verified']=='red' and h=='R' and a=='RU' and q==1
                    np.testing.assert_array_equal(load(cache/'red.npy'),load(vid))
                    replays+=1
    passed('independent B/R/W fork states, mask provenance, generation stamps and branch schedules')
    assert aliases==4 and replays==1
    passed('one exact R7 ordinary red RGB replay and four exact aliases')
    videos={}
    for z in tables['videos']:
        key=(z['scene'],z['h'],z['arm'],float(z['q']))
        assert index[key]==z['rgb']
        videos[(*key,z['ref'])]=z
        v=lambda k:float(z[k])
        same(v('B'),v('positive')+v('negative'))
        same(v('signed'),v('positive')-v('negative'))
        same(v('B'),v('stop_B')+v('after')-v('cancel'))
    assert len(videos)==392
    passed('all files hashed, both references, signed and cancellation identities')
    for z in tables['pairs']:
        def rec(a,r):return videos[z['scene'],z['h'],a,float(z['q']),r]
        u,v=(rec(z[k],z['ref']) for k in ['a','ctrl'])
        same(z['B_rel'],float(u['B'])/float(v['B'])-1)
        pts=[rec(z[k],'source') for k in ['a','ctrl']]
        ok=min(float(t['R']) for t in pts)>0 and min(float(t['G']) for t in pts)>=.05
        ok=ok and abs(float(pts[0]['G'])/float(pts[1]['G'])-1)<=.05+1e-12
        assert (z['matched']=='True')==ok
    passed('directional 5% matching, fixed multiplier and pair denominators')
    for z in tables['strata']:
        v=videos[z['scene'],z['h'],z['arm'],float(z['q']),z['ref']]
        for key,expected in [('mass',1),('C',v['cancel']),('B',v['B'])]:
            same(expected,sum(float(z[t+'_'+key]) for t in ('neg','pos','zero')))
    for z in tables['opposite']:same(z['dB'],float(z['dB_opp'])+float(z['dB_other']))
    for z in tables['factorial']:
        same(z['interaction'],float(z['joint'])-float(z['gate_c'])-float(z['gate_h']))
    for z in tables['residual_swap']:
        if z['residual']==z['suffix']:same(z['B'],videos[z['scene'],z['suffix'],z['arm'],float(z['q']),z['ref']]['B'])
    passed('stop sign strata, opposition decomposition, factorial effects and residual swap diagonal')
    for s in SCENES:
        src=chroma(OLD/s/'src.npy');fg=np.load(OLD/s/'roi.npy').astype(bool)
        base=chroma(file(s,'W','stop',0))
        for a in ['BU','H','C','BM','RU','RM']:
            y=chroma(file(s,'B',a,1))
            rec=videos[s,'B',a,1.,'source']
            same(rec['G'],(y-base)[fg].mean())
            same(rec['B'],abs(y-src)[~fg].mean())
        for r in tables['rho']:
            if r['scene']!=s or float(r['q'])!=1:continue
            h,a=r['h'],r['arm']
            D=(chroma(file(s,h,'stop',0))-base)[~fg]
            dy=(chroma(file(s,h,a,1))-chroma(file(s,'W',a,1)))[~fg]
            same(r['rho'],1-(D*dy).sum()/(D**2).sum())
    passed('fresh RGB recomputation of gain, exterior error and independent rho formula')
    c=tables['costs'];doc=read(T/'summary.json')
    same(sum(float(v['seconds']) for v in c),doc['seconds'])
    assert sum(int(v['nfe']) for v in c)==doc['nfe']
    assert sum(v['stage']=='suffix' for v in c)==135
    passed('branch work, runtime and reuse ledger')
    print('R9 checks',len(note))
if __name__=='__main__':run()
