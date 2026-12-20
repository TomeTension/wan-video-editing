"""Read-only end-to-end audit of R13 comparisons and label provenance."""
from analyze13 import *

def same(a,b,eps=1e-9):
    if abs(float(a)-float(b))>eps:raise AssertionError((a,b))
def validate():
    checks=[]
    def ok(x):
        checks.append(x);print('OK',x,flush=True)
    vids=rows(REPORT/'videos.csv')
    vp={(r['scene'],int(r['seed']),r['arm']):r for r in vids}
    assert len(vp)==len(vids)==21*12
    pairs=rows(REPORT/'pairs.csv');maps=rows(REPORT/'maps.csv')
    assert len(pairs)==210 and len(maps)==21
    ok('complete 21-cells-by-12-endpoints grid')
    original={(r['scene'],int(r['seed']),r['arm']):r for r in rows(E/'report/videos.csv',ref='source')}
    for key,r in vp.items():
        if key[-1] in FROZEN:
            a=original[key]
            for u in ['B','R','G','PSNR','MAE','flicker']:same(a[u],r[u])
            assert a['rgb']==r['rgb']
    ok('R11 lossless inputs, baseline scores and PSNR convention')
    base_stamp=read(next(repo('k00',42).glob('batch_*.json')))['stamp']
    stamp=sha((base_stamp+sha((ROOT/'diagnose.py').read_bytes())+sha((ROOT/'design.json').read_bytes())).encode())
    newtxt=None
    for s,k in cases():
        folder=loc(s,k)
        doc=read(next(repo(s,k).glob('batch_*.json')))
        i=doc['k']
        m,o,n=region_masks(s)
        assert doc['stamp']==base_stamp
        for a in NEW:
            z=read(folder/(a+'.json'));r=vp[s,k,a]
            assert z['stamp']==stamp and z['arm']==a and z['scene']==s and z['seed']==k
            assert all(z[l]==doc[l] for l in ('control','noise','source','branch_input','weights'))
            assert z['privileged']==(a in ('TK','T0')) and z['short']==a.startswith('N')
            if z['short']:
                if newtxt is None:newtxt=z['text']
                assert newtxt==z['text'] and newtxt[0]==doc['text'][0] and all(newtxt[j]!=doc['text'][j] for j in [1,2])
            else:assert z['text']==doc['text'][:3]
            if a=='M4':
                assert z['cut']==4
                assert z['nfe']==(0 if i==4 else 3*(19-min(i if i is not None else 19,4)))
                if i==4:assert r['rgb']==vp[s,k,'BM']['rgb']
            if z['privileged']:
                assert z['occupancy_sha256']==digest(reduced(m))
                cut=i if a=='TK' else 0
                assert z['cut']==cut
                assert z['nfe']==(3*(19-cut) if cut is not None else 0)
                assert all(0<=u['retained_norm']<=1.000001 for u in z['trace'])
            else:assert 'occupancy_sha256' not in z
            if a in ('NU','NM'):
                crossing=next((j for j,v in enumerate(z['coverage']) if j>=2 and v>z['threshold']),None)
                if z['overlap'] is not None:assert z['neutral_k']==crossing
                same(z['threshold'],.6*sum(z['coverage'][:2]))
                assert z['nfe']==(60 if a=='NU' else 0 if z['neutral_k'] is None else 3*(19-z['neutral_k']))
            if a=='N0':assert z['nfe']==40
            y=load(folder/(a+'.npy'));assert digest(y)==z['rgb']==r['rgb']
            if k==42 or a in ('T0','TK'):
                cy=C(y)
                x=C(arr(s,'src'))
                w=C(load(filename(s,k,r['white'])))
                same((cy-x)[m].mean(),r['R']);same((cy-w)[m].mean(),r['G'])
                same(abs(cy-x)[~m].mean(),r['B'])
                same(abs(cy-x)[n].mean(),r['unmarked_B'])
                if o.any():same((cy-w)[o].mean(),r['other_G'])
        assert read(folder/'NU.json')['gate']==read(folder/'NM.json')['gate']
    ok('prompt identity, common noise and model controls')
    ok('privileged group, target occupancy and temporal cuts')
    ok('all RGB digests, paired white references and regional pixel scores')
    np.testing.assert_array_equal(load(loc('k00',42)/'BMcheck.npy'),load(repo('k00',42)/'BM.npy'))
    ok('exact R11 BM replay and fixed-step aliases')
    for z in pairs:
        point=lambda a:vp[z['scene'],int(z['seed']),a]
        a,b=point(z['a']),point(z['ctrl'])
        for u in [a,b]:
            success=float(u['G'])>=.05 and float(u['R'])>0 and float(point(u['white'])['PSNR'])>=15
            assert success==(u['success']=='True')
        same(float(a['B'])/float(b['B'])-1,z['B_rel'])
        match=a['success']==b['success']=='True' and a['white']==b['white'] and abs(float(a['G'])/float(b['G'])-1)<=.05+1e-12
        assert match==(z['matched']=='True')
    ok('paired gains and same-text eligibility only')
    c=rows(REPORT/'costs.csv');bill=read(REPORT/'summary.json')
    assert sum(int(x['nfe']) for x in c)==bill['nfe']
    same(sum(float(x['seconds']) for x in c),bill['seconds'])
    assert bill['new']+bill['aliases']==126 and bill['replay']>=1
    ok('branch counts, timing and reused outputs')
    print('R13',len(checks),'checks passed')
if __name__=='__main__':validate()
