"""Verify every R12 measurement, including controls and per-frame constraints."""
from analyze12 import *

def near(x,y):
    assert abs(float(x)-float(y))<1e-9
def red(z):
    x=z.astype('float64')/255.
    return x[...,0]-(x[...,1]+x[...,2])/2.
def verify():
    scores=rows(T/'videos.csv')
    pairs=rows(T/'pairs.csv')
    checks=rows(T/'checks.csv')
    sig0=read(result(TEN,'car-turn',43)/'BU.json')['stamp']
    stamp=sha((sig0+''.join(sha((BASE/f).read_bytes()) for f in ('design.json','geometry.py','generate.py'))).encode())
    assert (len(scores),len(pairs),len(checks))==(100,250,1365)
    print('OK design counts')
    for s in SCENES:
        z=source(TEN,s)
        mask=np.load(z/'roi.npy')
        src=red(load(z/'src.npy'))
        w=red(load(result(TEN,s,43)/'W0.npy'))
        for a in CTRL+NEW:
            p=path(s,a)
            meta=read(p.with_suffix('.json'))
            v=load(p)
            assert digest(v)==meta['rgb']
            if a in NEW:assert meta['stamp']==stamp
            output=red(v)
            for ref,x in [('source',src),('white',w)]:
                u,=[r for r in scores if r['scene']==s and r['arm']==a and r['ref']==ref]
                near(u['R'],(output-x)[mask].mean())
                near(u['G'],(output-w)[mask].mean())
                near(u['B'],abs(output-x)[~mask].mean())
    print('OK independent scoring, logs and array hashes')
    find={(u['scene'],u['arm'],u['ref']):u for u in scores}
    for u in pairs:
        s=u['scene'];a=u['a'];c=u['ctrl']
        arm,ctrl=[find[s,j,'source'] for j in [a,c]]
        status=all(float(v['R'])>0 and float(v['G'])>=.05 and float(v['psnr'])>=15 for v in [arm,ctrl])
        status=status and abs(float(arm['G'])/float(ctrl['G'])-1)<=.05+1e-12
        assert status==(u['matched']=='True')
        near(u['B_rel'],float(find[s,a,u['ref']]['B'])/float(find[s,c,u['ref']]['B'])-1)
    print('OK paired eligibility and denominators')
    for u in checks:
        if u['arm']=='P3':
            assert 0<=float(u['residual_sq'])<1+1e-8
        else:
            assert float(u['norm_error'])<1e-5 and float(u['angle_error'])<1e-5
            assert float(u['fallback'])==0
    print('OK all frame constraints and projection logs')
    costs=rows(T/'costs.csv')
    info=read(T/'summary.json')
    assert info['nfe']==sum(int(r['nfe']) for r in costs)
    near(info['seconds'],sum(float(r['seconds']) for r in costs))
    np.testing.assert_array_equal(load(result(BASE,'car-turn',43)/'H.npy'),load(path('car-turn','H')))
    print('OK ledger and trajectory replay')
if __name__=='__main__':verify()
