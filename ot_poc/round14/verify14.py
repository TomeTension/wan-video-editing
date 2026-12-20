"""Cross-check independent R and G calculations, ordered and symmetric effects."""
from analyze14 import *

def eq(a,b):
    assert abs(float(a)-float(b))<2e-9
def run():
    cell=rows(T/'videos.csv')
    v={(r['scene'],r['arm']):r for r in cell}
    assert len(cell)==len(v)==28
    archive=rows(R13/'report/videos.csv',seed=SEED)
    for z in archive:
        if z['arm'] in ('BU','NU'):
            a=v[z['scene'],'OO' if z['arm']=='BU' else 'NN']
            for u in ('R','G','B','PSNR','unmarked_B'):eq(a[u],z[u])
    print('OK original & short diagonals reproduce R13')
    for s in PLAN['sources']:
        m=arr(s,'roi')
        def avg(a):
            q=a[m].astype(float).mean(axis=0)/255
            return q[0]-.5*(q[1]+q[2])
        base=avg(arr(s,'src'))
        for a in ORDER:
            u=v[s,a]
            y=avg(load(file(s,a)))
            eq(u['R'],y-base)
            eq(u['G'],y-avg(load(file(s,'W'+a[0]))))
    print('OK foreground means and independent white references')
    for z in rows(T/'effects.csv'):
        oo,on,no,nn=[float(z[k]) for k in ORDER]
        eq(z['interaction'],(nn-on)-(no-oo))
        eq(z['avg_base'],.5*(no+nn-oo-on))
        eq(z['avg_direction'],.5*(on+nn-oo-no))
        eq(z['change'],float(z['avg_base'])+float(z['avg_direction']))
    print('OK simple effects, two-factor contrasts and interaction')
    info=read(T/'summary.json')
    assert len(info['complete'])==7 and info['new']==14 and info['nfe']==1085
    eq(info['seconds'],sum(float(v['seconds']) for v in rows(T/'costs.csv')))
    print('OK 14 cross trajectories, shared initial work and time')
if __name__=='__main__':run()
