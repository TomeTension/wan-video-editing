"""R16 secondary robustness checks on completed RGB measurements only."""
from score16 import *
def run(table,dest):
    out=[];repeats=[];detail=[]
    for a in ['BU','BM','Direct','Residual','ResidualM']:
        group=[v for v in table if v['arm']==a]
        for m in (0.,.02,.05):
            for p in (12.,15.,18.,20.):
                for include_small in [False,True]:
                    key='max_any' if include_small else 'worst_G'
                    ok=lambda r:float(r['R'])>0 and float(r['G'])>=.05 and float(r['PSNR'])>=p and (
                               r[key]=='' or float(r['G'])-float(r[key])>=m)
                    scenes=[sum(ok(r) for r in group if r['scene']==s) for s in SOURCES]
                    if m==.02 and p==15.:
                        for x in group:
                            assert ok(x)==(x['joint_all' if include_small else 'joint']=='True')
                    out.append(dict(arm=a,p=p,m=m,tiny=include_small,n=len(group),joint=sum(scenes),
                                    n2=sum(n>=2 for n in scenes),n3=sum(n==3 for n in scenes)))
        for s in SOURCES:
            z=[x for x in group if x['scene']==s]
            if not z:continue
            stat=dict(arm=a,scene=s,n=len(z))
            for k in ('success','joint','wrong','edit'):
                stat[k]=sum(v[k]=='True' for v in z)
                stat[k+'_seeds']=' '.join(v['seed'] for v in z if v[k]=='True')
            repeats.append(stat)
        for r in group:
            reasons=[]
            if float(r['R'])<=0:reasons.append('source_gain')
            if float(r['G'])<.05:reasons.append('net_gain')
            if r['guard']=='False':reasons.append('other_instance')
            if r['final_bg']=='False':reasons.append('background')
            assert (not reasons)==(r['joint']=='True')
            detail.append(dict(arm=a,scene=r['scene'],seed=r['seed'],joint=r['joint'],
                               why=' '.join(reasons) or 'ok',source_R=r['R'],zero_R=r['zero_R'],
                               net_G=r['G'],margin=r['selectivity'],PSNR=r['PSNR']))
    save(dest/'sensitivity.csv',out)
    save(dest/'replication.csv',repeats)
    save(dest/'failure_modes.csv',detail)
    for arm in ('BU','BM','Direct','Residual','ResidualM'):
        d=[r for r in out if r['arm']==arm and r['p']==15 and not r['tiny']]
        print(arm,'at p=15 varying m',[(u['m'],u['joint'],u['n2']) for u in d])
if __name__=='__main__':
    dest=ROOT/'progress' if '--partial' in sys.argv else T
    run(rows(dest/'videos.csv'),dest)
