"""Zero forward diagnostics. Row is measured car, column is requested car."""
from rules import *
import sys
P=R.parent
sys.path.insert(0,str(P/'round8'))
from signals import save,read,rows,sha,digest,C,load
T=R/'diagnosis'
A=P/'round15'
Z=P/'round17'

def matrix(a,b):
    aa,ba,ab,bb=[float(x[k]) for x in (a,b) for k in ('G_A','G_B')]
    ma,mb=aa-ba,bb-ab
    k=((aa-ab)-(ba-bb))/2
    u=((aa+ab)-(ba+bb))/2
    assert abs(ma-k-u)<1.e-10 and abs(mb-k+u)<1.e-10
    return dict(gAA=aa,gBA=ba,gAB=ab,gBB=bb,mA=ma,mB=mb,K=k,U=u,absU=abs(u),WorstBinding=k-abs(u),
                Gmin=min(aa,bb),both_prefer=min(ma,mb)>0,both_margin=min(ma,mb)>=.02,
                both_drive=min(aa,bb)>=.05,clipped_worst=min(aa-max(0,ba),bb-max(0,ab)))

def weight(mask):
    return mask[::4].reshape(5,32,8,56,8).mean((2,4))

def inspect(s,labels,ids):
    f=A/'results/main'/(s+'.npy')
    assert sha(f.read_bytes())==read(f.with_suffix('.json'))['file']
    tensor=np.load(f)
    p,q,da,db=components(tensor)
    masks=np.load(Z/'results'/s/'masks.npz')
    for mode,ix in [('stack',slice(None)),('9',slice(0,1)),('15',slice(1,2))]:
        x,y=p[ix],q[ix]
        dot=lambda x,y:(x*y).sum((0,1))
        xx,yy,xy=dot(x,x),dot(y,y),dot(x,y)
        facing=signed(x,y)
        for request,d,gate,sign in [('A',da[ix],masks['M'],1),('B',db[ix],masks['swap'],-1)]:
            a,b=ids if request=='A' else ids[::-1]
            dd=dot(d,d)
            for reg,mask in [('target',labels==a),('rival',labels==b),('background',labels==0),('all',np.ones_like(labels,bool))]:
                w=weight(mask)
                assert w.sum()>0
                avg=lambda x:float(np.sum(w*x)/w.sum())
                pp,qq=avg(xx),avg(yy)
                r=np.sqrt(qq/pp)
                cos=avg(xy)/np.sqrt(qq*pp)
                local=np.sqrt(yy/np.maximum(xx,1.e-30))
                lc=xy/np.maximum(np.sqrt(xx*yy),1.e-30)
                assert np.allclose(facing,2*local/(1+local**2)*lc,atol=1.e-7)
                yield dict(scene=s,request=request,state=mode,region=reg,r=r,cos_pq=cos,site_cos=avg(lc),
                  site_r_mean=avg(local),mean_abs_s=avg(abs(facing)),oriented_s=sign*avg(facing),
                  p_rms=pp**.5,q_rms=qq**.5,M=avg(gate),norm_kept=(avg(gate**2*dd)/avg(dd))**.5)

def contraction(v,lam):
    # raw=(1+a*w^2)*after with w=1-M. post=||w*after||. Bound E(w^4) by E(w^2)^2 and E(w^2).
    if not v['delta']:return None,None
    a=lam*abs(v['dt'])
    q=(v['post']/v['delta'])**2
    return (1+2*a*q+a*a*q)**(-.5),1/(1+a*q)

def run():
    T.mkdir(exist_ok=True)
    videos=rows(Z/'report/videos.csv')
    by={(x['scene'],x['arm']):x for x in videos}
    matrices=[];sig=[];steps=[];summary=[]
    for s in D['sources']:
        ids=read(A/'evaluation.json')[s]
        lab=np.load(P/'round11/inputs'/s/'labels.npy')
        vae=C(load(P/'round16/results'/s/'VAE.npy'))
        sig.extend(inspect(s,lab,ids))
        for name,aa,bb in [('Text','TextA','TextB'),('Full','Full','Swap'),('Same','A','A')]:
            a,b=by[s,aa],by[s,bb]
            for row in (a,b):
                f=Z/'results'/s/(row['arm']+'.npy')
                v=load(f)
                assert digest(v)==read(f.with_suffix('.json'))['rgb']
                val=C(v)-vae
                for i,k in zip(ids,'AB'):assert abs(float(val[lab==i].mean())-float(row['G_'+k]))<1e-12
            pair=matrix(a,b)
            assert abs(pair['K']-float(rows(Z/'report/binding.csv',scene=s,arm_A=aa)[0]['Binding']))<1e-10
            matrices.append(dict(scene=s,arm=name,**pair,both_joint=name!='Same' and a['joint']==b['joint']=='True'))
        for arm in read(Z/'design.json')['arms']:
            doc=read(Z/'results'/s/(arm+'.json'))
            for v in doc['trace']:
                lo,hi=contraction(v,doc['lam'])
                steps.append(dict(scene=s,arm=arm,i=v['i'],drive=v['drive'],feedback=v['feedback'],after=v['delta'],
                         inj=v['injected']/v['drive'] if v['drive'] else None,
                         spatial=v['injected']/v['drive']/v['a'] if v['drive'] and v['a'] else None,
                         weighted_after_before=v['post']/v['pre'] if v['pre'] else None,ratio_lo=lo,ratio_hi=hi))
    for arm in read(Z/'design.json')['arms']:
        if arm=='Q0':continue
        st=[v for v in steps if v['arm']==arm]
        g=[float(by[s,arm]['G']) for s in D['sources']]
        avg=lambda k:np.mean([x[k] for x in st if x[k]!=None]) if any(x[k]!=None for x in st) else None
        summary.append(dict(arm=arm,G=np.mean(g),spatial=avg('spatial'),injection=avg('inj'),
                weighted_ratio=avg('weighted_after_before'),ratio_lo=avg('ratio_lo'),ratio_hi=avg('ratio_hi')))
    for dest,x in [('response',matrices),('signals',sig),('steps',steps),('ablation',summary)]:
        save(T/(dest+'.csv'),x)
    for v in matrices:
        if v['arm']=='Text':print(v['scene'],*[round(v[k],5) for k in ['K','U','WorstBinding','Gmin']])
    for region in ('target','rival','background','all'):
        for t in 'AB':
            idx=[r for r in sig if r['region']==region and r['state']=='stack' and r['request']==t]
            print(t,region,*[round(float(np.mean([r[k] for r in idx])),5) for k in ['r','cos_pq','mean_abs_s','M','norm_kept']])
    for v in summary:print(v['arm'],*[round(float(x),5) if x!=None else '-' for x in list(v.values())[1:]])
if __name__=='__main__':run()
