"""Exploratory decompositions on frozen outputs. No model or threshold changes."""
from mechanism import *
sys.path.insert(0,str(P/'round15'))
from score15 import count,compare
def diagnostic(scenes,dest):
    by={(v['scene'],v['mode']):v for v in rows(dest/'pairs.csv')}
    vid={(v['scene'],v['mode'],v['request']):v for v in rows(dest/'videos.csv')}
    modes=read(dest/'summary.json')['arms']
    pairs=[];maps_diag=[];table=[];switch=[]
    for s in scenes:
        lab=np.load(folder(s)/'labels.npy')
        p,q,da,db=components(raw(s))
        masks=np.load(OUT/s/'maps.npz')
        for t in 'AB':
            a,b=NAME[s] if t=='A' else NAME[s][::-1]
            pos,neg=count(lab==a),count(lab==b)
            for label in ['s','pos','cf','shift']:
                if label=='s':
                    value=(1 if t=='A' else -1)*signed(p,q)
                else:value=1.-masks[label+t][0,0].astype(float)
                score=compare(value,pos,neg)
                maps_diag.append(dict(scene=s,request=t,score=label,**score))
        for k in modes:
            old=by[s,'B0'];new=by[s,k]
            delta=lambda key:float(new[key])-float(old[key])
            assert abs(delta('K')-delta('G')+delta('foil_G'))<1.e-10
            assert abs(delta('WorstBinding')-delta('K')+delta('absU'))<1.e-10
            pairs.append(dict(scene=s,mode=k,delta_G=delta('G'),minus_delta_foil=-delta('foil_G'),
                 delta_K=delta('K'),delta_absU=delta('absU'),delta_W=delta('WorstBinding'),
                 delta_Gmin=delta('Gmin'),delta_clipped=delta('clipped_worst'),delta_foil_abs=delta('foil_abs_G'),
                 delta_PSNR=delta('PSNR'),delta_joint=delta('joint')))
            for t in 'AB':
                x=vid[s,'B0',t];y=vid[s,k,t]
                change=lambda m:float(y[m])-float(x[m])
                pos=change('margin')>0
                switch.append(dict(scene=s,mode=k,request=t,margin_up=pos,margin_increase=change('margin'),
                   target_increase=change('G'),foil_increase=change('foil_G'),
                   foil_abs_increase=change('foil_abs_G'),foil_RGB_increase=change('foil_RGB_VAE'),
                   margin_only=bool(pos and change('G')<=0),
                   both_decrease=bool(float(y['G'])<0 and float(y['margin'])>0),
                   improved=y['joint']=='True' and x['joint']=='False',
                   lost=y['joint']=='False' and x['joint']=='True'))
    for k in modes:
        f=[x for x in pairs if x['mode']==k];g=[x for x in switch if x['mode']==k]
        table.append(dict(mode=k,**{j:np.mean([x[j] for x in f]) for j in f[0] if j not in ['mode','scene']},
             **{j:sum(int(v[j]) for v in g) for j in ('margin_up','margin_only','both_decrease','improved','lost')},
             K_up=sum(x['delta_K']>0 for x in f),absU_down=sum(x['delta_absU']<0 for x in f),
             W_up=sum(x['delta_W']>0 for x in f),Gmin_up=sum(x['delta_Gmin']>0 for x in f)))
    for name,obs in [('effects',table),('changes',pairs),('requests',switch),('map_quality',maps_diag)]:
        save(dest/(name+'.csv'),obs)
    for nm in ['s','pos','cf','shift']:
        print(nm,'AUROC',round(float(np.mean([v['auc'] for v in maps_diag if v['score']==nm])),5))
if __name__=='__main__':
    diagnostic(D['sources'],T/'development')
    if '--development' not in sys.argv:diagnostic(HOLDS,T/'holdout')
