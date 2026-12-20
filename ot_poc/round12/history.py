"""Exploratory post-hoc R8/R9 comparison at fixed H gain, no new sampler calls."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'round8'))
from signals import rows,save,load,digest

def retro():
    eight=rows(HERE.parent/'round8/refine/videos.csv')
    nine=rows(HERE.parent/'round9/report/videos.csv')
    inputs=[x for x in nine if x['ref']=='source' and x['arm']=='H' and float(x['q'])==1]
    result=[];chosen=[]
    for u in inputs:
        s=u['scene']
        for a in ['BU','BM','RU','RM']:
            bank=[x for x in eight if x['ref']=='source' and x['scene']==s and x['arm']==a]
            def ratio(other):
                return float(other['G'])/float(u['G'])-1
            good=[x for x in bank if x['eligible']=='True' and float(x['R'])>0 and float(u['R'])>0
                  and min(float(x['G']),float(u['G']))>=.05 and abs(ratio(x))<=.05+1e-12]
            top=min(good,key=lambda x:(abs(ratio(x)),abs(float(x['q'])-1),float(x['q'])),default=None)
            for x in good:
                assert digest(load(HERE.parent/x['path']))==x['rgb']
                for r in ['source','white']:
                    h,=[v for v in nine if v['scene']==s and v['arm']=='H' and v['ref']==r and float(v['q'])==1]
                    z,=[v for v in eight if v['scene']==s and v['arm']==a and v['ref']==r and v['q']==x['q']]
                    result.append(dict(scene=s,ref=r,control=a,q=x['q'],selected=x is top,
                        GH=u['G'],Gc=x['G'],rel_G=ratio(x),B_H=h['B'],B_control=z['B'],
                        H_vs_control=float(h['B'])/float(z['B'])-1,
                        **{'d'+k:float(h[k])-float(z[k]) for k in ['MAE','PSNR','SSIM','flicker','positive','negative']}))
            valid=[z['H_vs_control'] for z in result if z['scene']==s and z['ref']=='source' and z['control']==a]
            chosen.append(dict(scene=s,arm=a,feasible=len(good),q=top['q'] if top else None,
                best_relative=min(valid,default=None),worst_relative=max(valid,default=None),
                primary_relative=(float(u['B'])/float(top['B'])-1 if top else None)))
    folder=HERE/'historical'
    folder.mkdir(exist_ok=True)
    save(folder/'all.csv',result)
    save(folder/'gain_choice.csv',chosen)
    for u in chosen:
        if u['arm']=='RU':print(u)
if __name__=='__main__':retro()
