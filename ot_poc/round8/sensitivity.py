"""Secondary diagnostics. Do not use these tables for choosing points."""
import argparse,itertools
import numpy as np
from assess import HERE,SCENES,PRIMARY,REFS,GRID,rows,save,PLAN

def stats(v):
    return dict(mean=float(np.mean(v)),minimum=float(min(v)),maximum=float(max(v)),
                q25=float(np.quantile(v,.25)),median=float(np.median(v)),q75=float(np.quantile(v,.75)))
def summarize(folder):
    table=rows(folder/'videos.csv')
    common=[]
    bounds=[]
    full=[]
    for ref in REFS:
        for s in SCENES:
            sel,=rows(folder/'selection.csv',scene=s)
            bank=[r for r in table if r['scene']==s and r['ref']==ref]
            if sel['status']=='matched':
                pools=[[r for r in bank if r['arm']==a and r['success']=='True' and abs(float(r['relative_G']))<=.05+1.e-12] for a in PRIMARY]
                test=[]
                for p in itertools.product(*pools):
                    g=np.array([float(r['net']) for r in p])
                    if g.max()/g.min()>1.05+1.e-12:continue
                    b=np.array([float(r['B']) for r in p])
                    db=b[1]/b[0]-1
                    dr=b[3]/b[2]-1
                    z=dict(scene=s,reference=ref,**{u['arm']:u['q'] for u in p},DB=db,DR=dr,I=db-dr,
                        reversal=db<0<dr,selected=all(u['selected']=='True' for u in p),
                        spread=g.max()/g.min()-1)
                    full.append(z)
                    test.append(z)
                assert len(test)==int(sel['viable']) and sum(y['selected'] for y in test)==1
                bounds.append(dict(scene=s,reference=ref,n=len(test),reversals=sum(y['reversal'] for y in test),
                    **{k+'_'+j:x for k in ['DB','DR','I'] for j,x in stats([y[k] for y in test]).items()}))
        interaction=rows(folder/'interaction.csv',kind='primary',ref=ref)
        if interaction:
            for word in ['bright','red']:
                for key in ['dB','dpositive','dnegative','dafter','dcancel','dsigned','dPSNR','dSSIM','dflicker','dhigh','dMAE','dpad8','dcross','dafter_sq']:
                    values=[float(u[word+'_'+key]) for u in interaction]
                    common.append(dict(reference=ref,word=word,change=key,n=len(values),
                        scenes=' '.join(u['scene'] for u in interaction),**stats(values)))
    if bounds:
        save(folder/'all_combinations.csv',full)
        save(folder/'sensitivity.csv',bounds)
        save(folder/'matched_means.csv',common)
        for z in bounds:print(z['scene'],z['reference'],z['reversals'],'/',z['n'],'DB range %.4f %.4f DR range %.4f %.4f'%tuple(z[k] for k in ['DB_minimum','DB_maximum','DR_minimum','DR_maximum']))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--phase',choices=['grid','refine','snapshot'],default='grid')
    summarize(HERE/p.parse_args().phase)
