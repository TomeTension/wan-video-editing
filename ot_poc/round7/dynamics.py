"""Analyse all available ungated prefix states, with or without ordinary-red probes."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from offline import SCENES, SHAPE, as_roi, weight, require, ratio, audit_step


def dynamics(scene, archive, fg, mask, trace):
    rows=[]
    k=trace["event"]
    for i in range(len(archive)):
        e=archive[f'e_{i}']
        require(e.shape==SHAPE and np.isfinite(e).all() and e.min()>=0,'Invalid energy grid')
        group=e.reshape(5,16,2,28,2).sum(axis=(2,4))
        support=ratio(np.sqrt(group).sum()**2,group.size*group.sum())
        if support is not None:
            require(abs(support-trace['support'][i])<1.e-5, f'{scene}: inconsistent Support({i})')
        a,b=float(e[fg].sum()),float(e[~fg].sum())
        ler=ratio(b,a+b)
        log_odds=float(np.log(b)-np.log(a)) if a and b else None
        prev=rows[-1] if rows else {}
        jump=None if prev.get('log_odds') is None or log_odds is None else log_odds-prev['log_odds']
        rec={}
        if ler is not None and np.any(e*mask):
            rec,_=audit_step(i,e,mask,fg,ler)
        rows.append(dict(scene=scene,step=i,event=k,at_event=i==k,support=support,
                         fg=a,bg=b,ler=ler,log_odds=log_odds,log_odds_change=jump,
                         **{key:rec.get(key) for key in ('gate_ler','ler_space_pp','ler_time_pp',
                                                       'ler_gate_minus_shift_pp','bg_time','bg_space','bg_scale')}))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--poc',type=Path,default=Path(__file__).resolve().parent.parent)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--scenes',nargs='+',default=SCENES)
    a=p.parse_args()
    root,out=a.poc.resolve(),a.out.resolve()
    require(not any(out.is_relative_to(root/x) for x in ('joint','round6')),'Keep the output outside R6.')
    rows=[]
    for name in a.scenes:
        require(Path(name).name==name and name not in ('.','..',''),'Invalid scene')
        prefix=out/name/'prefix_energy.npz'
        if not prefix.exists():
            print('No bright prefix:',name)
            continue
        source=root/'round6/validation'/name
        fg=as_roi(np.load(source/'roi.npy',allow_pickle=False),name)
        mask=weight(source/'arms/weights.npy')
        trace=json.loads((source/'arms/trace.json').read_text(encoding='utf-8-sig'))
        with np.load(prefix,allow_pickle=False) as bank:
            values=dynamics(name,bank,fg,mask,trace)
        rows.extend(values)
    require(rows,'No saved T2 energy grids.')
    with (out/'dynamics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print('NFE=0',out/'dynamics.csv',len(rows),'T2 prefix states')


if __name__=='__main__':
    main()
