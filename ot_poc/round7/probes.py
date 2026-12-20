"""只读 R7 词汇探针。在同一 T2 前缀状态计算原始与 M 加权方向的能量。
python ot_poc/round7/probes.py --out ot_poc/round7/data
--red-key 取 probe_KEY.npz 中的 KEY；--scenes 指定一个或多个片名。
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import os
import tempfile
import numpy as np

if __package__:
    from .offline import SCENES, SHAPE, as_roi, weight, require, ratio, audit_step, ARMS
else:
    from offline import SCENES, SHAPE, as_roi, weight, require, ratio, audit_step, ARMS

TERMS = ('d','c','h')
REGIONS = ('fg','bg','total')
COMPONENTS = ('scene','red_key','event','step','term','fg','bg','total','fg_share','ler',
              'gate_fg','gate_bg','gate_total','gate_fg_share','gate_ler','fg_keep','bg_keep',
              'total_keep','gate_ler_change_pp')
CROSS = ('scene','red_key','event','step','mode','region','d','c','h','cross_2ch','cos_ch',
         'residual','relative_to_sum','vector_max_error')


# Keep the same schema for an empty probe batch (all d energies zero).
IDENTITY=('scene','red_key','event','step','r6_window')
ARM_FIELDS=tuple(k+'_'+f for k in ARMS for f in ('total','fg','bg','ler'))
LOCAL_STEP=IDENTITY+('kappa','cov_m2_bg','ler_change_pp','ler_time_pp','ler_space_pp',
                     'ler_gate_minus_shift_pp','bg_change','bg_scale','bg_time','bg_space',
                     'frame_mass_tv','shift_fallback_count','raw_ler_csv')+ARM_FIELDS
LOCAL_FRAME=IDENTITY+('latent_frame','source_frame','kappa','raw_share','gate_share',
                      'shift_multiplier','shift_fallback')+ARM_FIELDS


def diff(a,b,mult=1.):
    return (a-b)*mult if a is not None and b is not None else None


def change(a,b):
    return diff(ratio(a,b),1.,100.)


def cell_maps(bank,i):
    """Inputs are independently rounded differences d=r-w, c=r0-w, h=r-r0."""
    vals=[]
    for t in TERMS:
        x=bank[f'{t}_{i}']
        require(x.dtype==np.float32 and x.shape==(1,16,*SHAPE) and np.isfinite(x).all(),
                f'{t}_{i} 要求有限 FP32 [1,16,5,32,56]，实际 {x.dtype} {x.shape}')
        vals.append(x[0].astype(np.float64))
    d,c,h=vals
    residual=np.abs(d-c-h)
    # Evaluate in FP64. Check local subtraction errors with a symmetric scale that
    # stays meaningful for d≈0, c≈−h, including independent FP32 round-off.
    fp=np.finfo(np.float32)
    bound=4*fp.eps*(np.abs(d)+np.abs(c)+np.abs(h))+8*float(fp.smallest_subnormal)
    require(np.all(residual<=bound),f'第 {i} 步 d=c+h 超出 FP32 舍入容限，检查缓存和提示词')
    grid={name:(a*a).sum(axis=0) for name,a in zip(TERMS,vals)}
    grid['cross_2ch']=2*(c*h).sum(axis=0)
    return grid,float(residual.max())


def step(bank,i,header,fg,m):
    grid,vec_err=cell_maps(bank,i)
    # This is an offline reweighting, even for i<k. It is not a new trajectory.
    values={}
    checks=[]
    for mode,alpha in [('raw',np.ones_like(m)),('gate',m*m),('removed',1-m*m)]:
        maps={name:x*alpha for name,x in grid.items()}
        for region,mask in [('fg',fg),('bg',~fg),('total',None)]:
            rec={name:float(arr.sum() if mask is None else arr[mask].sum()) for name,arr in maps.items()}
            ed,ec,eh,cross=(rec[t] for t in (*TERMS,'cross_2ch'))
            residual=ed-ec-eh-cross
            mass=ed+ec+eh
            rel=ratio(abs(residual),mass)
            require(abs(residual)<=5.e-6*mass+1.e-75,f'第 {i} 步 {mode} {region} 能量闭合失败')
            checks.append(dict(**header,step=i,mode=mode,region=region,**rec,
                                cos_ch=ratio(cross,2*math.sqrt(ec*eh)),residual=residual,
                                relative_to_sum=rel,vector_max_error=vec_err))
            values[mode,region]=rec
    components={}
    for term in TERMS:
        a,b,u=(values['raw',r][term] for r in REGIONS)
        ag,bg,ug=(values['gate',r][term] for r in REGIONS)
        components[term]=dict(**header,step=i,term=term,fg=a,bg=b,total=u,fg_share=ratio(a,u),
                         ler=ratio(b,u),gate_fg=ag,gate_bg=bg,gate_total=ug,
                         gate_fg_share=ratio(ag,ug),gate_ler=ratio(bg,ug),
                         fg_keep=ratio(ag,a),bg_keep=ratio(bg,b),total_keep=ratio(ug,u),
                         gate_ler_change_pp=diff(ratio(bg,ug),ratio(b,u),100.))
    return components,checks,grid['d']


def transition(header,steps,bg_area):
    k=header['event']
    now=steps[k]
    prev=steps.get(k-1)
    row=dict(**header,has_previous=prev is not None,bg_area=bg_area)
    for t in TERMS:
        a=now[t]
        row[t+'_ler']=a['ler']
        row[t+'_gate_ler']=a['gate_ler']
        row[t+'_ler_vs_bg_area_pp']=diff(a['ler'],bg_area,100.)
        for field in REGIONS:
            row[t+'_'+field+'_change_pct']=change(a[field],prev[t][field]) if prev else None
        row[t+'_ler_jump_pp']=diff(a['ler'],prev[t]['ler'],100.) if prev else None
        row[t+'_fg_keep']=a['fg_keep']
        row[t+'_bg_keep']=a['bg_keep']
        row[t+'_total_keep']=a['total_keep']
    # Positive: foreground d lost a larger fraction of energy than background d.
    row['d_fg_drop_minus_bg_drop_pp']=diff(row['d_bg_change_pct'],row['d_fg_change_pct'])
    row['c_drop_minus_h_drop_pp']=diff(row['h_total_change_pct'],row['c_total_change_pct'])
    row['c_fg_keep_minus_h_bg_keep_pp']=diff(now['c']['fg_keep'],now['h']['bg_keep'],100.)
    row['c_vs_d_bg_change_pct']=change(now['c']['bg'],now['d']['bg'])
    row['h_norm_over_d']=ratio(math.sqrt(now['h']['total']),math.sqrt(now['d']['total']))
    for label,first,second in [('d_bg_over_fg',('d','bg'),('d','fg')),
                               ('h_bg_over_c_fg',('h','bg'),('c','fg')),
                               ('h_bg_over_c_bg',('h','bg'),('c','bg'))]:
        def log_change(term,zone):
            a=now[term][zone]
            b=prev[term][zone] if prev else None
            return math.log(a)-math.log(b) if a and b else None
        row[label+'_log_change']=diff(log_change(*first),log_change(*second))
    return row


def find_probe(folder,key):
    probes=sorted(folder.glob('probe_*.npz'))
    if key is not None:
        probes=[p for p in probes if p.name==f'probe_{key}.npz']
    require(len(probes)<=1,f'{folder} 找到多个词汇探针，必须指定 --red-key KEY')
    return probes[0] if probes else None


def read_probe(path,scene,source):
    fg=as_roi(np.load(source/'roi.npy',allow_pickle=False),scene)
    m=weight(source/'arms/weights.npy')
    tr=source/'arms/trace.json'
    trace=json.loads(tr.read_text(encoding='utf-8-sig')) if tr.exists() else {}
    steps={}
    checks=[]
    local,frames,skipped=[],[],[]
    with np.load(path,allow_pickle=False) as bank:
        indices=sorted({int(t[2:]) for t in bank.files if t.startswith('d_')})
        require(indices,f'{path} 没有 d_i')
        k=trace.get('event',indices[-1])
        require(isinstance(k,int) and 2<=k<=19 and indices in ([k],[0,k-1,k]),
                f'{path} 应有触发步 k 或 0、k−1、k，当前 k={k}, steps={indices}')
        header=dict(scene=scene,red_key=path.stem[6:],event=k)
        for i in indices:
            steps[i],rows,d2=step(bank,i,header,fg,m)
            checks.extend(rows)
            # No R3 trajectory.csv label exists for these independent R6 scenes.
            # Reuse the independently pooled raw LER as an internal cross-check.
            d=steps[i]['d']
            if not d['total'] or not d['gate_total']:
                skipped.append(dict(step=i,reason='zero_raw' if not d['total'] else 'zero_gated'))
                continue
            audit,detail=audit_step(i,d2,m,fg,d['ler'])
            audit.update(r6_window=i>=k,raw_ler_csv=None)
            local.append(dict(**header,**audit))
            frames.extend(dict(**header,r6_window=i>=k,**r) for r in detail)
    rows=[v for terms in steps.values() for v in terms.values()]
    meta=dict(steps=indices,red_key=header['red_key'],event_source='trace' if 'event' in trace else 'max_probe_step',
              sha256=hashlib.sha256(path.read_bytes()).hexdigest(),local_skipped=skipped)
    return rows,checks,transition(header,steps,float((~fg).mean())),meta,local,frames


def replace(path,fields,rows):
    # Only replace the named derived files, never overwrite a probe or an R6 cache.
    with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8-sig' if fields else 'utf-8',
                                     newline='',dir=path.parent,delete=False) as fp:
        temp=Path(fp.name)
        if fields:
            w=csv.DictWriter(fp,fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        else:
            json.dump(rows,fp,ensure_ascii=False,allow_nan=False,indent=2)
    os.replace(temp,path)


def run(root,out,scenes,key):
    dest=out/'probes'
    require(out.is_dir(),f'没有 R7 输出目录 {out}')
    require(not dest.is_symlink() and not any(dest.resolve().is_relative_to(root/x) for x in ('round6','joint')),
            '禁止写入历史目录或通过符号链接输出')
    require(len(set(scenes))==len(scenes),'请勿重复指定片名')
    parts,checks,events=[],[],[]
    local,frames=[],[]
    meta=dict(new_nfe=0,requested=list(scenes),missing=[],scenes={},
              interpretation='Same T2 prefix. M applied offline. No edited rollout. Undefined ratios left blank.')
    for name in scenes:
        require(Path(name).name==name and name not in ('..','.','probes',''),'非法片名')
        probe=find_probe(out/name,key)
        if probe is None:
            meta['missing'].append(name)
            continue
        rec,closure,event,info,scene_steps,scene_frames=read_probe(probe,name,root/'round6/validation'/name)
        parts.extend(rec)
        checks.extend(closure)
        events.append(event)
        local.extend(scene_steps)
        frames.extend(scene_frames)
        meta['scenes'][name]=info
    require(events,f'{out} 没有匹配的 probe_*.npz，检查 --scenes、--red-key 和探针运行情况')
    meta.update(n_local_steps=len(local),n_local_frames=len(frames),n_event=len(events),n_transitions=sum(r['has_previous'] for r in events),
                max_residual_over_sum=max((x['relative_to_sum'] or 0.) for x in checks))
    dest.mkdir(exist_ok=True)
    replace(dest/'components.csv',COMPONENTS,parts)
    replace(dest/'cross.csv',CROSS,checks)
    replace(dest/'events.csv',list(events[0]),events)
    replace(dest/'local_steps.csv',LOCAL_STEP,local)
    replace(dest/'local_frames.csv',LOCAL_FRAME,frames)
    replace(dest/'summary.json',None,meta)
    print('NFE=0 | events',len(events),'| transitions',meta['n_transitions'],'| missing',meta['missing'],'|',dest)


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--poc',type=Path,default=Path(__file__).resolve().parent.parent)
    p.add_argument('--out',type=Path,required=True,help='R7 输出根目录')
    p.add_argument('--scenes',nargs='+',default=SCENES)
    p.add_argument('--red-key',help='probe_KEY.npz 文件名中的 KEY')
    a=p.parse_args()
    try:
        run(a.poc.resolve(),a.out.resolve(),a.scenes,a.red_key)
    except (OSError,ValueError,KeyError,TypeError) as exc:
        p.exit(2,f'离线词汇审计失败。{exc}\n')


if __name__=='__main__':
    main()
