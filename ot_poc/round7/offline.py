"""R7 缓存审计。只读历史方向幅值和空间权重，不运行模型。

python ot_poc/round7/offline.py --part both --out ot_poc/round7/audit
开发片标签取 measure.reduce_mask(measure.evaluation_mask())，可用 --roi 指定 NPY。
独立片只分析 M 和 M² 的分布，不推算未存档的 d 或真实 LER。
"""
from pathlib import Path
import argparse
import csv
import importlib.util
import json
import sys
import numpy as np

SHAPE = (5, 32, 56)
SCENES = ("car-turn", "car-shadow", "s101", "s102", "s103")
ARMS = ("raw", "scalar", "frame_scalar", "gate", "shift_frame")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def ratio(x, y):
    return float(x / y) if y > 0 else None


def weight(path):
    m = np.load(path, allow_pickle=False).astype(np.float64).squeeze()
    require(m.shape == (5, 16, 28), f"{path} 预期 5×16×28，实际 {m.shape}")
    require(np.isfinite(m).all() and m.min() >= 0 and m.max() <= 1 and m.max() > 0,
            f"{path} 权重非法或全零")
    return np.repeat(np.repeat(m, 2, axis=1), 2, axis=2)


def as_roi(a, name):
    a = np.asarray(a).squeeze()
    require(np.isin(a, [0, 1, 255]).all(), f"{name} 必须是二值轮廓")
    a = a.astype(bool)
    if a.shape == (17, 256, 448):
        # R3 check.py 的 0/4/8/12/16 帧和 8×8 多数规则。
        a = a[::4].reshape(5, 32, 8, 56, 8).mean((2, 4)) >= .5
    require(a.shape == SHAPE and a.any() and not a.all(), f"{name} 缺少有效前景或背景，形状 {a.shape}")
    return a


def dev_roi(poc, roi):
    if roi is not None:
        return as_roi(np.load(roi, allow_pickle=False), roi)
    path = poc / 'measure.py'
    require(path.is_file(), f"缺少 {path}，可用 --roi 传入 5×32×56 的 NPY")
    saved = list(sys.path)
    old = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        sys.path[:0] = [str(poc), str(poc.parent)]
        spec = importlib.util.spec_from_file_location('r7_legacy_measure', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return as_roi(module.reduce_mask(module.evaluation_mask()), path)
    finally:
        sys.dont_write_bytecode = old
        sys.path[:] = saved


def energy_arms(e, m):
    """e is the squared norm at each cell. No ROI enters any control."""
    t = e.sum((1, 2))
    gate = e * m**2
    a = gate.sum((1, 2))
    require(t.sum() > 0 and a.sum() > 0, '原始或门控后总能量为零，LER 无定义')
    kg2 = a.sum() / t.sum()
    kf2 = np.divide(a, t, out=np.ones_like(t), where=t > 0)
    fs = e * kf2[:, None, None]
    moved = e * np.roll(m, m.shape[-1] // 2, axis=2)**2
    b = moved.sum((1, 2))
    mult = np.divide(a, b, out=np.zeros_like(a), where=b > 0)
    use_frame = (b == 0) & (a > 0)
    moved *= mult[:, None, None]
    moved[use_frame] = fs[use_frame]
    arms = dict(raw=e, scalar=e * kg2, frame_scalar=fs, gate=gate, shift_frame=moved)
    return arms, use_frame, mult


def audit_step(i, e, m, fg, logged):
    arms, fallback, scale = energy_arms(e, m)
    # No target masks have been used to define the arms. Evaluate only now.
    totals = {k: x.sum((1, 2)) for k, x in arms.items()}
    bgs = {k: (x * (~fg)).sum((1, 2)) for k, x in arms.items()}
    tot = {k: float(x.sum()) for k, x in totals.items()}
    bg = {k: float(x.sum()) for k, x in bgs.items()}
    ler = {k: bg[k] / tot[k] for k in ARMS}
    require(abs(ler['raw'] - logged) <= 1e-6, f"第 {i} 步原始 LER 与 trajectory.csv 不符，检查 ROI 和缓存")
    for k in ARMS[1:]:
        require(np.isclose(tot[k], tot['gate'], rtol=1e-10, atol=0), f"第 {i} 步 {k} 总能量不匹配")
    for k in ('frame_scalar', 'shift_frame'):
        require(np.allclose(totals[k], totals['gate'], rtol=1e-10, atol=0),
                f"第 {i} 步 {k} 逐潜帧能量不匹配")
    require(abs(ler['scalar'] - ler['raw']) < 1e-10, '全局标量改变了 LER')
    # Variance identity for the current spatial gate. Report changes as candidate minus control.
    kappa2 = tot['gate'] / tot['raw']
    cov = float(np.sum((e / tot['raw']) * (m*m-kappa2) * ((~fg).astype(float) - ler['raw'])))
    within = ler['gate'] - ler['frame_scalar']
    between = ler['frame_scalar'] - ler['scalar']
    require(abs(cov / kappa2 - within - between) < 1e-10, '协方差恒等式不闭合')
    step = dict(step=i, r6_window=(i >= 4), kappa=float(np.sqrt(kappa2)), cov_m2_bg=cov,
                ler_change_pp=100*(ler['gate']-ler['raw']), ler_time_pp=100*between,
                ler_space_pp=100*within, ler_gate_minus_shift_pp=100*(ler['gate']-ler['shift_frame']),
                bg_change=bg['gate']-bg['raw'], bg_scale=bg['scalar']-bg['raw'],
                bg_time=bg['frame_scalar']-bg['scalar'], bg_space=bg['gate']-bg['frame_scalar'],
                frame_mass_tv=float(.5*np.abs(totals['gate']/tot['gate']-totals['raw']/tot['raw']).sum()),
                shift_fallback_count=int(fallback.sum()), raw_ler_csv=logged)
    frames = [dict(step=i, latent_frame=f, source_frame=4*f,
                   kappa=np.sqrt(totals['gate'][f]/totals['raw'][f]) if totals['raw'][f] else None,
                   raw_share=totals['raw'][f]/tot['raw'], gate_share=totals['gate'][f]/tot['gate'],
                   shift_multiplier=None if fallback[f] else np.sqrt(scale[f]),
                   shift_fallback=bool(fallback[f])) for f in range(SHAPE[0])]
    for k in ARMS:
        step.update({k+'_total':tot[k], k+'_fg':tot[k]-bg[k], k+'_bg':bg[k], k+'_ler':ler[k]})
        for f,row in enumerate(frames):
            a,b = totals[k][f],bgs[k][f]
            row.update({k+'_total':a, k+'_fg':a-b, k+'_bg':b, k+'_ler':ratio(b,a)})
    return step, frames


def dev(poc, roi):
    fg = dev_roi(poc, roi)
    joint = poc / "joint"
    m = weight(poc / 'round6/data/arms/mask_weights.npy')
    with (joint/'trajectory.csv').open(encoding='utf-8-sig',newline='') as fh:
        rows=list(csv.DictReader(fh))
    observed={int(r['step']):float(r['raw_ler']) for r in rows}
    require(len(rows)==20 and sorted(observed)==list(range(20)), 'trajectory.csv 必须含且仅含 0–19 步各一次')
    steps,frames,early=[],[],[]
    with np.load(joint/'energy.npz',allow_pickle=False) as bank:
        for i in range(20):
            amp=bank[f'd_{i}'].astype(np.float64)
            require(amp.shape==SHAPE and np.isfinite(amp).all() and np.min(amp)>=0,f"d_{i} 幅值无效")
            e=amp**2
            step,detail=audit_step(i,e,m,fg,observed[i])
            steps.append(step)
            frames.extend(detail)
            if i < 2:
                early.append(e.reshape(5,16,2,28,2).sum((2,4))/e.sum())
    m_expected=np.minimum(1.,early[0].size*np.sqrt(early[0]*early[1]))
    diff=float(np.abs(m_expected-m[:,::2,::2]).max())
    require(diff<2e-4, f"R6 权重与 R3 前两步重算值不符，最大绝对偏差 {diff:.5g}，请检查片源")
    summary=dict(weights_max_err=diff, raw_ler_max_err=max(abs(r['raw_ler']-r['raw_ler_csv']) for r in steps),
                 roi_fraction=float(fg.mean()), shift_fallback_frames=sum(r['shift_fallback_count'] for r in steps),
                 interpretation='Frozen R3 states. R6 activated at step 4 on this development clip. No edited rollout.')
    for first in (4,5):
        subset=steps[first:]
        metrics=('kappa','raw_ler','gate_ler','shift_frame_ler','ler_change_pp','ler_time_pp','ler_space_pp',
                 'ler_gate_minus_shift_pp','frame_mass_tv')
        summary[f'mean_{first}_19']={k:float(np.mean([r[k] for r in subset])) for k in metrics}
    return {'dev_steps':steps, 'dev_frames':frames},summary


def stat_values(m,fg):
    total=float(np.sum(m*m))
    inside=float(np.sum(m[fg]**2))
    area=float(fg.mean())
    return dict(roi_fraction=area,weight_mean=float(m.mean()),weight2_mean=float(np.mean(m*m)),
                mean_weight_fg=float(m[fg].mean()) if fg.any() else None,
                mean_weight_bg=float(m[~fg].mean()) if (~fg).any() else None,
                mass_fg=ratio(float(m[fg].sum()),float(m.sum())),
                mass2_fg=ratio(inside,total),mass2_fg_lift=ratio(inside,total*area))


def validation(poc, scenes):
    all_rows,all_frames=[],[]
    for scene in scenes:
        require(Path(scene).name==scene and scene not in ('..','.'), '片名不得包含路径')
        folder=poc/'round6/validation'/scene
        fg=as_roi(np.load(folder/'roi.npy',allow_pickle=False),scene)
        gate=weight(folder/'arms/weights.npy')
        # Each shift preserves all per-frame sums and sums of squares.
        for k,m in [('gate',gate),('shift',np.roll(gate,gate.shape[-1]//2,axis=2))]:
            sq=(m*m).sum((1,2))
            shares=sq/sq.sum()
            baseline=float(shares @ fg.mean((1,2)))
            values=stat_values(m,fg)
            all_rows.append(dict(scene=scene,arm=k,**values,
                           temporal_tv_uniform=float(.5*np.abs(shares-1/len(shares)).sum()),
                           mass2_time_only=baseline,
                           mass2_temporal_pp=100*(baseline-values['roi_fraction']),
                           mass2_spatial_pp=100*(values['mass2_fg']-baseline)))
            for f in range(SHAPE[0]):
                all_frames.append(dict(scene=scene,arm=k,latent_frame=f,source_frame=4*f,
                                 share=float(m[f].sum()/m.sum()),share2=float(shares[f]),
                                 **stat_values(m[f],fg[f])))
    return {'static_scenes':all_rows,'static_frames':all_frames},dict(
        scenes=list(scenes), interpretation='Static M and M^2 only. No per-step direction energies or LER inferred.')


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--poc',type=Path,default=Path(__file__).resolve().parent.parent)
    p.add_argument('--part',choices=('dev','validation','both'),default='both')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--roi',type=Path,help='开发片潜空间前景轮廓 NPY')
    p.add_argument('--scenes',nargs='+',default=SCENES,help='复核片名，默认 R6 五片')
    args=p.parse_args()
    root,out=args.poc.resolve(),args.out.resolve()
    try:
        require(not out.exists(), f"输出目录已存在，请换新路径 {out}")
        require(not any(out.is_relative_to(root/f) for f in ('joint','round6')), '输出目录不得在旧缓存内')
        tables={}
        summary={'new_nfe':0,'part':args.part}
        if args.part!='validation':
            data,summary['dev']=dev(root,args.roi)
            tables.update(data)
        if args.part!='dev':
            data,summary['validation']=validation(root,args.scenes)
            tables.update(data)
        out.mkdir(parents=True,exist_ok=False)
        for name,rs in tables.items():
            with (out/(name+'.csv')).open('x',encoding='utf-8-sig',newline='') as h:
                writer=csv.DictWriter(h,fieldnames=list(rs[0]))
                writer.writeheader()
                writer.writerows(rs)
        (out/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
        print('NFE=0',out,', '.join(f'{k}.csv ({len(v)})' for k,v in tables.items()))
    except (OSError,ValueError,ImportError,KeyError,AttributeError) as exc:
        p.exit(2,f'离线审计失败，检查路径、缓存或 --roi。{exc}\n')


if __name__=='__main__':
    main()
