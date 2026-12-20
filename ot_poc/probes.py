"""Fixed-latent measurements. No forward pass reads the evaluation mask."""
import time
import numpy as np
import torch

from experiment import (FD, MAIN, METHODS, PROBE, STEPS, SYMM, TAUS, cos, drift_score,
                        jvp, log, match, noise, norm, save_csv)


def geometry(model):
    start, nfe = time.perf_counter(), model.count
    rows = []
    taus = (.03,) if model.supplemental else TAUS
    for i in (MAIN if model.supplemental else PROBE):
        x = model.latent(i)
        s = model.sigmas[i]
        base = model.v(x, i, 0)
        ref = model.contrast(x, i)
        for tau in taus:
            rnd, _ = model.neighbors(x, i, base, tau, "Random")
            ot, avg = model.neighbors(x, i, base, tau, "OT")
            # Use two step sizes on the actual correction direction at the middle tau.
            extra = {}
            if tau == .03:
                twice = jvp(lambda p: model.v(p, i, 0), x, avg, 2*FD*norm(x))
                from experiment import correction
                other = correction(avg, twice, s, tau)
                extra = dict(jcorr_cos_2h=cos(ot-avg, other-avg),
                             jcorr_change_2h=float(norm(ot-other)/norm(ot-avg)),
                             ot_cos_2h=cos(ot, other))
            energies = {}
            for name, d in zip(METHODS, (ref, rnd, avg, ot)):
                normalized = match(d, ref)
                E = normalized[0].norm(dim=0)
                energies[name] = E.cpu().numpy()
                t_energy = E.flatten(1).norm(dim=1)
                row = dict(step=i, progress=i/STEPS, sigma=s, tau=tau, method=name,
                           cosine=cos(d, ref), corr_ratio=float((d-ref).norm()/norm(ref)),
                           norm_ratio=float(norm(d)/norm(ref)), norm_fs=float(norm(ref)),
                           norm_matched=float(norm(normalized)/norm(ref)),
                           matched_change=float((normalized-ref).norm()/norm(ref)),
                           temporal_tv=float(t_energy.diff().abs().mean()/t_energy.mean()),
                           temporal_cos=float(torch.nn.functional.cosine_similarity(
                               normalized[0, :, 1:].transpose(0, 1).flatten(1),
                               normalized[0, :, :-1].transpose(0, 1).flatten(1)).mean()),
                           curvature_ratio=None, curvature_matched=None, cosine_to_langevin=cos(d, avg),
                           jcorr_cos_2h=None, jcorr_change_2h=None, ot_cos_2h=None)
                if name == "OT":
                    row.update(curvature_ratio=float((ot-avg).norm()/norm(avg)),
                               curvature_matched=float((normalized-match(avg, ref)).norm()/norm(ref)),
                               **extra)
                rows.append(row)
            np.savez(model.map_folder / f"step{i:02}_tau{int(tau*100):02}.npz", **energies)
        save_csv(model.folder/"directions_raw.csv", rows)
        print("directions", i, "sigma", round(s, 4), "cosines",
              [round(r["cosine"], 4) for r in rows if r["step"] == i and r["method"] == "OT"], flush=True)
    # Choose only by non-collapse/stability, never by LER or the edited videos.
    stable = {}
    for tau in taus:
        data = [v for v in rows if v["method"] == "OT" and v["tau"] == tau]
        stable[tau] = all(.25 <= r["norm_ratio"] <= 2 and r["cosine"] > .5 for r in data)
    selected = next((t for t in (.03, .01, .05) if stable.get(t)), None)
    if selected is None:
        print("No tau passes at every step. Recording the least disruptive tau as diagnostic only.")
        selected = min(taus, key=lambda t: np.median([r["corr_ratio"] for r in rows
                                                      if r["tau"] == t and r["method"] == "OT"]))
    log(model.folder/"geometry.json", dict(nfe=model.count-nfe, seconds=time.perf_counter()-start,
                                            stable=stable, selected_tau=selected, matched=True))
    print("Selected", selected, "stable", stable, flush=True)


def symmetry(model):
    start, nfe = time.perf_counter(), model.count
    rows = []
    for i in SYMM:
        x, s = model.latent(i), model.sigmas[i]
        real = model.contrast(x, i)
        # Relative perturbation uses the full norm. Its per-coordinate RMS is FD * RMS(x).
        def score(z):
            return drift_score(z, model.v(z, i, 0), s)
        for k in range(4):
            seed = 750000 + i*100 + k*2
            u = noise(x, seed)
            v = real if k == 3 else noise(x, seed+1)
            u, v = u / norm(u), v / norm(v)
            previous = None
            for fd in (FD, 2*FD):
                delta = fd * norm(x)
                Ju, Jv = jvp(score, x, u, delta), jvp(score, x, v, delta)
                a, b = float((u*Jv).sum()), float((v*Ju).sum())
                signal = abs(a) + abs(b)
                rows.append(dict(step=i, sigma=s, pair=k, kind="semantic" if k == 3 else "random",
                                 fd=fd, delta=float(delta), u_Jv=a, v_Ju=b, abs_sum=signal,
                                 abs_gap=abs(a-b), e_sym=abs(a-b)/(signal+1.e-12),
                                 cos_Ju=cos(Ju, previous[0]) if previous else None,
                                 cos_Jv=cos(Jv, previous[1]) if previous else None))
                previous = Ju, Jv
        print("symmetry", i, "median", np.median([r["e_sym"] for r in rows[-8:]]), flush=True)
        save_csv(model.folder/"symmetry.csv", rows)
    agg = {}
    for fd in (FD, 2*FD):
        subset = [r for r in rows if r["fd"] == fd]
        agg[str(fd)] = dict(median=float(np.median([r["e_sym"] for r in subset])),
                            weighted=sum(r["abs_gap"] for r in subset)/sum(r["abs_sum"] for r in subset),
                            semantic_median=float(np.median([r["e_sym"] for r in subset if r["pair"] == 3])))
    log(model.folder/"symmetry.json", dict(nfe=model.count-nfe, seconds=time.perf_counter()-start, by_fd=agg))
