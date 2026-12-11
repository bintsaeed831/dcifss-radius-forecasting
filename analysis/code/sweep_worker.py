
import os, sys, time, json, numpy as np, pandas as pd
WD = os.environ["CS_WORKDIR"]; CODE = f"{WD}/code"; CACHE = f"{WD}/.cache"; sys.path.insert(0, CODE)
import torch; torch.set_num_threads(1)
import bay_rolling_origin_pipeline as P, bay_extensions as E, rev_tools as RT

def run_jobs(jobs, outdir):
    z = np.load(f"{CACHE}/spd.npz"); SPD, H = z["SPD"], z["H"]
    os.makedirs(outdir, exist_ok=True)
    for (m, k) in jobs:
        fn = f"{outdir}/m{m}_fold{k:02d}.csv"
        if os.path.exists(fn): continue
        t_start = time.time()
        # analysis plan B: 19-fold design of the old sweep, common t0 = 7, extended comparators
        cfg = {**P.CFG, "init": 20, "val": 5, "test": 5, "step": 5, "max_folds": None, "n_seeds": 5,
               "deltas": (0.01, 0.05), "m": m, "t0": 7}
        cells, info = E.run_fold_ext(k, SPD, H, cfg)
        # HAR (plan A definition) on the same fold
        T, S = SPD.shape[0], SPD.shape[2]; tds = np.arange(7, T); s = cfg["init"] + k * cfg["step"]
        tr_t, va_t, te_t = tds[:s], tds[s:s + 5], tds[s + 5:s + 10]
        ref = np.nanpercentile(SPD[:tr_t[-1] + 1].reshape(-1, S), 85, axis=0)
        ds = P.make_dataset(P.build_C(SPD, ref, cfg["thr"], H), m, 1.0)
        tr_m = np.isin(ds["ii"], tr_t); keep = np.isin(ds["ii"], np.r_[va_t, te_t])
        q, _ = RT.har_predict(ds, tr_m)
        hr = pd.DataFrame(dict(t=ds["ii"][keep], j=ds["jj"][keep], c=ds["kk"][keep], har=q[keep]))
        cells = cells.merge(hr, on=["t", "j", "c"], how="left"); assert cells.har.notna().all()
        cells["m"] = m
        for key, v in info.items(): cells[f"info_{key}"] = v
        cells.to_csv(fn + ".tmp", index=False); os.replace(fn + ".tmp", fn)
        print(f"m={m} fold={k} done in {time.time()-t_start:.0f}s", flush=True)
