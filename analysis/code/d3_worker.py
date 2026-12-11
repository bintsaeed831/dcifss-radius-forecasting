
"""Addendum D3: regenerate the supplement tables with the repository notebook's own code."""
import os, sys, time, json, numpy as np, pandas as pd
WD = os.environ["CS_WORKDIR"]; sys.path.insert(0, f"{WD}/code"); os.chdir(f"{WD}/d3")
import torch; torch.set_num_threads(1)
QUICK = False
t0 = time.time()
# (a) METR-LA: notebook cell 10 (cleaning) and Part 2 (run_metrla with its defaults)
if not os.path.exists("results_metrla/radius_results.csv"):
    if not os.path.exists("METR-LA.csv"): os.symlink(f"{WD}/METR-LA.csv", "METR-LA.csv")
    exec(open(f"{WD}/code/metrla_clean_cell10.py").read().replace("from google.colab import files", "raise ImportError"))
    from dcifss_all_in_one import run_metrla
    run_metrla("METR-LA_cleaned.csv", out="results_metrla")
print(f"METR-LA done {time.time()-t0:.0f}s", flush=True)
# (b) exploratory sensitivity: notebook cell 59 on the cell-55 19-fold design
import bay_rolling_origin_pipeline as P
CFG19 = dict(P.CFG, init=20, val=5, test=5, step=5, max_folds=None, n_seeds=5, deltas=(0.01, 0.05), outdir="final_bay_rolling_results")
z = np.load(f"{WD}/.cache/spd.npz", allow_pickle=True); SPD, H = z["SPD"], z["H"]
if not os.path.exists("sensitivity.csv"):
    def sens(cfg19):
        grid = [("Base (κ=1, (0.9,0.7), m=3)", {}), ("κ=0.5", dict(kappa=.5)), ("κ=2", dict(kappa=2.)), ("Thresholds (0.85,0.65)", dict(thr=(.85,.65))), ("Thresholds (0.95,0.75)", dict(thr=(.95,.75)))]
        rows = []
        for nm, upd in grid:
            cfg = dict(cfg19, n_seeds=1 if QUICK else 2, deltas=(0.01,), **upd)
            cells, dec, lt, cert, sr = P.run_all(SPD, H, cfg, verbose=False)
            te_ = cells[cells.split == "test"]; sc = te_.y.mean()
            r = {mt: (te_[mt] - te_.y).abs().mean() / sc for mt in ("neural","persistence","plug_in","ridge","garch")}
            r.update(setting=nm, rank=int(1 + sum(r[mt] < r["neural"] for mt in ("persistence","plug_in","ridge","garch"))),
                     capture_l0=dec[(dec.outcome=="burden")&(dec.k==3)&(dec.policy=="lambda0")].capture.mean(),
                     capture_prev=dec[(dec.outcome=="burden")&(dec.k==3)&(dec.policy=="naive_prev_day")].capture.mean()); rows.append(r)
        return pd.DataFrame(rows)[["setting","neural","persistence","plug_in","ridge","garch","rank","capture_l0","capture_prev"]]
    sens(CFG19).to_csv("sensitivity.csv", index=False)
print(f"sensitivity done {time.time()-t0:.0f}s", flush=True)
# (c) synthetic study: notebook cell 66
if not os.path.exists("synthetic_radius_study.csv"):
    # synthetic_radius_study.py -- when can a radius penalty help a capacity-limited alert rule?
    import numpy as np, pandas as pd
    rng = np.random.default_rng(2026)
    J, K, T, REPS = 12, 3, 130, 200            # alternatives, flagged per period, periods per replication, replications
    LAMS = (0, .25, .5, .75, 1, 1.5, 2, 3); NOISE = {"oracle (tau=0)": 0.0, "tau=0.5": 0.5, "tau=1": 1.0, "uninformative": None}
    
    def one_rep(scenario, tau):
        m = rng.normal(0, 0.05, J)                                    # persistent mean score (forecast center score)
        logs = np.log(0.05) + rng.normal(0, 0.5, J)[:, None] * np.ones((J, T))
        for t in range(1, T): logs[:, t] = logs[:, t-1] * 0 + (0.8 * (logs[:, t-1] - np.log(0.05)) + 0.3 * rng.normal(size=J)) + np.log(0.05) + 0.2 * (logs[:, 0] - np.log(0.05))
        sig = np.exp(logs)                                            # time-varying dispersion (J,T)
        if scenario == "volatility-linked downside":
            y = m[:, None] - sig * rng.exponential(1.0, (J, T))       # realized score; downside grows with dispersion
        else:
            y = m[:, None] + 0.05 * rng.normal(size=(J, T))           # realized score independent of dispersion
        if tau is None: rhat = np.exp(rng.normal(np.log(0.05), 0.5, (J, T)))
        else: rhat = sig * np.exp(tau * rng.normal(size=(J, T)))
        out = np.zeros(len(LAMS))
        for t in range(T):
            worst = set(np.argsort(y[:, t])[:K])
            for i, lam in enumerate(LAMS):
                flag = set(np.argsort(m - lam * rhat[:, t], kind="stable")[:K]); out[i] += len(flag & worst) / K
        return out / T
    
    rows = []
    for scen in ("volatility-linked downside", "dispersion-independent outcome"):
        for nm, tau in NOISE.items():
            caps = np.array([one_rep(scen, tau) for _ in range(REPS)])
            for lam, c, se in zip(LAMS, caps.mean(0), caps.std(0, ddof=1) / np.sqrt(REPS)):
                rows.append(dict(scenario=scen, radius_quality=nm, lam=lam, capture=c, se=se))
    res = pd.DataFrame(rows); res.to_csv("synthetic_radius_study.csv", index=False)
    print(res.pivot_table(index=["scenario", "radius_quality"], columns="lam", values="capture").round(3).to_string())
print(f"synthetic done {time.time()-t0:.0f}s", flush=True)
