#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DCIFSS neural radius experiment: ONE file, notebook-friendly (no argparse needed).
In Jupyter / Colab:
    exec(open("dcifss_all_in_one.py").read())
    run_metrla("METR-LA_cleaned.csv")
    run_pemsbay("PEMS-BAY_cleaned.csv", "pems_bay_meta_clean.csv")
Requires: numpy pandas scipy scikit-learn
"""
import json, math, os, sys, warnings
from types import SimpleNamespace
import numpy as np, pandas as pd
from scipy import stats, optimize
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor
warnings.filterwarnings("ignore")
SQ2 = math.sqrt(2.0)
WINDOWS = {"AM": (6, 9), "MID": (10, 15), "PM": (16, 19)}

def R_cap(mu, nu):
    return np.maximum(np.minimum(np.minimum(mu, nu), (1.0 - mu - nu) / SQ2), 0.0)

def build_panel(speed, n_groups, groups_df, ff_frac, period, exclude, hi, lo):
    sp = speed.copy()
    sp = sp.where(sp > 0)
    sp = sp[sp.index.dayofweek < 5]
    excl = pd.to_datetime(list(exclude)) if exclude else pd.DatetimeIndex([])
    if len(excl):
        sp = sp[~sp.index.normalize().isin(excl)]
    def lab(ix): return ix.to_period("W") if period == "week" else ix.normalize()
    wk = lab(sp.index)
    ndays = sp.index.normalize().to_series().groupby(wk).nunique()
    if period == "week":
        keep_labels = []
        for L, n in ndays.items():
            expected = 5 - int(sum((e >= L.start_time) and (e <= L.end_time) for e in excl if e.dayofweek < 5))
            if n >= expected: keep_labels.append(L)
        labels = sorted(keep_labels)
    else:
        labels = sorted(ndays.index)
    n_ff = max(2, int(round(ff_frac * len(labels))))
    vff = sp[wk.isin(labels[:n_ff])].quantile(0.85)
    cols = list(sp.columns)
    if groups_df is not None:
        lab_ = {str(a): g for a, g in zip(groups_df.iloc[:, 0], groups_df.iloc[:, 1])}
        grp = pd.Series({c: lab_.get(str(c), np.nan) for c in cols}).dropna()
    else:
        blocks = np.array_split(np.array(sorted(cols, key=lambda x: str(x))), n_groups)
        grp = pd.Series({c: "G%02d" % (gi + 1) for gi, b in enumerate(blocks) for c in b})
    out = []
    for crit, (h0, h1) in WINDOWS.items():
        m = (sp.index.hour >= h0) & (sp.index.hour < h1)
        s_ = sp[m]; w = lab(s_.index); valid = s_.notna()
        mu_s = (s_.ge(hi * vff, axis=1)).astype(float).where(valid).groupby(w).mean()
        nu_s = (s_.lt(lo * vff, axis=1)).astype(float).where(valid).groupby(w).mean()
        mu_s = mu_s[mu_s.index.isin(labels)]; nu_s = nu_s[nu_s.index.isin(labels)]
        for g, members in grp.groupby(grp).groups.items():
            mm = mu_s[list(members)].mean(axis=1); nn = nu_s[list(members)].mean(axis=1)
            out.append(pd.DataFrame({"group": g, "criterion": crit,
                                     "week": [str(x)[:10] if period == "day" else str(x) for x in mm.index],
                                     "mu": mm.values, "nu": nn.values}))
    df = pd.concat(out, ignore_index=True)
    allw = sorted(df["week"].unique())
    n_cells = df.groupby(["group", "criterion"]).ngroups
    cnt = df.dropna(subset=["mu", "nu"]).groupby("week").size()
    good = set(cnt[cnt == n_cells].index)
    bad = [w for w in allw if w not in good]
    df = df[df["week"].isin(good)]
    keep = sorted(df["week"].unique())
    df["w"] = df["week"].map({w: i for i, w in enumerate(keep)})
    df["dow"] = pd.to_datetime(df["week"].str[:10]).dt.dayofweek if period == "day" else 0
    info = dict(period=period, n_periods_total=len(allw), n_periods_kept=len(keep), dropped=list(bad),
                n_groups=int(df["group"].nunique()), n_ff_periods=n_ff, excluded_dates=[str(e.date()) for e in excl])
    return df, info

def demo_speed(seed=0, n_sensors=48, n_weeks=30):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2017-01-02", periods=n_weeks * 7 * 24, freq="h")
    base = rng.uniform(55, 68, n_sensors); hour = idx.hour.values
    peak = (np.exp(-0.5 * ((hour - 8) / 1.2) ** 2) + np.exp(-0.5 * ((hour - 17) / 1.5) ** 2))
    wkn = np.repeat(np.arange(n_weeks), 7 * 24)
    lvl = np.clip(0.45 + 0.03 * rng.standard_normal(n_weeks).cumsum() + 0.1 * rng.standard_normal(n_weeks), 0.1, 0.9)
    vol = 0.05 + 0.25 * rng.random((n_weeks, n_sensors)); sp = np.empty((len(idx), n_sensors))
    for j in range(n_sensors):
        drop = lvl[wkn] * (0.5 + 0.8 * j / n_sensors) * peak * (1 + vol[wkn, j] * rng.standard_normal(len(idx)))
        sp[:, j] = np.clip(base[j] * (1 - np.clip(drop, 0, 0.9)) + rng.normal(0, 2, len(idx)), 3, None)
    sp[rng.random(sp.shape) < 0.01] = 0
    return pd.DataFrame(sp, index=idx, columns=["s%03d" % j for j in range(n_sensors)])

def panel_arrays(df):
    crits = sorted(df["criterion"].unique()); groups = sorted(df["group"].unique())
    W = int(df["w"].max()) + 1
    C = np.full((len(groups) * len(crits), W, 2), np.nan)
    gi = {g: i for i, g in enumerate(groups)}; ci = {c: i for i, c in enumerate(crits)}
    for r in df.itertuples():
        C[gi[r.group] * len(crits) + ci[r.criterion], r.w] = (r.mu, r.nu)
    return C, groups, crits

def dispersion(C, m):
    N, W, _ = C.shape; d = np.full((N, W), np.nan)
    for s in range(m - 1, W):
        win = C[:, s - m + 1:s + 1]
        d[:, s] = np.sqrt(((win - win.mean(1, keepdims=True)) ** 2).sum(2).mean(1))
    return d

def centre_forecast(C, m, rho):
    N, W, _ = C.shape; ct = np.full((N, W, 2), np.nan)
    th = rho ** np.arange(m); th = th / th.sum()
    for s in range(m, W):
        ct[:, s] = sum(th[j] * C[:, s - 1 - j] for j in range(m))
    return ct

class MLP:
    def __init__(self, F, h1, h2, rng, b3=0.0):
        self.p = dict(W1=rng.normal(0, math.sqrt(2 / F), (F, h1)), b1=np.zeros(h1),
                      W2=rng.normal(0, math.sqrt(2 / h1), (h1, h2)), b2=np.zeros(h2),
                      W3=rng.normal(0, math.sqrt(1 / h2), (h2, 1)), b3=np.array([b3]))
    def fwd(self, X):
        p = self.p; z1 = X @ p["W1"] + p["b1"]; a1 = np.maximum(z1, 0)
        z2 = a1 @ p["W2"] + p["b2"]; a2 = np.maximum(z2, 0)
        return (a2 @ p["W3"] + p["b3"])[:, 0], (X, z1, a1, z2, a2)
    def back(self, c, dz):
        X, z1, a1, z2, a2 = c; p = self.p; g = {}
        dz = dz[:, None]; g["W3"] = a2.T @ dz; g["b3"] = dz.sum(0)
        dz2 = (dz @ p["W3"].T) * (z2 > 0); g["W2"] = a1.T @ dz2; g["b2"] = dz2.sum(0)
        dz1 = (dz2 @ p["W2"].T) * (z1 > 0); g["W1"] = X.T @ dz1; g["b1"] = dz1.sum(0)
        return g

def sig(z): return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

def train_mlp(Xtr, Rtr, ytr, Xva, Rva, yva, seed, dl, lr, wd, bs, epochs, patience, clip=1.0, h1=32, h2=16):
    rng = np.random.default_rng(seed); ok = Rtr > 1e-12
    p0 = np.clip(np.mean(ytr[ok] / Rtr[ok]) if ok.any() else 0.5, 0.05, 0.95)
    net = MLP(Xtr.shape[1], h1, h2, rng, b3=math.log(p0 / (1 - p0)))
    m = {k: np.zeros_like(v) for k, v in net.p.items()}; v2 = {k: np.zeros_like(v) for k, v in net.p.items()}
    b1, b2, eps, step = 0.9, 0.999, 1e-8, 0
    best, best_p, bad = np.inf, None, 0; n = len(Xtr)
    for ep in range(epochs):
        perm = rng.permutation(n)
        for i in range(0, n, bs):
            ix = perm[i:i + bs]; z, c = net.fwd(Xtr[ix]); pr = sig(z); rh = Rtr[ix] * pr
            e = rh - ytr[ix]; de = np.where(np.abs(e) <= dl, e, dl * np.sign(e)) / len(ix)
            g = net.back(c, de * Rtr[ix] * pr * (1 - pr))
            nrm = math.sqrt(sum((v ** 2).sum() for v in g.values())); sc = min(1.0, clip / (nrm + 1e-12)); step += 1
            for k in net.p:
                gk = g[k] * sc
                m[k] = b1 * m[k] + (1 - b1) * gk; v2[k] = b2 * v2[k] + (1 - b2) * gk ** 2
                mh = m[k] / (1 - b1 ** step); vh = v2[k] / (1 - b2 ** step)
                net.p[k] = net.p[k] - lr * wd * net.p[k] - lr * mh / (np.sqrt(vh) + eps)
        zv, _ = net.fwd(Xva); val = np.mean(np.abs(Rva * sig(zv) - yva))
        if val < best - 1e-9: best, best_p, bad = val, {k: v.copy() for k, v in net.p.items()}, 0
        else:
            bad += 1
            if bad >= patience: break
    net.p = best_p; net.epochs = ep + 1; net.best_val = best
    return net

def predict_mlp(net, X, R): return R * sig(net.fwd(X)[0])

def dm_hln(l1, l2, per):
    d = pd.Series(l1 - l2).groupby(per).mean().values; n = len(d)
    if n < 4 or d.std(ddof=1) == 0: return np.nan, np.nan, n
    stat = d.mean() / math.sqrt(d.var(ddof=1) / n) * math.sqrt((n - 1) / n)
    return stat, 2 * (1 - stats.t.cdf(abs(stat), n - 1)), n

def period_scores(rhat, ct, C, rstar_all, si, ss, N_series, K, lam, periods):
    G = N_series // K; out = {}
    for s in periods:
        sel = ss == s
        if sel.sum() != N_series: continue
        idx = np.where(sel)[0][np.argsort(si[sel])]
        c_hat = ct[si[idx], s].reshape(G, K, 2).mean(1); r_hat = rhat[idx].reshape(G, K).mean(1)
        c_ref = C[si[idx], s].reshape(G, K, 2).mean(1); r_ref = rstar_all[si[idx], s].reshape(G, K).mean(1)
        out[s] = (c_hat[:, 0] - c_hat[:, 1] - lam * r_hat, c_ref[:, 0] - c_ref[:, 1] - lam * r_ref)
    return out

def rank_corr(ps):
    kt = [stats.kendalltau(a, b)[0] for a, b in ps.values()]; sp = [stats.spearmanr(a, b)[0] for a, b in ps.values()]
    return (np.nanmean(kt) if kt else np.nan, np.nanmean(sp) if sp else np.nan, len(kt))

DEFAULTS = dict(period="day", exclude=(), hi=0.9, lo=0.7, n_groups=12, ff_frac=0.6, m=5, ell=3, kappa=1.0, rho=0.5,
                lambdas=(1.0, 3.0), seeds=5, alpha=0.05, lr=3e-3, wd=1e-4, bs=64, epochs=300, patience=25)

def run_experiment(speed, out, groups_df=None, **kw):
    a = SimpleNamespace(**{**DEFAULTS, **kw}); os.makedirs(out, exist_ok=True)
    df, info = build_panel(speed, a.n_groups, groups_df, a.ff_frac, a.period, tuple(a.exclude), a.hi, a.lo)
    df.drop(columns="w").to_csv(os.path.join(out, "circular_values_panel.csv"), index=False)
    C, groups, crits = panel_arrays(df); N, W, _ = C.shape; K = len(crits); m, ell = a.m, a.ell
    assert not np.isnan(C).any(), "panel has gaps"
    dow_w = df.groupby("w")["dow"].first().reindex(range(W)).fillna(0).astype(int).values
    dow_levels = sorted(set(dow_w.tolist())) if len(set(dow_w.tolist())) > 1 else []
    d = dispersion(C, m); astar = a.kappa * d; Rc = R_cap(C[..., 0], C[..., 1]); rstar = np.minimum(astar, Rc)
    ct = centre_forecast(C, m, a.rho); Rt_all = R_cap(ct[..., 0], ct[..., 1])
    ec = np.sqrt(((C - ct) ** 2).sum(2)); rdag_all = np.minimum(astar, Rt_all)
    s_min = m + ell; svals = np.arange(s_min, W)
    if len(svals) < 8: raise SystemExit("only %d usable target periods; use period='day' or reduce m/ell" % len(svals))
    n1 = int(0.6 * len(svals)); n2 = int(0.8 * len(svals))
    part = {int(s): ("train" if i < n1 else "val" if i < n2 else "test") for i, s in enumerate(svals)}
    si, ss, rows = [], [], []
    for s in svals:
        t = s - 1
        for i in range(N):
            f = []
            for j in range(ell):
                u = t - j; mu, nu = C[i, u]
                f += [mu, nu, 1 - mu - nu, d[i, u], rstar[i, u], Rc[i, u], ec[i, u]]
            f += [ct[i, s, 0], ct[i, s, 1], Rt_all[i, s]] + [float(dow_w[s] == lv) for lv in dow_levels]
            oh = np.zeros(K); oh[i % K] = 1; rows.append(f + list(oh)); si.append(i); ss.append(s)
    X = np.array(rows); si = np.array(si); ss = np.array(ss); pt = np.array([part[int(s)] for s in ss])
    Rt = Rt_all[si, ss]; Rreal = Rc[si, ss]; ast = astar[si, ss]; rdag = rdag_all[si, ss]; rst = rstar[si, ss]
    tr, va, te = pt == "train", pt == "val", pt == "test"
    mu_x, sd_x = X[tr].mean(0), X[tr].std(0); sd_x[sd_x < 1e-8] = 1.0; Xs = (X - mu_x) / sd_x
    org = ss - 1
    def cap(ahat): return np.clip(ahat, 0.0, Rt)
    def mae(r, mask): return np.mean(np.abs(r[mask] - rdag[mask]))
    preds = {}
    ap_ = np.zeros(len(ss))
    for k in range(len(ss)):
        i, t = si[k], org[k]; win = np.vstack([C[i, t - m + 2:t + 1], ct[i, t + 1][None]])
        ap_[k] = a.kappa * np.sqrt(((win - win.mean(0)) ** 2).sum(1).mean())
    preds["plug-in"] = cap(ap_); preds["persistence"] = cap(a.kappa * d[si, org])
    kma = min(3, ell); preds["moving-avg(3)"] = cap(a.kappa * np.mean([d[si, org - j] for j in range(kma)], axis=0))
    best = (np.inf, None, None)
    for lam_ in [0.5, 0.7, 0.8, 0.9, 0.94]:
        db = np.full((N, W), np.nan); db[:, m - 1] = d[:, m - 1]
        for s in range(m, W): db[:, s] = lam_ * db[:, s - 1] + (1 - lam_) * d[:, s]
        r = cap(a.kappa * db[si, org]); e = mae(r, va)
        if e < best[0]: best = (e, r, lam_)
    preds["EWMA-d"] = best[1]; ewma_d_lam = best[2]
    eps_ = np.zeros_like(C); eps_[:, 1:] = C[:, 1:] - C[:, :-1]; e2 = (eps_ ** 2).sum(2)
    best = (np.inf, None, None)
    for lam_ in [0.5, 0.7, 0.8, 0.9, 0.94]:
        h = np.zeros((N, W)); h[:, 1] = e2[:, 1]
        for s in range(2, W): h[:, s] = lam_ * h[:, s - 1] + (1 - lam_) * e2[:, s]
        sv = np.sqrt(h[si, org]); g = np.sum(ast[tr] * sv[tr]) / max(np.sum(sv[tr] ** 2), 1e-12)
        r = cap(g * sv); e = mae(r, va)
        if e < best[0]: best = (e, r, lam_)
    preds["EWMA-innov"] = best[1]; ewma_e_lam = best[2]
    T1 = int(ss[tr].max()); sdz = np.maximum(eps_[:, 1:T1 + 1].std(1, keepdims=True), 1e-8); zz = eps_ / sdz
    def garch_h(p):
        u, v = sig(p[0]), sig(p[1]); al, be = u * v, u * (1 - v); om = 1 - al - be; h = np.ones((N, W, 2))
        for s in range(1, W - 1): h[:, s + 1] = om + al * zz[:, s] ** 2 + be * h[:, s]
        return h, al, be
    def nll(p):
        h, _, _ = garch_h(p); hh = h[:, 1:T1 + 1]; zt = zz[:, 1:T1 + 1]
        return 0.5 * np.sum(np.log(hh) + zt ** 2 / hh)
    try:
        res = optimize.minimize(nll, x0=np.array([1.0, -1.0]), method="Nelder-Mead")
        h, al, be = garch_h(res.x)
        sv = np.sqrt(((h * sdz ** 2)[si, ss]).sum(1)); g = np.sum(ast[tr] * sv[tr]) / max(np.sum(sv[tr] ** 2), 1e-12)
        preds["GARCH(1,1)"] = cap(g * sv); garch_par = dict(alpha=float(al), beta=float(be), converged=bool(res.success))
    except Exception as ex:
        garch_par = dict(error=str(ex))
    pos_ = tr & (Rreal > 1e-12); rho_bar = np.mean(ast[pos_] / Rreal[pos_]) if pos_.any() else 0.0
    preds["const-ratio"] = cap(rho_bar * Rt)
    bestr = (np.inf, None)
    for al_ in [0.1, 1, 10, 100]:
        rg = Ridge(alpha=al_).fit(Xs[tr], ast[tr]); r = cap(rg.predict(Xs)); e = mae(r, va)
        if e < bestr[0]: bestr = (e, r)
    preds["ridge"] = bestr[1]
    gb = GradientBoostingRegressor(n_estimators=150, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0).fit(Xs[tr], ast[tr])
    preds["grad-boost"] = cap(gb.predict(Xs)); preds["zero-radius"] = np.zeros(len(ss))
    bd = (np.inf, None)
    for dl in [0.01, 0.03, 0.1]:
        net = train_mlp(Xs[tr], Rt[tr], rdag[tr], Xs[va], Rt[va], rdag[va], 100, dl, a.lr, a.wd, a.bs, a.epochs, a.patience)
        if net.best_val < bd[0]: bd = (net.best_val, dl)
    dl = bd[1]
    nets = [train_mlp(Xs[tr], Rt[tr], rdag[tr], Xs[va], Rt[va], rdag[va], sd, dl, a.lr, a.wd, a.bs, a.epochs, a.patience) for sd in range(a.seeds)]
    seed_preds = [predict_mlp(n_, Xs, Rt) for n_ in nets]; preds["neural(ensemble)"] = np.mean(seed_preds, axis=0)
    pos = te & (Rt > 1e-12); q1, q2 = (np.quantile(Rt[pos], [1 / 3, 2 / 3]) if pos.any() else (0, 0))
    band = np.where(Rt <= 1e-12, 0, np.where(Rt <= q1, 1, np.where(Rt <= q2, 2, 3)))
    rec = []
    for name, r in preds.items():
        e1, e2_ = r[te] - rdag[te], r[te] - rst[te]
        row = dict(method=name, MAE_vs_rdag=np.mean(np.abs(e1)), RMSE_vs_rdag=math.sqrt(np.mean(e1 ** 2)),
                   MAE_vs_rstar=np.mean(np.abs(e2_)), RMSE_vs_rstar=math.sqrt(np.mean(e2_ ** 2)))
        for b, lb in enumerate(["cap_zero", "cap_low", "cap_mid", "cap_high"]):
            mk = te & (band == b); row["MAE_" + lb] = np.mean(np.abs(r[mk] - rdag[mk])) if mk.any() else np.nan
        rec.append(row)
    for sd, r in enumerate(seed_preds):
        e1 = r[te] - rdag[te]
        rec.append(dict(method="neural(seed%d)" % sd, MAE_vs_rdag=np.mean(np.abs(e1)), RMSE_vs_rdag=math.sqrt(np.mean(e1 ** 2)),
                        MAE_vs_rstar=np.mean(np.abs(r[te] - rst[te])), RMSE_vs_rstar=math.sqrt(np.mean((r[te] - rst[te]) ** 2))))
    rad = pd.DataFrame(rec); rad.to_csv(os.path.join(out, "radius_results.csv"), index=False)
    dmrows = []
    for name in preds:
        if name == "neural(ensemble)": continue
        st, p_, n_ = dm_hln((preds["neural(ensemble)"][te] - rdag[te]) ** 2, (preds[name][te] - rdag[te]) ** 2, ss[te])
        dmrows.append(dict(vs=name, DM_HLN=st, p_value=p_, n_periods=n_))
    dm = pd.DataFrame(dmrows); dm.to_csv(os.path.join(out, "dm_tests.csv"), index=False)
    diag = dict(n_samples=dict(train=int(tr.sum()), val=int(va.sum()), test=int(te.sum())),
                target_periods=dict(train=[int(svals[0]), int(svals[n1 - 1])], val=[int(svals[n1]), int(svals[n2 - 1])], test=[int(svals[n2]), int(svals[-1])]),
                centre_forecast_RMSE_test=float(np.sqrt(np.mean(ec[si, ss][te] ** 2))),
                cap_active_share_test=float(np.mean(ast[te] > Rt[te])), zero_cap_share_test=float(np.mean(Rt[te] < 1e-12)),
                mean_cap_gap_test=float(np.mean(np.abs(Rt[te] - Rreal[te]))),
                mean_abs_rdag_minus_rstar_test=float(np.mean(np.abs(rdag[te] - rst[te]))),
                const_ratio=float(rho_bar), ewma_d_lambda=ewma_d_lam, ewma_innov_lambda=ewma_e_lam, garch=garch_par,
                huber_delta=dl, mlp_epochs=[int(n_.epochs) for n_ in nets], data_info=info, calendar_levels=dow_levels,
                settings=dict(hi=a.hi, lo=a.lo, period=a.period, m=m, ell=ell, kappa=a.kappa, rho=a.rho, lr=a.lr, wd=a.wd, bs=a.bs))
    test_p = sorted(set(ss[te].tolist())); val_p = sorted(set(ss[va].tolist())); rk = []; cert = []
    for lam in a.lambdas:
        for name, r in preds.items():
            kt, spm, npd = rank_corr(period_scores(r, ct, C, rstar, si, ss, N, K, lam, test_p))
            rk.append(dict(lambda_=lam, method=name, kendall=kt, spearman=spm, n_periods=npd))
        rn = preds["neural(ensemble)"]; pv = period_scores(rn, ct, C, rstar, si, ss, N, K, lam, val_p)
        D = np.concatenate([np.abs(x - y) for x, y in pv.values()]) if pv else np.array([])
        n = len(D); k_ = math.ceil((n + 1) * (1 - a.alpha)); q = np.sort(D)[k_ - 1] if (n > 0 and k_ <= n) else np.inf
        pt_ = period_scores(rn, ct, C, rstar, si, ss, N, K, lam, test_p); tot = ok_ = viol = 0
        for Sh, Sr in pt_.values():
            for u in range(len(Sh)):
                for v in range(len(Sh)):
                    if u != v:
                        tot += 1
                        if Sh[u] - Sh[v] > 2 * q: ok_ += 1; viol += int(Sr[u] <= Sr[v])
        cert.append(dict(lambda_=lam, alpha_cell=a.alpha, calib_cells=n, q_hat=q, ordered_pairs=tot,
                         certified_pairs=ok_, certified_share=ok_ / tot if tot else np.nan, certified_violations=viol))
    pd.DataFrame(rk).to_csv(os.path.join(out, "ranking_results.csv"), index=False)
    pd.DataFrame(cert).to_csv(os.path.join(out, "certificate.csv"), index=False)
    json.dump(diag, open(os.path.join(out, "diagnostics.json"), "w"), indent=2, default=str)
    make_tables(out, os.path.join(out, "tables.tex"))
    pd.set_option("display.width", 200); pd.set_option("display.max_columns", 20)
    print("DATA:", info)
    print(json.dumps({k: diag[k] for k in ["n_samples", "target_periods", "centre_forecast_RMSE_test", "cap_active_share_test", "zero_cap_share_test", "mean_cap_gap_test", "garch", "huber_delta"]}, indent=1, default=str))
    print("\nRADIUS (test)\n", rad[~rad.method.str.contains("seed")].round(4).to_string(index=False))
    print("\nDM (neural vs):\n", dm.round(3).to_string(index=False))
    print("\nRANKING\n", pd.DataFrame(rk).round(3).to_string(index=False))
    print("\nCERTIFICATE\n", pd.DataFrame(cert).round(4).to_string(index=False))
    print("\nFiles written to:", os.path.abspath(out))
    return dict(radius=rad, dm=dm, ranking=pd.DataFrame(rk), certificate=pd.DataFrame(cert), diagnostics=diag)

def _esc(x): return str(x).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")
def _f(x, d=4):
    if x is None or (isinstance(x, float) and np.isnan(x)): return "--"
    if isinstance(x, float) and np.isinf(x): return r"$\infty$"
    return ("%." + str(d) + "f") % x
def _wrap(body, cols, caption, label):
    return ("\\begin{table}[htbp]\n\\centering\n\\caption{" + caption + "}\n\\label{" + label + "}\n\\small\n"
            "\\resizebox{\\textwidth}{!}{\\begin{tabular}{" + cols + "}\n\\toprule\n" + body + "\\bottomrule\n\\end{tabular}}\n\\end{table}\n")
LR = " \\\\\n"

def make_tables(d, out):
    rad = pd.read_csv(os.path.join(d, "radius_results.csv")); rk = pd.read_csv(os.path.join(d, "ranking_results.csv"))
    dm = pd.read_csv(os.path.join(d, "dm_tests.csv")); ce = pd.read_csv(os.path.join(d, "certificate.csv"))
    dg = json.load(open(os.path.join(d, "diagnostics.json"))); T = []
    s, di = dg["settings"], dg["data_info"]
    rows = [("Period", s["period"]), (r"Window $m$ / look-back $\ell$", "%s / %s" % (s["m"], s["ell"])), (r"$\kappa$", _f(s["kappa"], 2)),
            (r"Thresholds $\mu$ / $\nu$ (fraction of free-flow)", "%s / %s" % (s.get("hi", "--"), s.get("lo", "--"))),
            ("Clusters or corridors", di.get("n_groups", "--")), ("Periods kept", di.get("n_periods_kept", "--")),
            ("Train / val / test samples", " / ".join(str(dg["n_samples"][k]) for k in ["train", "val", "test"])),
            ("Target periods, train", dg["target_periods"]["train"]), ("Target periods, val", dg["target_periods"]["val"]),
            ("Target periods, test", dg["target_periods"]["test"]), (r"Huber $\delta$", _f(dg["huber_delta"], 3)),
            ("Learning rate / weight decay / batch", "%s / %s / %s" % (s["lr"], s["wd"], s["bs"])),
            ("MLP epochs (per seed)", ", ".join(map(str, dg["mlp_epochs"])))]
    body = "Setting & Value" + LR + "\\midrule\n" + "".join("%s & %s%s" % (a_, (b_ if str(b_).startswith("$") else _esc(b_)), LR) for a_, b_ in rows)
    T.append(_wrap(body, "ll", "Experimental protocol and settings.", "tab:protocol"))
    r = rad[~rad.method.str.contains("seed")].copy(); cols = ["MAE_vs_rdag", "RMSE_vs_rdag", "MAE_vs_rstar", "RMSE_vs_rstar"]
    bestv = {c: r[c].min() for c in cols}
    body = r"Method & MAE vs $r^\dagger$ & RMSE vs $r^\dagger$ & MAE vs $r^\star$ & RMSE vs $r^\star$" + LR + "\\midrule\n"
    for _, x in r.iterrows():
        cells = [("\\textbf{" + _f(x[c]) + "}" if abs(x[c] - bestv[c]) < 1e-12 else _f(x[c])) for c in cols]
        body += _esc(x.method) + " & " + " & ".join(cells) + LR
    sd = rad[rad.method.str.contains("seed")]
    if len(sd):
        body += "\\midrule\n" + "Neural, across seeds (mean $\\pm$ sd)" + "".join(" & %s $\\pm$ %s" % (_f(sd[c].mean()), _f(sd[c].std())) for c in cols) + LR
    T.append(_wrap(body, "lrrrr", r"Test-set radius errors. Bold marks the smallest value in each column. $r^\dagger$ is the forecast-cap-compatible target; $r^\star$ is the realized-cap target.", "tab:radius_results"))
    bc = [c for c in rad.columns if c.startswith("MAE_cap_")]; nm = {"MAE_cap_zero": "zero cap", "MAE_cap_low": "low", "MAE_cap_mid": "mid", "MAE_cap_high": "high"}
    body = "Method & " + " & ".join(nm[c] for c in bc) + LR + "\\midrule\n"
    for _, x in r.iterrows(): body += _esc(x.method) + " & " + " & ".join(_f(x[c]) for c in bc) + LR
    T.append(_wrap(body, "l" + "r" * len(bc), r"Test MAE against $r^\dagger$, stratified by the forecast cap $R(\widetilde c)$ (zero cap, then terciles of the positive caps).", "tab:cap_strata"))
    items = [("Center-forecast RMSE", _f(dg["centre_forecast_RMSE_test"])), ("Cap-active share", _f(dg["cap_active_share_test"], 3)),
             ("Zero-cap share", _f(dg["zero_cap_share_test"], 3)), (r"Mean $|R(\widetilde c)-R(c)|$", _f(dg["mean_cap_gap_test"])),
             (r"Mean $|r^\dagger-r^\star|$", _f(dg["mean_abs_rdag_minus_rstar_test"])), (r"Constant-ratio $\bar\rho$", _f(dg["const_ratio"], 3)),
             (r"EWMA-d $\lambda$", _f(dg["ewma_d_lambda"], 2)), (r"EWMA-innov $\lambda$", _f(dg["ewma_innov_lambda"], 2))]
    g = dg.get("garch", {})
    if "alpha" in g: items.append((r"GARCH $\alpha$ / $\beta$", "%.3f / %.3f" % (g["alpha"], g["beta"])))
    body = "Quantity & Value" + LR + "\\midrule\n" + "".join("%s & %s%s" % (a_, b_, LR) for a_, b_ in items)
    T.append(_wrap(body, "lr", "Test-set diagnostics for the center forecaster, the cap, and baseline parameters.", "tab:diagnostics"))
    lams = sorted(rk.lambda_.unique())
    body = "Method & " + " & ".join(r"$\tau$ ($\lambda=%g$) & $\rho_S$ ($\lambda=%g$)" % (l, l) for l in lams) + LR + "\\midrule\n"
    for mth in rk.method.unique():
        cells = []
        for l in lams:
            z = rk[(rk.method == mth) & (rk.lambda_ == l)].iloc[0]; cells += [_f(z.kendall, 3), _f(z.spearman, 3)]
        body += _esc(mth) + " & " + " & ".join(cells) + LR
    npd = int(rk.n_periods.iloc[0])
    T.append(_wrap(body, "l" + "rr" * len(lams), r"Mean Kendall $\tau$ and Spearman $\rho_S$ between forecast and realized rankings of the alternatives over %d test periods." % npd, "tab:ranking"))
    body = r"Neural vs. & DM--HLN & $p$-value & periods" + LR + "\\midrule\n"
    for _, x in dm.iterrows(): body += "%s & %s & %s & %d%s" % (_esc(x.vs), _f(x.DM_HLN, 3), _f(x.p_value, 3), int(x.n_periods), LR)
    T.append(_wrap(body, "lrrr", r"Diebold--Mariano tests (Harvey--Leybourne--Newbold correction) on period-averaged squared error against $r^\dagger$. Negative statistics favor the neural estimator. With few test periods these are descriptive.", "tab:dm"))
    body = r"$\lambda$ & $\alpha'$ & calib. cells & $\hat q$ & ordered pairs & certified & share & violations" + LR + "\\midrule\n"
    for _, x in ce.iterrows():
        body += "%g & %g & %d & %s & %d & %d & %s & %d%s" % (x.lambda_, x.alpha_cell, int(x.calib_cells), _f(x.q_hat), int(x.ordered_pairs), int(x.certified_pairs), _f(x.certified_share, 3), int(x.certified_violations), LR)
    T.append(_wrap(body, "rrrrrrrr", r"Split-conformal ranking certificate: a pair is certified when the forecast score gap exceeds $2\hat q$. Violations count certified pairs whose realized order reversed.", "tab:cert"))
    open(out, "w").write("\n".join(T)); print("LaTeX tables written to", out)

def run_metrla(path="METR-LA_cleaned.csv", out="results_metrla", **kw):
    speed = pd.read_csv(path, index_col=0, parse_dates=True)
    cfg = dict(period="day", exclude=("2012-05-28",), hi=0.9, lo=0.7, m=5, ell=3); cfg.update(kw)
    return run_experiment(speed, out, groups_df=None, **cfg)

def run_pemsbay(path="PEMS-BAY_cleaned.csv", meta="pems_bay_meta_clean.csv", out="results_pemsbay", **kw):
    speed = pd.read_csv(path, index_col=0, parse_dates=True)
    m_ = pd.read_csv(meta); g = m_[m_["use_in_analysis"]][["sensor_id", "corridor"]]
    cfg = dict(period="day", exclude=("2017-01-02", "2017-01-16", "2017-02-20", "2017-05-29"), hi=0.9, lo=0.7, m=5, ell=3); cfg.update(kw)
    return run_experiment(speed, out, groups_df=g, **cfg)

def run_demo(out="demo_out", **kw):
    cfg = dict(period="day", m=5, ell=3, seeds=2, epochs=40, patience=8); cfg.update(kw)
    return run_experiment(demo_speed(), out, **cfg)

if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "metrla": run_metrla(sys.argv[2])
    elif len(sys.argv) >= 4 and sys.argv[1] == "pemsbay": run_pemsbay(sys.argv[2], sys.argv[3])
    elif len(sys.argv) >= 2 and sys.argv[1] == "demo": run_demo()
    else: print(__doc__)
