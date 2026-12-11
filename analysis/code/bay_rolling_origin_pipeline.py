# bay_rolling_origin_pipeline.py  --  rolling-origin PEMS-BAY evaluation (Colab-ready)
import os, random, warnings, json
import numpy as np, pandas as pd, torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor
warnings.filterwarnings("ignore")
torch.set_num_threads(1)

CFG = dict(m=3, kappa=1.0, thr=(0.9, 0.7), n_seeds=5, deltas=(0.01, 0.05), epochs=100, patience=10,
           init=40, val=10, test=10, step=10, max_folds=None,
           lams=(0, .25, .5, .75, 1, 1.5, 2, 3), ks=(2, 3, 4), outdir="final_bay_rolling_results_7fold")
BL = [(72, 108), (120, 180), (192, 228)]          # AM 06-09, midday 10-15, PM 16-19 (5-min steps)

def set_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

# ------------------------------------------------------------------ data
def load_data(speed_csv, meta_csv):
    sp = pd.read_csv(speed_csv, index_col=0, parse_dates=True); sp.columns = sp.columns.astype(str)
    meta = pd.read_csv(meta_csv); sel = meta.loc[meta.use_in_analysis].copy()
    ids = sel.sensor_id.astype(str).tolist(); assert len(ids) == 293 and set(ids) <= set(sp.columns)
    sp = sp[ids].apply(pd.to_numeric, errors="coerce").where(lambda x: x > 0)
    cnt = sp.groupby(sp.index.normalize()).size()
    days = cnt[(cnt == 288) & (cnt.index.dayofweek < 5)].index
    g = dict(tuple(sp.groupby(sp.index.normalize())))
    SPD = np.stack([g[d].to_numpy(np.float32) for d in days])          # (T,288,S)
    names = sorted(sel.corridor.unique())
    H = np.column_stack([(sel.corridor.values == c).astype(float) for c in names])
    return SPD, H, days, names

def cmean(v, H):
    return np.stack([np.nanmean(v[..., H[:, g] > 0], axis=-1) for g in range(H.shape[1])], -1)

def build_C(SPD, ref, thr, H):
    T = SPD.shape[0]; C = np.zeros((T, H.shape[1], 3, 2))
    for q, (a, b) in enumerate(BL):
        w = SPD[:, a:b, :]; ok = ~np.isnan(w); n = ok.sum(1).astype(float); n[n == 0] = np.nan
        C[:, :, q, 0] = cmean(((w >= thr[0] * ref) & ok).sum(1) / n, H)
        C[:, :, q, 1] = cmean(((w < thr[1] * ref) & ok).sum(1) / n, H)
    return C

def build_outcomes(SPD, ref, H):
    """burden = share of readings < 0.5*ref (AM,PM); variability = within-window speed CV (independent of thresholds)."""
    b = []
    for a, c in (BL[0], BL[2]):
        w = SPD[:, a:c, :]; ok = ~np.isnan(w); n = ok.sum(1).astype(float); n[n == 0] = np.nan
        b.append(cmean(((w < 0.5 * ref) & ok).sum(1) / n, H))
    w = np.concatenate([SPD[:, 72:108], SPD[:, 192:228]], 1)
    return np.mean(b, 0), cmean(np.nanstd(w, 1) / np.nanmean(w, 1), H)

capfn = lambda c: np.maximum(0, np.minimum(np.minimum(c[..., 0], c[..., 1]), (1 - c[..., 0] - c[..., 1]) / np.sqrt(2)))

def make_dataset(C, m, kappa):
    T, J, K, _ = C.shape
    D = np.full((T, J, K), np.nan)
    for t in range(m - 1, T):
        w = C[t - m + 1:t + 1]; D[t] = np.sqrt(np.square(w - w.mean(0)).sum(-1).mean(0))
    F = np.full_like(C, np.nan)
    for t in range(3, T): F[t] = (C[t-1] + .5 * C[t-2] + .25 * C[t-3]) / 1.75
    FC, RC = capfn(F), capfn(C); A = kappa * D; Y = np.minimum(A, FC); R = np.minimum(A, RC)
    t0 = max(6, m + 2); rows = []; ii = []; jj = []; kk = []
    onehot = np.broadcast_to(np.eye(K), (J, K, K))
    for t in range(t0, T):
        hist = []
        for h in (t - 3, t - 2, t - 1):
            mu, nu = C[h, ..., 0], C[h, ..., 1]
            pe = np.linalg.norm(C[h] - F[h], axis=-1)
            hist.append(np.stack([mu, nu, 1 - mu - nu, D[h], R[h], RC[h], pe], -1))
        rows.append(np.concatenate(hist + [onehot, F[t], FC[t][..., None]], -1).reshape(J * K, -1))
        jj += [j for j in range(J) for _ in range(K)]; kk += list(range(K)) * J; ii += [t] * (J * K)
    X = np.concatenate(rows).astype(np.float32); ii, jj, kk = map(np.asarray, (ii, jj, kk))
    return dict(X=X, ii=ii, jj=jj, kk=kk, C=C, F=F, FC=FC, RC=RC, D=D, A=A, R=R, m=m, kappa=kappa,
                y=Y[ii, jj, kk].astype(np.float32), limit=FC[ii, jj, kk].astype(np.float32),
                rstar=R[ii, jj, kk], unc=A[ii, jj, kk])

# ------------------------------------------------------------------ models
class Bounded(nn.Module):
    def __init__(self, n):
        super().__init__(); self.net = nn.Sequential(nn.Linear(n, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))
    def forward(self, x, cap): return cap * torch.sigmoid(self.net(x).squeeze(-1))

def T_(a):
    return torch.tensor(a, dtype=torch.float32)

def fit_one(tr, va, delta, seed, cfg):
    set_all(seed); g = torch.Generator().manual_seed(seed)
    net = Bounded(tr[0].shape[1]); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(*map(T_, tr)), batch_size=64, shuffle=True, generator=g)
    xv, cv, yv = map(T_, va); best, state, wait = np.inf, None, 0
    for _ in range(cfg["epochs"]):
        net.train()
        for bx, bc, by in loader:
            opt.zero_grad(); nn.functional.huber_loss(net(bx, bc), by, delta=delta).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        net.eval()
        with torch.no_grad(): s = torch.mean(torch.abs(net(xv, cv) - yv)).item()
        if s < best - 1e-6: best, state, wait = s, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= cfg["patience"]:
                break
    net.load_state_dict(state); net.eval(); return best, net

def garch_path(E, a, b, v0):
    s2 = np.full(E.shape, np.nan); s2[1] = v0; w = v0 * (1 - a - b)
    for t in range(2, E.shape[0]): s2[t] = w + a * E[t-1] ** 2 + b * s2[t-1]
    return s2

def baselines(ds, tr_m, va_m, tr_t, Z, cfg):
    ii, jj, kk, lim, y, A, D, C = ds["ii"], ds["jj"], ds["kk"], ds["limit"], ds["y"], ds["A"], ds["D"], ds["C"]
    kap, m = ds["kappa"], ds["m"]; out = {}
    mae = lambda q: np.abs(q[va_m] - y[va_m]).mean()
    out["persistence"] = np.minimum(kap * D[ii-1, jj, kk], lim)
    w = np.stack([C[ii-q, jj, kk] for q in range(m-1, 0, -1)] + [ds["F"][ii, jj, kk]])
    out["plug_in"] = np.minimum(kap * np.sqrt(np.square(w - w.mean(0)).sum(-1).mean(0)), lim)
    out["always_cap"] = lim.copy(); out["zero_radius"] = np.zeros_like(lim)
    best = min(((mae(np.clip(Ridge(alpha=a).fit(Z[tr_m], y[tr_m]).predict(Z), 0, lim)), a) for a in (.01, .1, 1, 10, 100, 1000)))
    out["ridge"] = np.clip(Ridge(alpha=best[1]).fit(Z[tr_m], y[tr_m]).predict(Z), 0, lim)
    cand = []
    for d in (1, 2, 3):
        for lr in (.03, .1):
            gb = GradientBoostingRegressor(max_depth=d, n_estimators=100, learning_rate=lr, random_state=0).fit(Z[tr_m], y[tr_m])
            q = np.clip(gb.predict(Z), 0, lim); cand.append((mae(q), q))
    out["boosting"] = min(cand, key=lambda c: c[0])[1]
    cand = []
    for lam in (.3, .5, .7, .9):
        S = np.full_like(D, np.nan); first = m - 1; S[first] = D[first]
        for t in range(first + 1, D.shape[0]): S[t] = lam * S[t-1] + (1 - lam) * D[t]
        q = np.minimum(kap * S[ii-1, jj, kk], lim); cand.append((mae(q), q))
    out["ewma_dispersion"] = min(cand, key=lambda c: c[0])[1]
    E = np.full_like(C, np.nan); E[1:] = C[1:] - C[:-1]
    tr_t = np.asarray([t for t in tr_t if t >= 2]); fit_s = lambda s: (A[ii, jj, kk][tr_m] * s[tr_m]).sum() / (s[tr_m] ** 2).sum()
    cand = []
    for lam in (.8, .9, .94, .97):
        v = np.full_like(E, np.nan); v[1] = E[1] ** 2
        for t in range(2, E.shape[0]): v[t] = lam * v[t-1] + (1 - lam) * E[t] ** 2
        s = np.sqrt(v[ii-1, jj, kk].sum(-1)); q = np.minimum(fit_s(s) * s, lim); cand.append((mae(q), q))
    out["ewma_innovation"] = min(cand, key=lambda c: c[0])[1]
    v0 = np.nanmean(E[tr_t] ** 2); cand = []
    for a in (.05, .1, .2, .3):
        for b in (.5, .6, .7, .8, .9):
            if a + b >= .999: continue
            s2 = garch_path(E, a, b, v0); qll = 0.5 * (np.log(s2[tr_t]) + E[tr_t] ** 2 / s2[tr_t]).sum()
            cand.append((qll, a, b))
    _, a, b = min(cand); s2 = garch_path(E, a, b, v0); s = np.sqrt(s2[ii, jj, kk].sum(-1))
    out["garch"] = np.minimum(fit_s(s) * s, lim)
    return out

# ------------------------------------------------------------------ decisions
def flag_set(P, F, t, lam, k):
    base = (F[t, ..., 0] - F[t, ..., 1]).mean(-1)
    return np.argsort(base - lam * P[t].mean(-1), kind="stable")[:k]

def policy_days(P, F, outc, days, lam, k):
    J = outc.shape[1]; res = []
    for t in days:
        fl = flag_set(P, F, t, lam, k); top = np.argsort(-outc[t], kind="stable")[:k]
        res.append((len(set(fl) & set(top)) / k, outc[t][np.setdiff1d(np.arange(J), fl)].sum(), tuple(sorted(fl))))
    return res

def select_lambda(P, F, outc, va_t, k, lams):
    sc = [(np.mean([r[0] for r in policy_days(P, F, outc, va_t, l, k)]),
           -np.mean([r[1] for r in policy_days(P, F, outc, va_t, l, k)]), -l, l) for l in lams]
    return max(sc)[3]

def pred_array(q, ds, mask):
    P = np.full(ds["C"].shape[:3], np.nan); P[ds["ii"][mask], ds["jj"][mask], ds["kk"][mask]] = q[mask]; return P

# ------------------------------------------------------------------ one fold
def run_fold(k, SPD, H, cfg):
    T, S = SPD.shape[0], SPD.shape[2]; m, kap = cfg["m"], cfg["kappa"]
    tds = np.arange(max(6, m + 2), T); s = cfg["init"] + k * cfg["step"]
    tr_t, va_t, te_t = tds[:s], tds[s:s + cfg["val"]], tds[s + cfg["val"]:s + cfg["val"] + cfg["test"]]
    ref = np.nanpercentile(SPD[:tr_t[-1] + 1].reshape(-1, S), 85, axis=0)
    C = build_C(SPD, ref, cfg["thr"], H); burden, var = build_outcomes(SPD, ref, H)
    ds = make_dataset(C, m, kap); ii, jj, kk = ds["ii"], ds["jj"], ds["kk"]; F = ds["F"]
    tr_m, va_m, te_m = (np.isin(ii, a) for a in (tr_t, va_t, te_t))
    X = ds["X"]; assert not np.isnan(X).any()
    mu_, sd_ = X[tr_m].mean(0), X[tr_m].std(0); sd_[sd_ < 1e-7] = 1; Z = (X - mu_) / sd_
    lim, y = ds["limit"], ds["y"]
    tr = (Z[tr_m], lim[tr_m], y[tr_m]); va = (Z[va_m], lim[va_m], y[va_m])
    runs = [(d, sd) + fit_one(tr, va, d, sd, cfg) for d in cfg["deltas"] for sd in range(cfg["n_seeds"])]
    choice = min(cfg["deltas"], key=lambda d: np.mean([r[2] for r in runs if r[0] == d]))
    chosen = [r for r in runs if r[0] == choice]
    with torch.no_grad(): seed_pred = np.stack([r[3](T_(Z), T_(lim)).numpy() for r in chosen])
    preds = dict(neural=seed_pred.mean(0)); preds.update(baselines(ds, tr_m, va_m, tr_t, Z, cfg))
    keep = va_m | te_m; Cc, Fc = C[ii, jj, kk], F[ii, jj, kk]
    last = C[ii - 1, jj, kk]; mean3 = np.mean([C[ii - q, jj, kk] for q in (1, 2, 3)], 0)
    cells = pd.DataFrame(dict(fold=k, t=ii[keep], j=jj[keep], c=kk[keep], split=np.where(te_m[keep], "test", "val"),
                              y=y[keep], limit=lim[keep], rstar=ds["rstar"][keep], unc=ds["unc"][keep],
                              active=(ds["unc"] >= lim)[keep],
                              ec=np.linalg.norm(Cc - Fc, axis=-1)[keep], ec_last=np.linalg.norm(Cc - last, axis=-1)[keep],
                              ec_mean3=np.linalg.norm(Cc - mean3, axis=-1)[keep]))
    for nm, q in preds.items(): cells[nm] = q[keep]
    seedrows = pd.DataFrame([dict(fold=k, seed=r[1], delta=r[0], val_mae=r[2],
                                  test_mae=np.abs(sp_[te_m] - y[te_m]).mean())
                             for r, sp_ in zip(chosen, seed_pred)])
    Pens = pred_array(preds["neural"], ds, keep); Pseed = [pred_array(sp_, ds, keep) for sp_ in seed_pred]
    Rret = ds["R"]; dec, lt, cert = [], [], []
    for oname, outc in (("burden", burden), ("variability", var)):
        for kcap in cfg["ks"]:
            lam = select_lambda(Pens, F, outc, va_t, kcap, cfg["lams"])
            lt.append(dict(fold=k, outcome=oname, k=kcap, who="ensemble", lam=lam))
            for si, Ps in enumerate(Pseed):
                lt.append(dict(fold=k, outcome=oname, k=kcap, who=f"seed{si}", lam=select_lambda(Ps, F, outc, va_t, kcap, cfg["lams"])))
            base0 = policy_days(Pens, F, outc, te_t, 0, kcap)
            def add(pol, res):
                for t, r, b0 in zip(te_t, res, base0):
                    dec.append(dict(fold=k, t=t, outcome=oname, k=kcap, policy=pol, capture=r[0], missed=r[1], changed=int(r[2] != b0[2])))
            add("neural_selected", policy_days(Pens, F, outc, te_t, lam, kcap)); add("lambda0", base0)
            for l in cfg["lams"][1:]: add(f"neural_lam{l}", policy_days(Pens, F, outc, te_t, l, kcap))
            naive = []
            for t in te_t:
                fl = np.argsort(-outc[t - 1], kind="stable")[:kcap]; top = np.argsort(-outc[t], kind="stable")[:kcap]
                naive.append((len(set(fl) & set(top)) / kcap, outc[t][np.setdiff1d(np.arange(outc.shape[1]), fl)].sum(), ()))
            add("naive_prev_day", naive)
            add("random", [(kcap / outc.shape[1], np.nan, ()) for _ in te_t])
    vc = cells[cells.split == "val"]
    for lam in (0.0, 1.0):
        epc = np.array([vc[vc.c == e].ec.quantile(.9) for e in range(3)])
        epr = np.array([(vc[vc.c == e].neural - vc[vc.c == e].rstar).abs().quantile(.9) for e in range(3)])
        B = np.mean(np.sqrt(2) * epc + lam * epr)
        for t in te_t:
            base = (F[t, ..., 0] - F[t, ..., 1]).mean(-1); Sf = base - lam * Pens[t].mean(-1)
            Ss = (C[t, ..., 0] - C[t, ..., 1]).mean(-1) - lam * Rret[t].mean(-1)
            J = len(Sf); pairs = [(u, v) for u in range(J) for v in range(u + 1, J)]
            cf = [abs(Sf[u] - Sf[v]) > 2 * B for u, v in pairs]
            rev = [np.sign(Sf[u] - Sf[v]) != np.sign(Ss[u] - Ss[v]) for u, v in pairs]
            cert.append(dict(fold=k, t=t, lam=lam, budget=B, pairs=len(pairs), certified=sum(cf),
                             reversals_all=sum(rev), reversals_certified=sum(r and c for r, c in zip(rev, cf))))
    return cells, pd.DataFrame(dec), pd.DataFrame(lt), pd.DataFrame(cert), seedrows, dict(delta=choice)

def n_folds(T, cfg):
    N = T - max(6, cfg["m"] + 2); n = 0
    while cfg["init"] + n * cfg["step"] + cfg["val"] + cfg["test"] <= N: n += 1
    return n if cfg["max_folds"] is None else min(n, cfg["max_folds"])

def run_all(SPD, H, cfg, verbose=True):
    out = []
    for k in range(n_folds(SPD.shape[0], cfg)):
        out.append(run_fold(k, SPD, H, cfg))
        if verbose: print(f"fold {k} done  (delta={out[-1][-1]['delta']})", flush=True)
    return [pd.concat([o[i] for o in out], ignore_index=True) for i in range(5)]

METHODS = ["neural", "persistence", "plug_in", "ridge", "boosting", "ewma_dispersion", "ewma_innovation", "garch", "always_cap", "zero_radius"]

def block_boot(x, B=20000, L=5, seed=2026):
    x = np.asarray(x, float); n = len(x); rng = np.random.default_rng(seed); nb = int(np.ceil(n / L)); out = np.empty(B)
    for b in range(B):
        idx = np.concatenate([(s + np.arange(L)) % n for s in rng.integers(0, n, nb)])[:n]; out[b] = x[idx].mean()
    return x.mean(), *np.percentile(out, [2.5, 97.5])

def analyze(cells, dec, lt, cert, seedrows, cfg, save=True):
    od = cfg["outdir"]; os.makedirs(od, exist_ok=True); res = {}
    te = cells[cells.split == "test"]
    daily = te.groupby(["fold", "t"])[list(METHODS)].apply(lambda g: g.sub(te.loc[g.index, "y"], axis=0).abs().mean()).reset_index().sort_values("t")
    pooled = pd.DataFrame({mt: dict(mae=(te[mt] - te.y).abs().mean(), rmse=np.sqrt(((te[mt] - te.y) ** 2).mean()),
                                    mae_star=(te[mt] - te.rstar).abs().mean(),
                                    mae_active=(te[mt] - te.y)[te.active].abs().mean(),
                                    mae_inactive=(te[mt] - te.y)[~te.active].abs().mean()) for mt in METHODS}).T
    res["pooled_radius_errors"] = pooled
    pr = []
    for other in METHODS[1:8]:
        d = (daily.neural - daily[other]).values
        for L in (1, 5):
            mean, lo, hi = block_boot(d, L=L); pr.append(dict(vs=other, block=L, mean_diff=mean, lo=lo, hi=hi, share_days_neural_better=(d < 0).mean()))
    res["paired_daily_mae"] = pd.DataFrame(pr)
    f = daily.groupby("fold")[["neural", "persistence", "plug_in"]].mean(); f["neural_minus_persistence"] = f.neural - f.persistence
    res["by_fold"] = f
    val = []
    for mt in ("neural", "persistence", "plug_in", "ewma_innovation", "garch", "ridge", "boosting"):
        for name, sub in (("all", te[te.limit > 1e-9]), ("cap_inactive", te[(te.limit > 1e-9) & ~te.active])):
            r1 = spearmanr(sub[mt] / sub.limit, sub.ec); r2 = spearmanr(sub[mt], sub.unc)
            val.append(dict(method=mt, subset=name, n=len(sub), rho_ratio_vs_center_err=r1.correlation, p1=r1.pvalue,
                            rho_pred_vs_realized_dispersion=r2.correlation, p2=r2.pvalue))
    res["radius_validity"] = pd.DataFrame(val)
    sub = te[te.limit > 1e-9].copy(); sub["decile"] = pd.qcut((sub.neural / sub.limit).rank(method="first"), 10, labels=False)
    res["neural_decile_table"] = sub.groupby("decile").agg(pred_ratio=("neural", lambda s: (s / sub.loc[s.index, "limit"]).mean()),
                                                        mean_center_err=("ec", "mean"), mean_realized_dispersion=("unc", "mean"))
    res["center_accuracy"] = pd.DataFrame({nm: dict(MAE=te[c].mean(), RMSE=np.sqrt((te[c] ** 2).mean()))
                                           for nm, c in (("weighted_3day (used)", "ec"), ("last_value", "ec_last"), ("equal_mean_3day", "ec_mean3"))}).T
    dsum = dec.groupby(["outcome", "k", "policy"]).agg(capture=("capture", "mean"), missed=("missed", "mean"), changed_days=("changed", "sum"), n_days=("t", "count")).reset_index()
    res["decision_summary"] = dsum
    pair = []
    for oname in ("burden", "variability"):
        for kc in cfg["ks"]:
            a = dec[(dec.outcome == oname) & (dec.k == kc)].pivot_table(index="t", columns="policy", values="capture")
            for other in ("lambda0", "naive_prev_day"):
                mean, lo, hi = block_boot((a.neural_selected - a[other]).values, L=5)
                pair.append(dict(outcome=oname, k=kc, vs=other, mean_diff_capture=mean, lo=lo, hi=hi))
    res["decision_paired"] = pd.DataFrame(pair)
    stab = lt[lt.who != "ensemble"].groupby(["outcome", "k", "lam"]).size().rename("count").reset_index()
    stab["share"] = stab["count"] / stab.groupby(["outcome", "k"])["count"].transform("sum"); res["lambda_stability_seed_level"] = stab
    res["lambda_selected_ensemble"] = lt[lt.who == "ensemble"]
    res["certificate"] = cert.groupby("lam")[["pairs", "certified", "reversals_all", "reversals_certified"]].sum().assign(
        certified_share=lambda d: d.certified / d.pairs)
    ssum = seedrows.groupby("seed").test_mae.agg(["mean", "std"]); res["seed_level_test_mae"] = ssum
    if save:
        for nm, d in res.items(): d.to_csv(f"{od}/{nm}.csv")
        for nm, d in dict(cells=cells, daily_mae=daily, decisions_daily=dec, certificate_daily=cert, seed_rows=seedrows).items(): d.to_csv(f"{od}/{nm}.csv", index=False)
    return res
