# bay_extensions.py  -- run in the SAME folder as bay_rolling_origin_pipeline.py
import sys
import numpy as np, pandas as pd, torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from scipy.optimize import linprog
import bay_rolling_origin_pipeline as P

EPS = 1e-4
BETAS = (0.0, .05, .1, .15, .2, .25, .3, .4, .5, 1.0)      # declare before running
STACK_BASE = ["persistence", "plug_in", "plugin_bc_fixed", "plugin_bc_val", "ridge", "boosting", "ewma_dispersion"]
EXTRA = ["plugin_bc_fixed", "plugin_bc_val", "residual_bc", "stack"]
COMPARATORS = ["persistence", "plug_in", "plugin_bc_fixed", "plugin_bc_val", "ridge",
               "boosting", "ewma_dispersion", "ewma_innovation", "garch",
               "residual_bc", "stack"]

def corrected_plugins(ds, va_m):
    C, F, ii, jj, kk = ds["C"], ds["F"], ds["ii"], ds["jj"], ds["kk"]
    lim, y, m, kap = ds["limit"], ds["y"], ds["m"], ds["kappa"]
    T = C.shape[0]
    ec2 = np.full(C.shape[:3], np.nan)
    ec2[3:] = np.square(C[3:] - F[3:]).sum(-1)
    e = np.array([np.nanmean(ec2[p]) if p >= 3 else np.nan for p in range(T)])
    S2 = np.full(T, np.nan)
    for t in range(T):
        lo = max(t - 5, 3)
        if lo < t:
            S2[t] = e[lo:t].mean()
    s2 = S2[ii]
    assert not np.isnan(s2).any(), "s2 undefined for some origins"
    w = np.stack([C[ii - q, jj, kk] for q in range(m - 1, 0, -1)] + [F[ii, jj, kk]])
    d2 = np.square(w - w.mean(0)).sum(-1).mean(0)
    beta0 = (m - 1) / m ** 2
    f = lambda b: np.minimum(kap * np.sqrt(d2 + b * s2), lim)
    assert va_m.sum() > 0, "empty validation set"
    scores = [(np.abs(f(b)[va_m] - y[va_m]).mean(), b) for b in BETAS]
    assert all(np.isfinite(s) for s, _ in scores), "non-finite validation MAE"
    b_star = min(scores)[1]
    return f(beta0), f(b_star), b_star, beta0

class ResidualBounded(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n, 32), nn.ReLU(),
                                 nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, cap, base):
        p = (base / cap.clamp_min(1e-9)).clamp(EPS, 1 - EPS)
        z0 = torch.log(p / (1 - p))
        return cap * torch.sigmoid(z0 + self.net(x).squeeze(-1))

def fit_residual(tr, va, delta, seed, cfg):
    P.set_all(seed)
    g = torch.Generator().manual_seed(seed)
    net = ResidualBounded(tr[0].shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(*map(P.T_, tr)), batch_size=64,
                        shuffle=True, generator=g)
    xv, cv, yv, bv = map(P.T_, va)
    best, state, wait = np.inf, None, 0
    for _ in range(cfg["epochs"]):
        net.train()
        for bx, bc, by, bb in loader:
            opt.zero_grad()
            nn.functional.huber_loss(net(bx, bc, bb), by, delta=delta).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            s = torch.mean(torch.abs(net(xv, cv, bv) - yv)).item()
        if s < best - 1e-6:
            best, state, wait = s, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= cfg["patience"]:
                break
    net.load_state_dict(state)
    net.eval()
    return best, net

def fit_stack_weights(P_val, y_val):
    n, K = P_val.shape
    c = np.r_[np.zeros(K), np.ones(n)]
    A_ub = np.block([[P_val, -np.eye(n)], [-P_val, -np.eye(n)]])
    b_ub = np.r_[y_val, -y_val]
    A_eq = np.r_[np.ones(K), np.zeros(n)][None, :]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1.0],
                  bounds=[(0, None)] * (K + n), method="highs")
    assert res.success, res.message
    return res.x[:K]

def n_folds_ext(T, cfg, t0):
    N = T - t0
    n = 0
    while cfg["init"] + n * cfg["step"] + cfg["val"] + cfg["test"] <= N:
        n += 1
    if cfg.get("max_folds"):
        n = min(n, cfg["max_folds"])
    return n

def run_fold_ext(k, SPD, H, cfg):
    T, S = SPD.shape[0], SPD.shape[2]
    m, kap = cfg["m"], cfg["kappa"]
    t0 = cfg.get("t0", max(6, m + 2))
    assert t0 >= max(6, m + 2)
    tds = np.arange(t0, T)
    s = cfg["init"] + k * cfg["step"]
    tr_t, va_t = tds[:s], tds[s:s + cfg["val"]]
    te_t = tds[s + cfg["val"]:s + cfg["val"] + cfg["test"]]
    assert len(va_t) == cfg["val"] and len(te_t) == cfg["test"], "fold exceeds available days"
    ref = np.nanpercentile(SPD[:tr_t[-1] + 1].reshape(-1, S), 85, axis=0)
    C = P.build_C(SPD, ref, cfg["thr"], H)
    ds = P.make_dataset(C, m, kap)
    ii, jj, kk = ds["ii"], ds["jj"], ds["kk"]
    tr_m, va_m, te_m = (np.isin(ii, a) for a in (tr_t, va_t, te_t))
    assert tr_m.sum() > 0 and va_m.sum() > 0 and te_m.sum() > 0
    X = ds["X"]
    assert not np.isnan(X).any()
    mu_, sd_ = X[tr_m].mean(0), X[tr_m].std(0)
    sd_[sd_ < 1e-7] = 1
    Z = (X - mu_) / sd_
    lim, y = ds["limit"], ds["y"]

    tr = (Z[tr_m], lim[tr_m], y[tr_m])
    va = (Z[va_m], lim[va_m], y[va_m])
    runs = [(d, sd) + P.fit_one(tr, va, d, sd, cfg)
            for d in cfg["deltas"] for sd in range(cfg["n_seeds"])]
    choice = min(cfg["deltas"], key=lambda d: np.mean([r[2] for r in runs if r[0] == d]))
    chosen = [r for r in runs if r[0] == choice]
    with torch.no_grad():
        preds = dict(neural=np.stack([r[3](P.T_(Z), P.T_(lim)).numpy() for r in chosen]).mean(0))
    preds.update(P.baselines(ds, tr_m, va_m, tr_t, Z, cfg))

    fx, vl, b_star, beta0 = corrected_plugins(ds, va_m)
    preds["plugin_bc_fixed"], preds["plugin_bc_val"] = fx, vl

    base = fx.astype(np.float32)
    tr_r = (Z[tr_m], lim[tr_m], y[tr_m], base[tr_m])
    va_r = (Z[va_m], lim[va_m], y[va_m], base[va_m])
    runs_r = [(d, sd) + fit_residual(tr_r, va_r, d, sd, cfg)
              for d in cfg["deltas"] for sd in range(cfg["n_seeds"])]
    choice_r = min(cfg["deltas"], key=lambda d: np.mean([r[2] for r in runs_r if r[0] == d]))
    chosen_r = [r for r in runs_r if r[0] == choice_r]
    with torch.no_grad():
        preds["residual_bc"] = np.stack(
            [r[3](P.T_(Z), P.T_(lim), P.T_(base)).numpy() for r in chosen_r]).mean(0)

    Pm = np.column_stack([preds[b] for b in STACK_BASE])
    w = fit_stack_weights(Pm[va_m], y[va_m])
    preds["stack"] = Pm @ w

    keep = va_m | te_m
    cells = pd.DataFrame(dict(
        fold=k, t=ii[keep], j=jj[keep], c=kk[keep],
        split=np.where(te_m[keep], "test", "val"),
        y=y[keep], limit=lim[keep], rstar=ds["rstar"][keep], unc=ds["unc"][keep],
        active=(ds["unc"] >= lim)[keep]))
    for nm, q in preds.items():
        cells[nm] = q[keep]
    info = dict(fold=k, m=m, delta=choice, delta_res=choice_r, beta_star=b_star,
                beta0=beta0, **{f"w_{b}": float(x) for b, x in zip(STACK_BASE, w)})
    return cells, info

def run_all_ext(SPD, H, cfg, verbose=True):
    t0 = cfg.get("t0", max(6, cfg["m"] + 2))
    nf = n_folds_ext(SPD.shape[0], cfg, t0)
    outs = []
    for k in range(nf):
        outs.append(run_fold_ext(k, SPD, H, cfg))
        if verbose:
            print(f"m={cfg['m']} fold {k + 1}/{nf} done", flush=True)
    cells = pd.concat([o[0] for o in outs], ignore_index=True)
    info = pd.DataFrame([o[1] for o in outs])
    return cells, info

def daily_table(cells):
    te = cells[cells["split"] == "test"]
    methods = [c for c in te.columns if c not in
               ("fold", "t", "j", "c", "split", "y", "limit", "rstar", "unc", "active")]
    err = te[methods].sub(te["y"], axis=0).abs()
    err[["fold", "t"]] = te[["fold", "t"]]
    return err.groupby(["fold", "t"], as_index=False)[methods].mean().sort_values("t")

def stats_table(daily, comparators=COMPARATORS, B=20000, L=5, seed=2026):
    n = len(daily)
    nb = int(np.ceil(n / L))

    def boot(x, rng):
        starts = rng.integers(0, n, size=(B, nb))
        idx = ((starts[:, :, None] + np.arange(L)[None, None, :]) % n).reshape(B, -1)[:, :n]
        return x[idx].mean(axis=1)

    rows, raw = [], []
    for col in comparators:
        x = (daily["neural"] - daily[col]).to_numpy()
        mean = x.mean()
        lo, hi = np.percentile(boot(x, np.random.default_rng(seed)), [2.5, 97.5])
        null = boot(x - mean, np.random.default_rng(seed + 1))
        raw.append((np.sum(np.abs(null) >= abs(mean)) + 1) / (B + 1))
        rows.append(dict(comparator=col, mean_diff=mean, lo=lo, hi=hi,
                         dz=mean / x.std(ddof=1), days_neural_better_pct=100 * (x < 0).mean()))
    K = len(raw)
    order = np.argsort(raw)
    adj, run = np.empty(K), 0.0
    for r, i in enumerate(order):
        run = max(run, (K - r) * raw[i])
        adj[i] = min(1.0, run)
    out = pd.DataFrame(rows)
    out["p_raw"], out["holm_p"] = raw, adj
    return out

if __name__ == "__main__":
    SPEED_CSV, META_CSV = "pems_bay_speed_clean_full.csv", "pems_bay_meta_clean.csv"
    QUICK = "quick" in sys.argv          # python bay_extensions.py quick  -> fast smoke test
    SPD, H, days, names = P.load_data(SPEED_CSV, META_CSV)
    MAIN = {**P.CFG, "init": 40, "val": 10, "test": 10, "step": 10, "max_folds": None,
            "deltas": (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05)}
    SWEEP_M = (3,)
    if QUICK:
        MAIN.update(n_seeds=1, epochs=5, patience=2, max_folds=1, deltas=(0.01,))
    for m in SWEEP_M:
        cfg = {**MAIN, "m": m}
        if len(SWEEP_M) > 1:
            cfg["t0"] = max(6, max(SWEEP_M) + 2)
        cells, info = run_all_ext(SPD, H, cfg)
        tag = f"ext_m{m}"
        cells.to_csv(f"{tag}_cells.csv", index=False)
        info.to_csv(f"{tag}_fold_info.csv", index=False)
        daily = daily_table(cells)
        daily.to_csv(f"{tag}_daily_mae.csv", index=False)
        if not QUICK:
            stats_table(daily).to_csv(f"{tag}_table11.csv", index=False)
        print(tag, "test days:", len(daily),
              "| neural-persistence:", (daily.neural - daily.persistence).mean())