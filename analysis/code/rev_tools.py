
import numpy as np, pandas as pd
COMPARATORS = ["persistence", "plug_in", "plugin_bc_fixed", "plugin_bc_val", "ridge",
               "boosting", "ewma_dispersion", "ewma_innovation", "garch",
               "residual_bc", "stack"]

def har_predict(ds, tr_m, lags=(1, 5, 10)):
    """HAR baseline (analysis plan A): OLS of the uncapped target dispersion on the mean dispersion over the
    last 1, 5 and 10 periods at the origin, fitted on training cells only, then capped by the forecast-center cap."""
    D, ii, jj, kk, lim, A = ds["D"], ds["ii"], ds["jj"], ds["kk"], ds["limit"], ds["A"]
    X = [np.ones(len(ii))]
    for L in lags:
        stack = np.stack([D[np.clip(ii - q, 0, None), jj, kk] if True else None for q in range(1, L + 1)])
        valid = np.stack([(ii - q) >= 0 for q in range(1, L + 1)])
        stack = np.where(valid, stack, np.nan)
        X.append(np.nanmean(stack, 0))
    X = np.column_stack(X); y = A[ii, jj, kk]
    ok = tr_m & np.isfinite(X).all(1) & np.isfinite(y)
    beta = np.linalg.lstsq(X[ok], y[ok], rcond=None)[0]
    a_hat = X @ beta
    return np.minimum(np.maximum(a_hat, 0.0), lim), beta

def ci(x, B=20000, L=5, seed=2026):   # notebook cell 38
    x = np.asarray(x, float); n = len(x); nb = int(np.ceil(n / L)); rng = np.random.default_rng(seed)
    idx = ((rng.integers(0, n, size=(B, nb))[:, :, None] + np.arange(L)) % n).reshape(B, -1)[:, :n]
    m = x[idx].mean(1); return np.percentile(m, [2.5, 97.5])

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

