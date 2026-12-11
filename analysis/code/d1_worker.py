
"""Addendum D1: original vs reachable-cap output map, main seven-fold design (run B), same environment."""
import os, sys, time, numpy as np, pandas as pd
WD = os.environ["CS_WORKDIR"]; CODE = f"{WD}/code"; CACHE = f"{WD}/.cache"; sys.path.insert(0, CODE)
import torch; torch.set_num_threads(1)
from torch import nn
import bay_rolling_origin_pipeline as P

class Reachable(nn.Module):
    """r = R * min(1, (1 + 0.05) * sigmoid(z)): can equal the cap, never exceeds it."""
    def __init__(self, n):
        super().__init__(); self.net = nn.Sequential(nn.Linear(n, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))
    def forward(self, x, cap): return cap * torch.clamp(1.05 * torch.sigmoid(self.net(x).squeeze(-1)), max=1.0)

ORIGINAL = P.Bounded
DELTAS = (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05)

def run(variant, folds, outdir):
    z = np.load(f"{CACHE}/spd.npz", allow_pickle=True); SPD, H = z["SPD"], z["H"]; os.makedirs(outdir, exist_ok=True)
    P.Bounded = Reachable if variant == "reachable" else ORIGINAL
    cfg = {**P.CFG, "init": 40, "val": 10, "test": 10, "step": 10, "m": 3, "n_seeds": 5, "deltas": DELTAS}
    for k in folds:
        fn = f"{outdir}/{variant}_fold{k}.csv"
        if os.path.exists(fn): continue
        t0 = time.time(); T, S = SPD.shape[0], SPD.shape[2]; tds = np.arange(6, T); s = 40 + 10 * k
        tr_t, va_t, te_t = tds[:s], tds[s:s+10], tds[s+10:s+20]
        ref = np.nanpercentile(SPD[:tr_t[-1] + 1].reshape(-1, S), 85, axis=0)
        ds = P.make_dataset(P.build_C(SPD, ref, cfg["thr"], H), 3, 1.0); ii = ds["ii"]
        tr_m, va_m, te_m = (np.isin(ii, a) for a in (tr_t, va_t, te_t))
        X = ds["X"]; mu_, sd_ = X[tr_m].mean(0), X[tr_m].std(0); sd_[sd_ < 1e-7] = 1; Z = (X - mu_) / sd_
        lim, y = ds["limit"], ds["y"]
        tr = (Z[tr_m], lim[tr_m], y[tr_m]); va = (Z[va_m], lim[va_m], y[va_m])
        runs = [(d, sd) + P.fit_one(tr, va, d, sd, cfg) for d in DELTAS for sd in range(5)]
        choice = min(DELTAS, key=lambda d: np.mean([r[2] for r in runs if r[0] == d]))
        with torch.no_grad(): pred = np.stack([r[3](P.T_(Z), P.T_(lim)).numpy() for r in runs if r[0] == choice]).mean(0)
        keep = va_m | te_m
        pd.DataFrame(dict(fold=k, t=ii[keep], j=ds["jj"][keep], c=ds["kk"][keep], split=np.where(te_m[keep], "test", "val"),
                          y=y[keep], limit=lim[keep], active=(ds["unc"] >= lim)[keep], pred=pred[keep], delta=choice)).to_csv(fn + ".tmp", index=False)
        os.replace(fn + ".tmp", fn); print(f"{variant} fold {k} done in {time.time()-t0:.0f}s (delta {choice})", flush=True)
