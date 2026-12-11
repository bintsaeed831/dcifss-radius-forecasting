
"""Addendum D2: radius term added to the previous-day rule (analysis plan addendum 1)."""
import os, sys, numpy as np, pandas as pd
WD = os.environ["CS_WORKDIR"]; sys.path.insert(0, f"{WD}/code")
import pipe_core as PC, rev_tools as RT
LAMS = (-3, -1, -0.5, 0, 0.5, 1, 3); SOURCES = ("neural", "plugin_bc_fixed", "rstar")
def run():
    z = np.load(f"{WD}/.cache/spd.npz", allow_pickle=True); SPD, H = z["SPD"], z["H"]
    cb = pd.read_csv("data_out/runB_cells_with_har.csv"); rows = []
    for k in range(7):
        T, S = SPD.shape[0], SPD.shape[2]; tds = np.arange(6, T); s = 40 + 10 * k
        tr_t = tds[:s]
        ref = np.nanpercentile(SPD[:tr_t[-1] + 1].reshape(-1, S), 85, axis=0)
        burden, _ = PC.build_outcomes(SPD, ref, H)
        ck = cb[cb.fold == k]
        for src in SOURCES:
            rb = ck.groupby(["t", "split", "j"])[src].mean().unstack("j")          # mean radius over criteria
            for (t, split), r in rb.iterrows():
                r = r.to_numpy(); prev = burden[t - 1]; top3 = {kk: set(np.argsort(-burden[t], kind="stable")[:kk]) for kk in (2, 3, 4)}
                for lam in LAMS:
                    A = prev + lam * r; order = np.argsort(-A, kind="stable")
                    for kk in (2, 3, 4):
                        rows.append(dict(fold=k, t=t, split=split, source=src, lam=lam, k=kk, capture=len(set(order[:kk]) & top3[kk]) / kk))
    d = pd.DataFrame(rows); d.to_csv("data_out/d2_prevday_radius_daily.csv", index=False)
    # lambda selected per fold on validation weekdays (largest mean capture@3; ties -> smallest |lambda|)
    sel = []
    for (k, src), g in d[(d.split == "val") & (d.k == 3)].groupby(["fold", "source"]):
        m = g.groupby("lam").capture.mean(); best = max(m.items(), key=lambda kv: (round(kv[1], 12), -abs(kv[0]), -kv[0]))[0]
        sel.append(dict(fold=k, source=src, lam=best))
    sel = pd.DataFrame(sel); sel.to_csv("data_out/d2_selected_lambda.csv", index=False)
    te = d[d.split == "test"]; out = []
    for kk in (2, 3, 4):
        for src in SOURCES:
            g = te[(te.k == kk) & (te.source == src)].pivot_table(index=["fold", "t"], columns="lam", values="capture").sort_index()
            base = g[0].to_numpy()
            for lam in LAMS:
                x = g[lam].to_numpy() - base; lo, hi = RT.ci(x) if lam != 0 else (0.0, 0.0)
                out.append(dict(k=kk, source=src, lam=str(lam), capture=g[lam].mean(), diff=x.mean(), lo=lo, hi=hi))
            ls = sel[sel.source == src].set_index("fold").lam
            xs = np.array([g.loc[(f, t), ls[f]] for f, t in g.index]); x = xs - base; lo, hi = RT.ci(x)
            out.append(dict(k=kk, source=src, lam="selected", capture=xs.mean(), diff=x.mean(), lo=lo, hi=hi))
    out = pd.DataFrame(out); out.to_csv("data_out/d2_prevday_radius_summary.csv", index=False); return out, sel
if __name__ == "__main__":
    o, s = run(); print(o[o.k == 3].round(3).to_string(index=False)); print(s.pivot(index="fold", columns="source", values="lam"))
