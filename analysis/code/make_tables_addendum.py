
"""make_tables_addendum.py -- tables and macros for analysis-plan addendum 1 (D1 output map, D2 previous-day rule,
D3 regenerated supplement tables). Run after make_tables.py; appends to tables/results_macros.tex."""
import os, sys, glob, json, numpy as np, pandas as pd
WD = os.environ["CS_WORKDIR"]; sys.path.insert(0, f"{WD}/code")
import rev_tools as RT
mt = {}; exec(open(f"{WD}/code/make_tables.py").read().split("LAB = dict(")[0], mt)   # reuse formatting helpers only
f5, m_, ci_txt, write, table = mt["f5"], mt["m_"], mt["ci_txt"], mt["write"], mt["table"]
MAC = {}
def mac(k, v): MAC[k] = v

# ---------------- D1: output map that can reach the cap
cb = pd.read_csv("data_out/runB_cells_with_har.csv")
parts = {v: pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{WD}/d1/{v}_fold*.csv"))]) for v in ("original", "reachable")}
assert all(len(p) == len(cb) for p in parts.values()), "D1 incomplete"
d = cb[["fold","t","j","c","split","y","limit","active","neural","plugin_bc_fixed"]].copy()
for v, p in parts.items(): d = d.merge(p[["fold","t","j","c","pred"]].rename(columns={"pred": v}), on=["fold","t","j","c"])
d.to_csv("data_out/d1_output_map_cells.csv", index=False)
te = d[d.split == "test"].copy(); te["active"] = te.active.astype(bool); te["day"] = te.fold.astype(str) + "_" + te.t.astype(str)
A_ = lambda s_, c: (s_[c] - s_.y).abs().mean()
def pdiff(a, b, mask=None):
    s_ = te if mask is None else te[mask]
    g = pd.DataFrame({"a": (s_[a] - s_.y).abs(), "b": (s_[b] - s_.y).abs(), "d": s_.day}).groupby("d")[["a","b"]].mean()
    x = (g.a - g.b).to_numpy(); lo, hi = RT.ci(x); return x.mean(), lo, hi
LABD1 = [("Bounded MLP, saved run", "neural"), ("Bounded MLP, retrained", "original"), ("Reachable-cap MLP", "reachable"), ("Corrected plug-in, fixed", "plugin_bc_fixed")]
rows = [[lab, f5(A_(te, c)), f5(A_(te[te.active], c)), f5(A_(te[~te.active], c))] for lab, c in LABD1]
rows.append("MID")
for lab, a, b in [("Reachable $-$ retrained", "reachable", "original"), ("Reachable $-$ corrected plug-in", "reachable", "plugin_bc_fixed"), ("Retrained $-$ corrected plug-in", "original", "plugin_bc_fixed")]:
    rows.append([lab] + [ci_txt(*pdiff(a, b, msk)) for msk in (None, te.active, ~te.active)])
write("tabS_reach", table("tab:reach", "Output map that can reach the cap (main PEMS-BAY design, 70 test weekdays). Upper block: compatible-target MAE; lower block: paired daily MAE differences with 95\\% intervals.",
    "lccc", ["", "Pooled", "Cap-active", "Cap-inactive"], rows, size="\\footnotesize", resize=True,
    note="Retrained and reachable-cap networks were trained in the same software environment with identical inputs, seeds, loss, Huber grid and early stopping; the reachable map is $\\hat r=\\tilde R\\min\\{1,1.05\\,\\sigma(z)\\}$."))
mac("RchMAE", f5(A_(te, "reachable"))); mac("OrgMAE", f5(A_(te, "original"))); mac("RchAct", f5(A_(te[te.active], "reachable"))); mac("OrgAct", f5(A_(te[te.active], "original")))
mac("BcfAct", f5(A_(te[te.active], "plugin_bc_fixed")))
for key, a, b, msk in [("RchOrg", "reachable", "original", None), ("RchOrgAct", "reachable", "original", te.active), ("RchOrgIn", "reachable", "original", ~te.active),
                       ("RchBcf", "reachable", "plugin_bc_fixed", None), ("RchBcfAct", "reachable", "plugin_bc_fixed", te.active), ("OrgBcf", "original", "plugin_bc_fixed", None),
                       ("OrgBcfAct", "original", "plugin_bc_fixed", te.active)]:
    m, lo, hi = pdiff(a, b, msk); mac(key + "M", m_(m)); mac(key + "L", m_(lo)); mac(key + "H", m_(hi))
_mx = np.abs(d.original - d.neural).max(); _e = int(np.floor(np.log10(_mx))) if _mx > 0 else 0
mac("OrgSavedMaxDiff", f"${_mx / 10**_e:.1f}\\times10^{{{_e}}}$" if _mx > 0 else "$0$")
mac("OrgSavedMAEDiff", m_(A_(te, "original") - A_(te, "neural")))
ratio = te[te.active & (te.limit > 1e-9)]
mac("RchAtCapPct", f"{100 * np.mean(np.isclose(ratio.reachable, ratio.limit, rtol=0, atol=1e-7)):.1f}")
print("D1:", {k: MAC[k] for k in ("OrgMAE","RchMAE","OrgAct","RchAct","BcfAct","RchOrgActM","RchBcfActM","OrgSavedMaxDiff","RchAtCapPct")})

# ---------------- D2: radius added to the previous-day rule
s2 = pd.read_csv("data_out/d2_prevday_radius_summary.csv").rename(columns={"diff": "dchg"}); sel = pd.read_csv("data_out/d2_selected_lambda.csv")
SRC = [("Neural forecast", "neural"), ("Corrected plug-in, fixed", "plugin_bc_fixed"), ("Retrospective radius (diagnostic)", "rstar")]
LAMC = ["-1", "-0.5", "0.5", "1", "selected"]
def g(k, src, lam): return s2[(s2.k == k) & (s2.source == src) & (s2.lam.astype(str) == lam)].iloc[0]
LAMLAB = {"-1": "$\\lambda=-1$", "-0.5": "$\\lambda=-0.5$", "0.5": "$\\lambda=+0.5$", "1": "$\\lambda=+1$", "selected": "Selected $\\lambda$"}
rows = [[LAMLAB[l]] + [ci_txt(g(3, src, l).dchg, g(3, src, l).lo, g(3, src, l).hi, 3) for lab, src in SRC] for l in LAMC]
write("tab_prevday", table("tab:prevday", f"Radius added to the previous-day rule: paired change in capture@3 relative to the previous-day rule (capture {g(3,'neural','0').capture:.3f}), with 95\\% intervals, over the 70 PEMS-BAY test weekdays.",
    "lccc", ["Coefficient", "Neural forecast", "Corrected plug-in, fixed", "Retrospective radius"], rows, size="\\small",
    note="Rule: flag the three corridors with the largest $B_{u,t-1}+\\lambda\\bar r_{u,t}$. Negative $\\lambda$ moves corridors with stable recent assessments up the list. The selected $\\lambda$ is chosen on each fold's validation weekdays from $\\{-3,-1,-0.5,0,0.5,1,3\\}$. The retrospective radius uses target-period data and is not an operational forecast.", resize=True))
LAMF = ["-3", "-1", "-0.5", "0", "0.5", "1", "3", "selected"]
rows = []
for kk in (2, 3, 4):
    for lab, src in SRC:
        rows.append([f"$k={kk}$" if src == "neural" else "", lab] + [f"{g(kk, src, l).capture:.3f}" for l in LAMF])
    if kk < 4: rows.append("MID")
write("tabS_prevdayfull", table("tab:prevdayfull", "Radius added to the previous-day rule: capture@$k$ for every coefficient (70 PEMS-BAY test weekdays). $\\lambda=0$ is the previous-day rule.",
    "llrrrrrrrr", ["", "Radius source"] + [f"${l}$" if l != "selected" else "Sel." for l in LAMF], rows, size="\\footnotesize", resize=True))
for key, src in [("Neu", "neural"), ("Bcf", "plugin_bc_fixed"), ("Star", "rstar")]:
    r = g(3, src, "selected"); mac(f"PD{key}Sel", f"{r.capture:.3f}"); mac(f"PD{key}SelM", m_(r.dchg, 3)); mac(f"PD{key}SelL", m_(r.lo, 3)); mac(f"PD{key}SelH", m_(r.hi, 3))
    mac(f"PD{key}Neg", str(int((sel[sel.source == src].lam < 0).sum())))
r = g(3, "neural", "1"); mac("PDNeuPlusOneM", m_(r.dchg, 3)); mac("PDNeuPlusOneL", m_(r.lo, 3)); mac("PDNeuPlusOneH", m_(r.hi, 3))
for kk, w in ((2, "Two"), (4, "Four")):
    r = g(kk, "neural", "selected"); mac(f"PDNeuSel{w}M", m_(r.dchg, 3) + f" [{m_(r.lo, 3)}, {m_(r.hi, 3)}]")
print("D2:", {k: v for k, v in MAC.items() if k.startswith("PD")})

# ---------------- D3: regenerated supplement tables
R = f"{WD}/d3/results_metrla"
if os.path.exists(f"{R}/radius_results.csv"):
    rad = pd.read_csv(f"{R}/radius_results.csv"); dm = pd.read_csv(f"{R}/dm_tests.csv"); rk = pd.read_csv(f"{R}/ranking_results.csv")
    cert = pd.read_csv(f"{R}/certificate.csv"); dg = json.load(open(f"{R}/diagnostics.json"))
    ORDER = [("Plug-in","plug-in"),("Persistence","persistence"),("Moving average (3)","moving-avg(3)"),("EWMA--dispersion","EWMA-d"),("EWMA--innovation","EWMA-innov"),
             ("GARCH(1,1)","GARCH(1,1)"),("Constant ratio","const-ratio"),("Ridge regression","ridge"),("Gradient boosting","grad-boost"),("Zero radius","zero-radius"),("Neural ensemble","neural(ensemble)")]
    pv = lambda p: "$<0.001$" if p < 0.001 else f"{p:.3f}"
    rows = []
    for lab, key in ORDER:
        if key == "neural(ensemble)": rows.append("MID")
        r = rad[rad.method == key].iloc[0]
        rows.append([lab] + [f"{r[c]:.4f}" for c in ("MAE_vs_rdag","RMSE_vs_rdag","MAE_vs_rstar","RMSE_vs_rstar")] + ["--" if key == "neural(ensemble)" else pv(dm[dm.vs == key].p_value.iloc[0])])
    write("tabS_metrla", table("tab:metrla", "METR-LA test errors against the compatible and retrospective targets (15 test days). DM: Diebold--Mariano $p$-value \\cite{dm1995} for daily squared error against $r^\\dagger$, neural ensemble versus the row method.",
        "lccccc", ["Method", "MAE vs $r^\\dagger$", "RMSE vs $r^\\dagger$", "MAE vs $r^\\star$", "RMSE vs $r^\\star$", "DM $p$"], rows, size="\\small"))
    rows = [[lab] + [f"{rk[(rk.method == key) & np.isclose(rk.lambda_, l)].kendall.iloc[0]:.3f}" for l in (1, 3)] for lab, key in ORDER]
    write("tabS_kendall", table("tab:kendall", "METR-LA mean daily Kendall's $\\tau$ between forecast and retrospective rankings (15 test days; descriptive).", "lcc", ["Method", "$\\lambda=1$", "$\\lambda=3$"], rows))
    mac("MLCapAct", f"{100 * dg['cap_active_share_test']:.2f}"); mac("MLCapGap", f"{dg['mean_cap_gap_test']:.4f}")
    c1, c3 = cert[np.isclose(cert.lambda_, 1)].iloc[0], cert[np.isclose(cert.lambda_, 3)].iloc[0]; npairs = int(c1.ordered_pairs) // 2
    mac("MLPairs", str(npairs)); mac("MLCertOne", str(int(c1.certified_pairs))); mac("MLCertThree", str(int(c3.certified_pairs)))
    mac("MLCertOnePct", f"{100 * c1.certified_pairs / npairs:.2f}"); mac("MLCertThreePct", f"{100 * c3.certified_pairs / npairs:.2f}")
    mac("MLCertRev", str(int(c1.certified_violations + c3.certified_violations))); mac("MLCalib", str(int(c1.calib_cells)))
if os.path.exists(f"{WD}/d3/sensitivity.csv"):
    s = pd.read_csv(f"{WD}/d3/sensitivity.csv")
    lab = {"Base (κ=1, (0.9,0.7), m=3)": "Base ($\\kappa=1$, $(0.9,0.7)$, $m=3$)", "κ=0.5": "$\\kappa=0.5$", "κ=2": "$\\kappa=2$",
           "Thresholds (0.85,0.65)": "Thresholds $(0.85,0.65)$", "Thresholds (0.95,0.75)": "Thresholds $(0.95,0.75)$"}
    rows = [[lab.get(r.setting, r.setting)] + [f"{getattr(r, c):.3f}" for c in ("neural","persistence","plug_in","ridge","garch")] + [str(int(r.rank)), f"{r.capture_l0:.3f}", f"{r.capture_prev:.3f}"] for r in s.itertuples()]
    write("tabS_sensitivity", table("tab:sensitivity", "Exploratory sensitivity (19 folds, two seeds). MAE normalized by the mean compatible target; rank of the neural estimator among the five listed methods; burden capture@3.",
        "lrrrrrrrr", ["Setting", "Neural", "Persist.", "Plug-in", "Ridge", "GARCH", "Rank", "Capture ($\\lambda{=}0$)", "Capture (prev.\\ day)"], rows, size="\\small", resize=True))
if os.path.exists(f"{WD}/d3/synthetic_radius_study.csv"):
    sy = pd.read_csv(f"{WD}/d3/synthetic_radius_study.csv")
    piv = sy.pivot_table(index=["scenario", "radius_quality"], columns="lam", values="capture")
    names = {"oracle (tau=0)": "Oracle", "tau=0.5": "$\\tau=0.5$", "tau=1": "$\\tau=1$", "uninformative": "Uninformative"}
    scen = {"volatility-linked downside": "Volatility-linked", "dispersion-independent outcome": "Dispersion-independent"}
    rows = []
    for sc in ("volatility-linked downside", "dispersion-independent outcome"):
        for i, q in enumerate(("oracle (tau=0)", "tau=0.5", "tau=1", "uninformative")):
            rows.append([scen[sc] if i == 0 else "", names[q]] + [f"{v:.3f}".lstrip("0") for v in piv.loc[(sc, q)].to_numpy()])
        if sc.startswith("vol"): rows.append("MID")
    write("tabS_synthetic", table("tab:synthetic", f"Synthetic capture@3 against the risk coefficient $\\lambda$ (200 replications of 130 periods; standard errors at most {sy.se.max():.3f}).",
        "llrrrrrrrr", ["Scenario", "Radius"] + [f"{l:g}" for l in piv.columns], rows, size="\\small"))
    vo = piv.loc[("volatility-linked downside", "oracle (tau=0)")]; mac("SynOracleZero", f"{vo.iloc[0]:.3f}"); mac("SynOracleMax", f"{vo.max():.3f}")
MARK = "% ---- analysis-plan addendum 1 (make_tables_addendum.py)\n"
base = open("tables/results_macros.tex").read().split(MARK)[0]
with open("tables/results_macros.tex", "w") as fh:
    fh.write(base + MARK)
    for k, v in sorted(MAC.items()): fh.write(f"\\providecommand{{\\{k}}}{{{v}}}\n")
print(len(MAC), "addendum macros appended")
