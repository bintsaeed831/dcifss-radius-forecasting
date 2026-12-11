
"""make_tables.py -- writes every results table (tables/*.tex) and every number quoted in the
text (tables/results_macros.tex) from the saved run outputs and the new runs."""
import os, sys, glob, zipfile, numpy as np, pandas as pd
from scipy.stats import spearmanr
WD = os.environ["CS_WORKDIR"]; CODE = f"{WD}/code"; CACHE = f"{WD}/.cache"; sys.path.insert(0, CODE)
import pipe_core as PC, rev_tools as RT
REPO = os.environ.get("DCIFSS_OUTPUTS", "outputs")
OUT = "tables"; os.makedirs(OUT, exist_ok=True)
MAC = {}
def mac(name, val): MAC[name] = val
def f5(x): return f"{x:.5f}"
def s5(x): return f"$+{x:.5f}$" if x > 0 else f"${x:.5f}$".replace("-", "-") if x < 0 else "$0.00000$"
def s3(x): return f"$+{x:.3f}$" if x > 0.0005 else (f"${x:.3f}$" if x < -0.0005 else "$0.000$")
def m_(x, d=5):  # signed number in math mode with proper minus
    s = f"{x:+.{d}f}" if abs(x) >= 0.5 * 10 ** (-d) else f"{0:.{d}f}"
    return "$" + s.replace("-", "-") + "$"
def ci_txt(m, lo, hi, d=5): return f"{m_(m,d)} [{m_(lo,d)}, {m_(hi,d)}]"
def write(name, body): open(f"{OUT}/{name}.tex", "w").write(body + "\n")
def table(label, caption, colspec, header, rows, note=None, size="\\small", resize=False):
    t = ["\\begin{table}[H]", "\\centering", size, f"\\caption{{{caption}}}", f"\\label{{{label}}}"]
    tab = [f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    for r in rows: tab.append("\\midrule" if r == "MID" else " & ".join(r) + " \\\\")
    tab += ["\\bottomrule", "\\end{tabular}"]
    t += (["\\resizebox{\\linewidth}{!}{%"] + tab + ["}"]) if resize else tab
    if note: t += ["\\par\\smallskip", "\\begin{minipage}{0.97\\linewidth}\\footnotesize " + note + "\\end{minipage}"]
    t.append("\\end{table}"); return "\n".join(t)

LAB = dict(neural="Bounded neural MLP", persistence="Persistence", plug_in="Plug-in",
           plugin_bc_fixed="Corrected plug-in, fixed", plugin_bc_val="Corrected plug-in, validated",
           residual_bc="Residual learner", stack="Stacked learner", har="HAR", ridge="Ridge", boosting="Gradient boosting",
           ewma_dispersion="EWMA (dispersion)", ewma_innovation="EWMA (innovation)", garch="GARCH(1,1)",
           always_cap="Always cap (diagnostic)", zero_radius="Zero radius (diagnostic)")
ORDER = ["neural","plugin_bc_fixed","plugin_bc_val","residual_bc","stack","persistence","plug_in","har","ridge","boosting",
         "ewma_dispersion","ewma_innovation","garch","always_cap","zero_radius"]

# ------------------------------------------------------------------ run B accuracy (+ HAR)
cbh = pd.read_csv("data_out/runB_cells_with_har.csv")
te = cbh[cbh.split == "test"].copy(); te["active"] = te.active.astype(bool)
A_ = lambda s_, c, t="y": (s_[c] - s_[t]).abs().mean()
rows = []
for c in ORDER:
    if c == "always_cap": rows.append("MID")
    rows.append([LAB[c], f5(A_(te, c)), f5(A_(te[te.active], c)), f5(A_(te[~te.active], c)), f5(A_(te, c, "rstar"))])
write("tab_radius_errors", table("tab:errors",
    f"PEMS-BAY radius errors over {te.fold.nunique()} rolling-origin folds ({te.t.nunique()} test weekdays, {len(te):,} cells). MAE against the compatible target $r^\\dagger$ (pooled and by cap stratum) and against the retrospective radius $r^\\star$. Lower is better.",
    "lrrrr", ["Method", "Pooled", "Cap-active", "Cap-inactive", "vs $r^\\star$"], rows,
    note="The neural row is the mean of the bounded predictions of five networks (seeds 0--4). Cap strata are assigned after the target period is observed. Always cap and zero radius are diagnostic references."))
for key, c in [("Neu","neural"),("Pers","persistence"),("Plug","plug_in"),("Bcf","plugin_bc_fixed"),("Bcv","plugin_bc_val"),
               ("Res","residual_bc"),("Stack","stack"),("Har","har"),("Boost","boosting")]:
    mac(f"{key}MAE", f5(A_(te, c)))
for key, c in [("Neu","neural"),("Plug","plug_in"),("Stack","stack"),("Bcv","plugin_bc_val")]:
    mac(f"{key}Star", f5(A_(te, c, "rstar")))
mac("NAct", f"{int(te.active.sum()):,}"); mac("NInact", f"{int((~te.active).sum()):,}")
mac("PctAct", f"{100*te.active.mean():.1f}"); mac("NCells", f"{len(te):,}"); mac("NTestDays", str(te.t.nunique()))
mac("NFolds", str(te.fold.nunique()))

st = pd.read_csv("data_out/paired_daily_12comparators_holm.csv").set_index("comparator")
rows = []
for c in ["plugin_bc_fixed","plugin_bc_val","residual_bc","stack","persistence","plug_in","har","ridge","boosting","ewma_dispersion","ewma_innovation","garch"]:
    r = st.loc[c]; hp = r.holm_p
    rows.append([LAB[c], m_(r.mean_diff), f"[{m_(r.lo)}, {m_(r.hi)}]", f"${r.dz:+.2f}$", f"{r.days_neural_better_pct:.0f}", "$<0.001$" if hp < 0.001 else f"{hp:.3f}"])
write("tab_paired", table("tab:paired",
    "Paired daily compatible-target MAE differences, neural minus comparator, over the PEMS-BAY test weekdays. Negative values favor the neural estimator.",
    "lrcrrr", ["Comparator", "Mean diff.", "95\\% interval", "$d_z$", "Neural better (\\% days)", "Holm $p$"], rows,
    note="Intervals: pointwise 95\\% circular-block-bootstrap percentile intervals (20,000 resamples, block length 5, seed 2026). $p$-values: block-bootstrap test of a zero mean, Holm-adjusted over the 12 comparators. $d_z$: mean difference divided by the standard deviation of the daily differences.", resize=True))
for key, c in [("Pers","persistence"),("Plug","plug_in"),("Bcf","plugin_bc_fixed"),("Bcv","plugin_bc_val"),("Res","residual_bc"),
               ("Stack","stack"),("Har","har"),("Boost","boosting")]:
    r = st.loc[c]; mac(f"D{key}M", m_(r.mean_diff)); mac(f"D{key}L", m_(r.lo)); mac(f"D{key}H", m_(r.hi))
mac("HolmHar", "<0.001" if st.loc["har"].holm_p < 0.001 else f"={st.loc['har'].holm_p:.3f}")

sp_ = pd.read_csv("data_out/cap_strata_paired.csv").set_index("method")
rows = [[LAB["neural"], f5(A_(te[te.active], "neural")), "--", f5(A_(te[~te.active], "neural")), "--"]]
for c in sp_.index:
    r = sp_.loc[c]
    rows.append([LAB[c], f5(r.act_mae), ci_txt(r.act_d, r.act_lo, r.act_hi), f5(r.ina_mae), ci_txt(r.ina_d, r.ina_lo, r.ina_hi)])
write("tab_strata", table("tab:strata", "Compatible-target MAE and paired daily differences (neural minus method) by cap stratum, PEMS-BAY.",
    "lrcrc", ["Method", "Cap-active MAE", "Diff. [95\\%]", "Cap-inactive MAE", "Diff. [95\\%]"], rows, size="\\footnotesize",
    note="Differences are equally weighted means of daily stratum MAE differences, so they need not equal differences of the pooled MAEs. Intervals as in Table~\\ref{tab:paired}. Strata are assigned after the target period is observed.", resize=True))
r = sp_.loc["plugin_bc_fixed"]; mac("SBcfActM", m_(r.act_d)); mac("SBcfActL", m_(r.act_lo)); mac("SBcfActH", m_(r.act_hi))
r = sp_.loc["persistence"]; mac("SPersInM", m_(r.ina_d)); mac("SPersInL", m_(r.ina_lo)); mac("SPersInH", m_(r.ina_hi))

# ------------------------------------------------------------------ folds table
z = np.load(f"{CACHE}/spd.npz", allow_pickle=True); days = pd.to_datetime(z["days"]); T = len(days)
mac("NWeekdays", str(T)); mac("NSensors", str(z["SPD"].shape[2]))
tds = np.arange(6, T); dd = lambda i, j: f"{days[tds[i]]:%d %b %Y}--{days[tds[j]]:%d %b %Y}"
rows = []
for k in range(7):
    s = 40 + 10 * k; rows.append([str(k + 1), dd(0, s - 1), dd(s, s + 9), dd(s + 10, s + 19)])
write("tab_folds", table("tab:folds", "Rolling-origin folds of the main PEMS-BAY design (target weekdays).", "llll",
    ["Fold", "Training", "Validation", "Test"], rows, resize=True))

# ------------------------------------------------------------------ run A: decisions, oracle, certificate, theorem, diagnostics
zf = zipfile.ZipFile(f"{REPO}/outputsdecision_run/final_bay_rolling_results_7fold.zip")
rd = lambda n: pd.read_csv(zf.open(f"final_bay_rolling_results_7fold/{n}"))
ds_ = rd("decision_summary.csv")
cap = lambda o, k, p: float(ds_[(ds_.outcome == o) & (ds_.k == k) & (ds_.policy == p)].capture.iloc[0])
pol = [("Random (expectation)", "random"), ("Previous-day outcome rule", "naive_prev_day"), ("Score, $\\lambda=0$", "lambda0"),
       ("Neural, $\\lambda$ selected on validation", "neural_selected"), ("Neural, $\\lambda=1$", "neural_lam1"), ("Neural, $\\lambda=3$", "neural_lam3")]
rows = [[lab] + [f"{cap('burden', k, p):.3f}" for k in (2, 3, 4)] for lab, p in pol]
rows += ["MID"] + [[f"Variability outcome: {lab}"] + [f"{cap('variability', k, p):.3f}" for k in (2, 3, 4)] for lab, p in pol[1:3]]
write("tab_decisions", table("tab:decisions", f"Corridor-alert diagnostic: capture@$k$ over {te.t.nunique()} PEMS-BAY test weekdays (burden outcome unless stated).",
    "lrrr", ["Policy", "$k=2$", "$k=3$", "$k=4$"], rows))
for nm, p in [("CapRand","random"),("CapPrev","naive_prev_day"),("CapZero","lambda0"),("CapSel","neural_selected"),("CapOne","neural_lam1"),("CapThree","neural_lam3")]:
    mac(nm, f"{cap('burden', 3, p):.3f}")
bl = pd.read_csv("data_out/block_length_sensitivity.csv")
r = bl[(bl.key == "cap3") & (bl.block == 5)].iloc[0]; mac("CapThreeDiffM", m_(r["mean"], 3)); mac("CapThreeDiffL", m_(r.lo, 3)); mac("CapThreeDiffH", m_(r.hi, 3))

# oracle diagnostic recomputed from the run-A cells with the pipeline's own decision code (notebook cell 49)
src_ = open(f"{CODE}/bay_rolling_origin_pipeline.py").read()
dsrc = src_[src_.index("# ------------------------------------------------------------------ decisions"):src_.index("def select_lambda")]
nsd = dict(np=np); exec(dsrc, nsd)
ca0 = rd("cells.csv"); SPDo, Ho = z["SPD"], z["H"]
SRC = [("Neural forecast", "neural"), ("Compatible target", "y"), ("Retrospective radius", "rstar"), ("Uncapped dispersion", "unc")]
per = {}
for k in range(7):
    s = 40 + 10 * k; tr_t = tds[:s]; te_t = tds[s + 10:s + 20]
    ref = np.nanpercentile(SPDo[:tr_t[-1] + 1].reshape(-1, SPDo.shape[2]), 85, axis=0)
    Cc = PC.build_C(SPDo, ref, (0.9, 0.7), Ho); burden, _ = PC.build_outcomes(SPDo, ref, Ho)
    F = PC.make_dataset(Cc, 3, 1.0)["F"]; ck = ca0[ca0.fold == k]
    def arr(col):
        A = np.full(Cc.shape[:3], np.nan); A[ck.t.values, ck.j.values, ck.c.values] = ck[col].values; return A
    per.setdefault("base", []).append(np.array([r[0] for r in nsd["policy_days"](arr("neural"), F, burden, te_t, 0, 3)]))
    for lab, col in SRC:
        A = arr(col)
        for lam in (-1, 1, 3):
            per.setdefault((col, lam), []).append(np.array([r[0] for r in nsd["policy_days"](A, F, burden, te_t, lam, 3)]))
base = np.concatenate(per["base"]); rows = []
for lab, col in SRC:
    row = [lab]
    for lam in (-1, 1, 3):
        x = np.concatenate(per[(col, lam)]) - base; lo, hi = RT.ci(x); row.append(ci_txt(x.mean(), lo, hi, 3))
        print("oracle", col, lam, round(x.mean(), 3), round(lo, 3), round(hi, 3))
        if col == "neural" and lam == -1: mac("OracleNegM", m_(x.mean(), 3)); mac("OracleNegL", m_(lo, 3)); mac("OracleNegH", m_(hi, 3))
    rows.append(row)
write("tab_oracle", table("tab:oracle", "Oracle-radius diagnostic: paired change in capture@3 relative to $\\lambda=0$, with the forecast centers held fixed and only the radius source changed.",
    "lccc", ["Radius source", "$\\lambda=-1$", "$\\lambda=1$", "$\\lambda=3$"], rows, size="\\footnotesize",
    note="Pointwise 95\\% circular-block-bootstrap intervals (20,000 resamples, block length 5, seed 2026). All sources other than the neural forecast use target-period data and are not operational forecasts.", resize=True))

cert = rd("certificate.csv").set_index("lam")
mac("CertPairs", f"{int(cert.loc[0.0].pairs):,}"); mac("CertZero", str(int(cert.loc[0.0].certified)))
mac("CertZeroPct", f"{100*cert.loc[0.0].certified/cert.loc[0.0].pairs:.2f}"); mac("CertZeroRev", str(int(cert.loc[0.0].reversals_certified)))
mac("CertOne", str(int(cert.loc[1.0].certified))); mac("CertOneRev", str(int(cert.loc[1.0].reversals_certified)))
mac("RevZeroPct", f"{100*cert.loc[0.0].reversals_all/cert.loc[0.0].pairs:.1f}")

# Theorem score-error bound with realized errors (notebook cell 51 logic)
ca = rd("cells.csv"); SPD, H = z["SPD"], z["H"]; ratios = {1.0: [], 3.0: []}; held = {1.0: [], 3.0: []}
for k in range(7):
    s = 40 + 10 * k; tr_t = tds[:s]; te_t = tds[s + 10:s + 20]
    ref = np.nanpercentile(SPD[:tr_t[-1] + 1].reshape(-1, SPD.shape[2]), 85, axis=0)
    Cc = PC.build_C(SPD, ref, (0.9, 0.7), H); dsx = PC.make_dataset(Cc, 3, 1.0); F, R = dsx["F"], dsx["R"]
    ck = ca[ca.fold == k]; Pn = np.full(Cc.shape[:3], np.nan); Pn[ck.t.values, ck.j.values, ck.c.values] = ck.neural.values
    for lam in (1.0, 3.0):
        for t in te_t:
            ec = np.linalg.norm(Cc[t] - F[t], axis=-1); tc = ck[ck.t == t]
            er = np.full(ec.shape, np.nan); er[tc.j.values, tc.c.values] = (tc.neural - tc.y).abs().values
            Sf = (F[t, ..., 0] - F[t, ..., 1]).mean(-1) - lam * Pn[t].mean(-1)
            Ss = (Cc[t, ..., 0] - Cc[t, ..., 1]).mean(-1) - lam * R[t].mean(-1)
            B = ((np.sqrt(2) + lam) * ec + lam * er).mean(-1); a = np.abs(Sf - Ss)
            held[lam] += list(a <= B + 1e-9); ratios[lam] += list(B[a > 1e-9] / a[a > 1e-9])
mac("ThmCases", str(len(held[1.0]))); mac("ThmHeldOne", str(int(np.sum(held[1.0]))))
mac("ThmMedOne", f"{np.median(ratios[1.0]):.2f}"); mac("ThmMedThree", f"{np.median(ratios[3.0]):.2f}")
print("theorem bound held:", int(np.sum(held[1.0])), "/", len(held[1.0]), "and", int(np.sum(held[3.0])), "/", len(held[3.0]))

# diagnostics (run A)
teA = ca[(ca.split == "test") & (ca.limit > 1e-9)].copy(); teA["active"] = teA.active.astype(bool)
rows = []
for c in ["neural", "persistence", "plug_in", "garch", "boosting"]:
    r = []
    for sub in (teA, teA[~teA.active]): r.append(spearmanr(sub[c], sub.unc).correlation)
    for sub in (teA, teA[~teA.active]): r.append(spearmanr(sub[c], sub.ec).correlation)
    for sub in (teA, teA[~teA.active]): r.append(spearmanr(sub[c] / sub.limit, sub.ec).correlation)
    rows.append([LAB[c]] + [m_(v, 3) for v in r])
    if c == "neural": mac("RhoDisp", f"{r[0]:.2f}"); mac("RhoDispIn", f"{r[1]:.2f}"); mac("RhoErr", f"{r[2]:.2f}"); mac("RhoErrIn", f"{r[3]:.2f}")
write("tabS_validity", table("tab:validity", "Spearman correlations of radius forecasts with the realized uncapped dispersion and with the realized center-forecast error (decision run, test cells with a positive cap).",
    "lrrrrrr", ["Method", "Disp.\\ (all)", "Disp.\\ (inactive)", "Center err.\\ (all)", "Center err.\\ (inactive)", "Ratio (all)", "Ratio (inactive)"], rows, size="\\footnotesize",
    note=f"$n={len(teA):,}$ cells, of which {int((~teA.active).sum()):,} cap-inactive. ``Ratio'' is the forecast divided by the forecast cap. Descriptive.", resize=True))
cacc = rd("center_accuracy.csv").set_index(cacc_idx := rd("center_accuracy.csv").columns[0])
rows = [[n_, f"{cacc.loc[k_, 'MAE']:.4f}", f"{cacc.loc[k_, 'RMSE']:.4f}"] for n_, k_ in [("Weighted 3-day (used)", "weighted_3day (used)"), ("Equal-mean 3-day", "equal_mean_3day"), ("Last value", "last_value")]]
write("tabS_center", table("tab:center", "Center-forecast accuracy on the test weekdays (Euclidean error in the membership--non-membership plane).", "lrr", ["Forecaster", "MAE", "RMSE"], rows))
dec = rd("neural_decile_table.csv")
rows = [[str(int(r.decile) + 1), f"{r.pred_ratio:.3f}", f"{r.mean_center_err:.4f}", f"{r.mean_realized_dispersion:.4f}"] for r in dec.itertuples()]
write("tabS_decile", table("tab:decile", "Neural forecast divided by the forecast cap, by decile, with the mean realized center-forecast error and dispersion.", "rrrr",
    ["Decile", "Ratio", "Center error", "Realized dispersion"], rows))
lk = rd("dispersion_burden_link.csv").set_index("outcome").loc["burden"]
mac("LinkCoef", m_(lk.coef_D_prev, 3)); mac("LinkCoefL", m_(lk.coef_D_prev_lo, 3)); mac("LinkCoefH", m_(lk.coef_D_prev_hi, 3)); mac("LinkDays", str(int(lk.n_days)))

# ------------------------------------------------------------------ supplement: block length, settings, HAR coefficients
rows = []
for key in bl.key.unique():
    for _, r in bl[bl.key == key].iterrows():
        d = 3 if key.startswith("cap") else 5
        rows.append([r.label if r.block == 3 else "", str(int(r.block)), m_(r["mean"], d), f"[{m_(r.lo, d)}, {m_(r.hi, d)}]", f"{r.width:.{d}f}"])
write("tabS_blocklen", table("tab:blocklen", "Sensitivity of paired daily comparisons to the bootstrap block length. MAE rows: neural minus comparator (main accuracy run). Capture rows: penalized minus radius-free policy (decision run).",
    "lrrcr", ["Comparison", "Block", "Mean diff.", "95\\% interval", "Width"], rows, size="\\footnotesize"))
selt = pd.read_csv("data_out/runB_selected_settings.csv")
if os.path.exists("data_out/runB_boosting_match.csv"):
    bm = pd.read_csv("data_out/runB_boosting_match.csv"); selt = selt.drop(columns=["boost_depth","boost_lr"]).merge(bm, on="fold")
rows = [[str(r.fold), f"{r.huber:g}", f"{r.huber_res:g}", f"{r.zeta_hat:g}", f"{r.ridge_alpha:g}", f"({int(r.boost_depth)}, {r.boost_lr:g})", f"{r.ewma_d:g}", f"{r.ewma_i:g}", f"({r.garch_a:g}, {r.garch_b:g})"] for r in selt.itertuples()]
write("tabS_settings", table("tab:settings", "Settings selected on validation data in each fold of the main PEMS-BAY run.", "rrrrrcrrc",
    ["Fold", "Huber $\\delta$", "Residual $\\delta$", "$\\hat\\zeta$", "Ridge $\\alpha$", "Boosting (depth, rate)", "EWMA-$d$ $\\rho$", "EWMA-$\\Delta c$ $\\rho$", "GARCH $(a,b)$"], rows, size="\\footnotesize",
    note="Fixed in all folds: hidden widths 32 and 16, ReLU, look-back 3, AdamW (learning rate $10^{-3}$, weight decay $10^{-4}$), batch size 64, gradient clipping 1, at most 100 epochs, early stopping on validation MAE with patience 10, seeds 0--4, 100 boosting trees. Grids: Huber $\\delta\\in\\{0.0005,0.001,0.002,0.005,0.01,0.02,0.05\\}$; ridge $\\alpha\\in\\{0.01,0.1,1,10,100,1000\\}$; boosting depth $\\{1,2,3\\}$ and rate $\\{0.03,0.1\\}$; $\\hat\\zeta\\in\\{0,0.05,\\dots,0.30,0.40,0.50,1.0\\}$.", resize=True))
hc = pd.read_csv("data_out/har_coefficients_runB.csv")
rows = [[str(r.fold)] + [m_(v, 4) for v in (r.b0, r.b1, r.b5, r.b10)] for r in hc.itertuples()]
write("tabS_har", table("tab:har", "HAR coefficients fitted on the training weekdays of each fold (main PEMS-BAY run).", "rrrrr",
    ["Fold", "$b_0$", "$b_1$", "$b_5$", "$b_{10}$"], rows))

# ------------------------------------------------------------------ matched window sweep
files = sorted(glob.glob(f"{WD}/sweep/m*_fold*.csv"))
print("sweep files:", len(files))
if len(files) == 57:
    sw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    sw.to_csv("data_out/window_sweep_cells.csv", index=False)
    WCOMP = ["persistence", "plug_in", "plugin_bc_fixed", "plugin_bc_val", "residual_bc", "stack", "har"]
    word = {3: "three", 4: "four", 5: "five"}; summ = []; full_rows = []
    for m in (3, 4, 5):
        cm = sw[sw.m == m]; tm = cm[cm.split == "test"]
        assert tm.t.nunique() == 95 and tm.fold.nunique() == 19
        daily = RT.daily_table(cm.drop(columns=[c for c in cm.columns if c.startswith("info_")] + ["m"]))
        stw = RT.stats_table(daily, comparators=WCOMP).set_index("comparator"); stw["m"] = m; summ.append(stw.reset_index())
        for c in WCOMP:
            r = stw.loc[c]; ab = {"persistence":"P","plugin_bc_fixed":"B","plugin_bc_val":"V","har":"H","stack":"S","plug_in":"Q","residual_bc":"R"}[c]
            mac(f"WN{ab}{word[m]}M", m_(r.mean_diff)); mac(f"WN{ab}{word[m]}L", m_(r.lo)); mac(f"WN{ab}{word[m]}H", m_(r.hi))
            mac(f"WN{ab}{word[m]}Holm", "<0.001" if r.holm_p < 0.001 else f"={r.holm_p:.3f}")
        x = (daily.persistence - daily.plugin_bc_fixed).to_numpy(); lo, hi = RT.ci(x)
        mac(f"WPB{word[m]}M", m_(x.mean())); mac(f"WPB{word[m]}L", m_(lo)); mac(f"WPB{word[m]}H", m_(hi))
        for c in ["neural"] + WCOMP + ["ridge", "boosting", "ewma_dispersion", "ewma_innovation", "garch"]:
            full_rows.append(dict(m=m, method=c, mae=A_(tm, c), act=A_(tm[tm.active.astype(bool)], c), ina=A_(tm[~tm.active.astype(bool)], c), star=A_(tm, c, "rstar")))
    summ = pd.concat(summ); summ.to_csv("data_out/window_sweep_paired.csv", index=False)
    full = pd.DataFrame(full_rows); full.to_csv("data_out/window_sweep_mae.csv", index=False)
    mac("WFolds", "19"); mac("WDays", "95")
    rows = []
    for c in WCOMP:
        row = [LAB[c]]
        for m in (3, 4, 5):
            r = summ[(summ.m == m) & (summ.comparator == c)].iloc[0]
            row.append(ci_txt(r.mean_diff, r.lo, r.hi) + ("$^{*}$" if r.holm_p < 0.05 else ""))
        rows.append(row)
    rows.append("MID"); rows.append(["Neural MAE"] + [f5(full[(full.m == m) & (full.method == "neural")].mae.iloc[0]) for m in (3, 4, 5)])
    write("tab_window", table("tab:window", "Matched window sweep on PEMS-BAY (19 folds, 95 test weekdays shared by all windows): paired daily compatible-target MAE differences, neural minus comparator, with 95\\% intervals.",
        "lccc", ["Comparator", "$m=3$", "$m=4$", "$m=5$"], rows, size="\\footnotesize",
        note="$^{*}$: Holm-adjusted $p<0.05$ within the window (7 comparators). Negative values favor the neural estimator. Each window defines its own target, so values are compared within a column.", resize=True))
    rows = []
    for c in ["neural"] + WCOMP + ["ridge", "boosting", "ewma_dispersion", "ewma_innovation", "garch"]:
        row = [LAB[c]]
        for m in (3, 4, 5):
            r = full[(full.m == m) & (full.method == c)].iloc[0]; row += [f5(r.mae), f5(r.star)]
        rows.append(row)
    write("tabS_window_full", table("tab:windowfull", "Matched window sweep: MAE against the compatible target $r^\\dagger$ and the retrospective radius $r^\\star$ for every method (19 folds, 95 test weekdays).",
        "lrrrrrr", ["Method", "$r^\\dagger$, $m=3$", "$r^\\star$, $m=3$", "$r^\\dagger$, $m=4$", "$r^\\star$, $m=4$", "$r^\\dagger$, $m=5$", "$r^\\star$, $m=5$"], rows, size="\\footnotesize", resize=True))
    print(summ[["m","comparator","mean_diff","lo","hi","holm_p"]].round(5).to_string(index=False))
    print(full.pivot(index="method", columns="m", values="mae").round(5).to_string())
with open(f"{OUT}/results_macros.tex", "w") as fh:
    fh.write("% generated by make_tables.py -- do not edit by hand\n")
    for k_, v in sorted(MAC.items()): fh.write(f"\\providecommand{{\\{k_}}}{{{v}}}\n")
print(len(MAC), "macros written")
