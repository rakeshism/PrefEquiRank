"""Tables (CSV and LaTeX) and figures of the PrefEquiRank paper, computed from the saved runs."""
import os, glob, numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats
from prefequirank import TRAD, PE, PEA, PEQ, LM, ORDER, GAMMAS, CRIT, SENS
RES, TAB, FIG = "results", "tables", "figures"
SET3 = [("qws_main", "QWS non-linear"), ("qws_interacting", "QWS interacting"), ("ws_main", "WS-DREAM non-linear")]
LIN = [("qws_linear", "QWS linear"), ("ws_linear", "WS-DREAM linear")]
MI = lambda s: s.replace("-", "$-$")
f3 = lambda x: MI(f"{x:+.3f}")
SHORT = {PEA: "PrefEquiRank-A", PEQ: "PrefEquiRank-Q", PE: "PrefEquiRank-N"}
MAIN, REST = PEA, [PE, PEQ, LM]          # recommended model; other models trained on the same labels
sh = lambda m: SHORT.get(m, m)
def runs(cond, folder="runs"):
    P = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{RES}/{folder}/{cond}_seed*.csv.gz"))]); return P.groupby(["seed", "method"])[["ndcg5", "kendall", "top1", "regret"]].mean()
ci = lambda x: stats.t.ppf(.975, len(x) - 1) * np.std(x, ddof=1) / len(x) ** .5
def holm(p): p = np.asarray(p, float); o = np.argsort(p); a = np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p)))); r = np.empty_like(a); r[o] = np.minimum(a, 1); return r
def wx(e): return stats.wilcoxon(e).pvalue if np.any(e) else 1.
def tex(name, cols, head, rows, sub=None):
    os.makedirs(TAB, exist_ok=True); b = [r"\begin{tabular}{" + cols + "}", r"\toprule", " & ".join(head) + r" \\"] + (sub or []) + [r"\midrule"] + [r if r.startswith("\\midrule") else r + r" \\" for r in rows] + [r"\bottomrule", r"\end{tabular}"]
    open(f"{TAB}/{name}.tex", "w").write("\n".join(b) + "\n")
def save(df, name): os.makedirs(TAB, exist_ok=True); df.to_csv(f"{TAB}/{name}.csv", index=False); return df

def pairwise(P, ref, others):
    r = [];
    for m in others: e = (P[ref] - P[m]).to_numpy(); r.append(dict(versus=m, diff=e.mean(), lo=e.mean() - ci(e), hi=e.mean() + ci(e), gain_pct=100 * e.mean() / P[m].mean(), wins=int((e > 0).sum()), p=wx(e)))
    r = pd.DataFrame(r); r["p_holm"] = holm(r.p); return r

def oracle(): return pd.concat([pd.read_csv(f) for f in glob.glob(f"{RES}/revision/oracle_seed*.csv")]).query("seed < 10")
def rev(pat): return pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{RES}/revision/{pat}"))])

def confirm_table():
    """Ten new seeds (20-29), run after PrefEquiRank-A had been chosen."""
    rows, tr = [], []; N = {k: runs(k, "confirm").ndcg5.unstack()[ORDER] for k, _ in SET3}; W = {k: pairwise(N[k], MAIN, TRAD) for k in N}; L = {k: pairwise(N[k], MAIN, REST) for k in N}
    for i, m in enumerate(TRAD): tr.append(m + " & " + " & ".join(f"{f3(W[k]['diff'][i])} ({W[k].wins[i]}){'*' if W[k].p_holm[i] < .05 else ''}" for k in N))
    tr.append("\\midrule")
    for i, m in enumerate(REST): tr.append(sh(m) + " & " + " & ".join(f"{f3(L[k]['diff'][i])} ({L[k].wins[i]}){'*' if L[k].p_holm[i] < .05 else ''}" for k in N))
    tex("confirm", "lccc", ["PrefEquiRank-A against"] + [l for _, l in SET3], tr); return save(pd.concat([pd.concat([W[k], L[k]]).assign(setting=k, mean_A=N[k][MAIN].mean()) for k in N]), "confirm")

def sampler_table():
    S = rev("*_sampler.csv"); G = S.groupby(["data", "variant"], sort=False)[["mae", "ndcg_A", "ndcg_SAW", "tau", "same_top"]].mean(); lab = {"as used in the study": "As used in the study ($M=200$)", "M=200": "$M=200$, burn-in 300, thinning 20", "M=500": "$M=500$", "M=1000": "$M=1{,}000$", "burn-in 0": "No burn-in", "burn-in 1000": "Burn-in 1,000", "thinning 1": "Thinning 1", "thinning 100": "Thinning 100", "start near a vertex": "Start near a corner", "start near a vertex, burn-in 0": "Start near a corner, no burn-in", "start exactly at a vertex": "Start exactly at a corner", "second reference": "Second reference chain"}
    tr = []
    for v, l in lab.items():
        if v in ("M=200", "M=500", "burn-in 0", "second reference"): tr.append("\\midrule")
        tr.append(l + " & " + " & ".join(f"{g.mae:.4f} & {g.ndcg_A:.3f} & {g.ndcg_SAW:.3f} & {g.tau:.3f}" for g in (G.loc[(d, v)] for d in ("qws", "ws"))))
    tex("sampler", "lcccccccc", ["Sampler", r"\multicolumn{4}{c}{QWS}", r"\multicolumn{4}{c}{WS-DREAM}"], tr, [r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}", r" & Error & Pref.-A & SAW & $\tau$ & Error & Pref.-A & SAW & $\tau$ \\"]); return save(G.reset_index(), "sampler")

def dist_table():
    S = rev("*_dist.csv"); tr, rows = [], []
    for v, l in (("as in the study", "Uniform (main study)"), ("balanced", "Balanced"), ("sparse", "Sparse"), ("extreme", "Extreme")):
        c = [l]
        for d in ("qws", "ws"): g = S[(S.data == d) & (S.true_weights == v)]; e = (g[MAIN] - g["SMAA-2"]).to_numpy(); c.append(f"{g[MAIN].mean():.3f} & {g['SMAA-2'].mean():.3f} & {f3(e.mean())} ({(e > 0).sum()})"); rows.append(dict(data=d, true_weights=v, distance=g.distance.mean(), A=g[MAIN].mean(), N=g[PE].mean(), SMAA2=g["SMAA-2"].mean(), SAW=g.SAW.mean(), BWM=g.BWM.mean(), diff=e.mean(), wins=int((e > 0).sum()), p=wx(e)))
        tr.append(" & ".join(c))
    tex("dist", "lcccccc", ["True weights", r"\multicolumn{3}{c}{QWS}", r"\multicolumn{3}{c}{WS-DREAM}"], tr, [r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}", r" & Pref.-A & SMAA-2 & Gain (won) & Pref.-A & SMAA-2 & Gain (won) \\"]); return save(pd.DataFrame(rows), "true_weights")

def neural_table():
    S = pd.concat([pd.read_csv(f) for t in ("main", "interacting") for f in sorted(glob.glob(f"{RES}/revision/neural_{t}_seed?.csv"))]); G = S.groupby("setting", sort=False).mean(); a, b = G.loc["qws_main"], G.loc["qws_interacting"]
    tr = [f"{l} & {a[k]:.3f} & {b[k]:.3f}" if k else l for l, k in (("Full neural scorer", "full"), ("Another user's centroid in the network", "other_network"), ("Another user's centroid in the prior", "other_prior"), ("Another list as context", "other_context"), ("Retrained without preference input and context", "N_no_pref_no_context"), ("Prior alone (weighted sum)", "prior_only"), ("Network correction alone", "network_only"))]
    tr += ["\\midrule"] + [f"{l} & {a[k]:.3f} & {b[k]:.3f}" for l, k in (("Correction: value functions common to all", "R2_common"), ("Total score: common and weighted functions", "R2_total_both"))]
    tex("neural", "p{0.60\\columnwidth}cc", ["", "Non-linear", "Interacting"], tr); save(rev("neural_*_sla.csv").groupby(["setting", "model", "rule"]).mean(numeric_only=True).reset_index(), "sla"); return save(G.reset_index(), "neural")

def main_tables():
    M = {k: runs(k) for k, _ in SET3 + LIN}; N5 = {k: v.ndcg5.unstack()[ORDER] for k, v in M.items()}
    T = pd.DataFrame({k: N5[k].mean() for k in N5}); S = pd.DataFrame({k: N5[k].std() for k in N5}); cell = lambda m, k: f"{T.loc[m, k]:.3f} $\\pm$ {S.loc[m, k]:.3f}"
    OR = oracle(); O = lambda c, k: f"{OR[OR.setting == k][c].mean():.3f} $\\pm$ {OR[OR.setting == k][c].std():.3f}"; H = lambda t: r"\multicolumn{4}{@{}l}{\emph{" + t + "}}"
    line = lambda m: " & ".join([("\\textbf{%s}" if m == MAIN else "%s") % sh(m)] + [("\\textbf{%s}" if m == MAIN else "%s") % cell(m, k) for k, _ in SET3])
    tex("main", "lccc", ["Method"] + [l for _, l in SET3], [H("Preference-driven (no training labels)")] + [line(m) for m in TRAD] + ["\\midrule", H("Supervised (trained on utility labels)")] + [line(m) for m in (LM, PEQ, PE, PEA)] + ["\\midrule", H("Oracle references (not usable in practice)")] + ["True value functions, stated preferences & " + " & ".join(O("oracle_values", k) for k, _ in SET3), "True utility, true weights & 1.000 & 1.000 & 1.000"])
    save(T.reset_index(names="method"), "ndcg5_mean"); save(S.reset_index(names="method"), "ndcg5_sd")
    for q in ("kendall", "top1", "regret"): save(pd.DataFrame({k: M[k][q].unstack()[ORDER].mean() for k in M}).reset_index(names="method"), q)
    W = pd.concat([pairwise(N5[k], MAIN, TRAD).assign(setting=k) for k in N5]); L = pd.concat([pairwise(N5[k], MAIN, REST).assign(setting=k) for k in N5]); save(W, "tests_established"); save(L, "tests_learned")
    fr = [dict(setting=k, chi2=(c := stats.friedmanchisquare(*N5[k].to_numpy().T)).statistic, p=c.pvalue) for k in N5]; save(pd.DataFrame(fr), "friedman")
    star = lambda p: "*" if p < .05 else ""
    PAR = {PEA: "54 / 36", PE: "5,554 / 5,170", PEQ: "5,554 / 5,170", LM: "tree ensemble"}; rows = [f"{sh(MAIN)} & {PAR[MAIN]} & " + " & ".join(f"{T.loc[MAIN, k]:.3f}" for k, _ in SET3)]
    for m in REST: rows.append(sh(m) + f" & {PAR[m]} & " + " & ".join(f"{T.loc[m, k]:.3f} ({f3(-L[(L.setting == k) & (L.versus == m)]['diff'].item())}){star(L[(L.setting == k) & (L.versus == m)].p_holm.item())}" for k, _ in SET3))
    tex("learned", "lcccc", ["Model", "Parameters"] + [l for _, l in SET3], rows)
    rows = []
    for m in ORDER:
        c = [sh(m)]
        for k, _ in LIN:
            c.append(cell(m, k)); A = pd.concat([W, L]); a = A[(A.setting == k) & (A.versus == m)]; c.append("--" if m == MAIN else f"{f3(a['diff'].item())} ({a.wins.item()}){star(a.p_holm.item())}")
        rows.append(" & ".join(c))
    tex("linear", "lcccc", ["Method", "QWS", "Difference (won)", "WS-DREAM", "Difference (won)"], rows)
    return N5, T, W, L

def boot_table(B=10_000):
    rows = []; rng = np.random.default_rng(7)
    for k, lab in SET3:
        A = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{RES}/bootstrap/{k}_seed*.csv"))]); A = A[A.rep >= 0]; cols = [c for c in A if c not in ("seed", "rep")]; X = np.stack([g[cols].to_numpy() for _, g in A.groupby("seed")]); S, R = X.shape[:2]
        M = pd.DataFrame(X[rng.integers(0, S, (B, S)), rng.integers(0, R, (B, S))].mean(1), columns=cols)
        for m in TRAD + [PE, PEQ]: d = M[MAIN] - M[m]; rows.append(dict(setting=k, versus=m, gain=d.mean(), lo95=d.quantile(.025), hi95=d.quantile(.975), lo_bonf=d.quantile(.05 / 14), hi_bonf=d.quantile(1 - .05 / 14)))
    return save(pd.DataFrame(rows), "bootstrap")

def tests_table(W, BT):
    rows = []
    for m in TRAD:
        c = [m]
        for k, _ in SET3: w, b = W[(W.setting == k) & (W.versus == m)], BT[(BT.setting == k) & (BT.versus == m)]; c += [f"{w['diff'].item():+.3f} ({w.wins.item()})", f"[{b.lo_bonf.item():.3f}, {b.hi_bonf.item():.3f}]"]
        rows.append(" & ".join(c))
    tex("tests", "lcccccc", ["Against", r"\multicolumn{2}{c}{QWS non-linear}", r"\multicolumn{2}{c}{QWS interacting}", r"\multicolumn{2}{c}{WS-DREAM non-linear}"], rows, [r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}", r" & Gain (won) & 99.3\% interval & Gain (won) & 99.3\% interval & Gain (won) & 99.3\% interval \\"])

def pooled_ranks(N5):
    out, tr = [], []
    for lab, ks in (("Without linear settings", ["qws_main", "qws_interacting", "ws_main"]), ("Main pooling", ["qws_main", "qws_interacting", "qws_linear", "ws_main"]), ("All five settings", list(N5))):
        B = pd.concat([N5[k] for k in ks]); K, n = len(ORDER), len(B); r = B.rank(axis=1, ascending=False).mean(); cd = stats.studentized_range.ppf(.95, K, np.inf) / 2 ** .5 * (K * (K + 1) / (6 * n)) ** .5; c = stats.friedmanchisquare(*B.to_numpy().T)
        out.append(dict(pooling=lab, runs=n, cd=cd, chi2=c.statistic, p=c.pvalue, **r)); tr.append(f"{lab} & {n} & {cd:.2f} & {r[MAIN]:.2f} & " + " & ".join(f"{r[m]:.2f}{'*' if r[m] - r[MAIN] > cd else ''}" for m in ("SMAA-2", "SAW", "BWM", "Fuzzy TOPSIS")))
    tex("ranks", "lrrrrrrr", ["Settings", "Runs", "CD", sh(MAIN), "SMAA-2", "SAW", "BWM", "F-TOPSIS"], tr); return save(pd.DataFrame(out), "pooled_ranks")

def sensitivity_table():
    rows, tr, lab = [], [], {"curvature": "Curvature $t$", "statements": "Statements per user", "list_size": "Services in the list"}; last = None
    for w, v in SENS:
        P = runs(f"{w}_{v}" if (w, v) != ("list_size", 20) else "curvature_1", "sensitivity").ndcg5.unstack(); b = P[TRAD].mean().idxmax(); e = (P[MAIN] - P[b]).to_numpy(); rows.append(dict(factor=w, value=v, best=b, gain=e.mean(), lo=e.mean() - ci(e), hi=e.mean() + ci(e), wins=int((e > 0).sum())))
        if last and last != w: tr.append(r"\midrule")
        tr.append(f"{lab[w] if w != last else ''} & {v}{' (linear)' if (w, v) == ('curvature', 0) else ''} & {f3(e.mean())} & [{MI(f'{e.mean() - ci(e):.3f}')}, {MI(f'{e.mean() + ci(e):.3f}')}] & {(e > 0).sum()}"); last = w
    tex("sensitivity", "lcccc", ["Factor", "Value", "Gain", "95\\% interval", "Won"], tr); return save(pd.DataFrame(rows), "sensitivity")

def mismatch_table():
    rows, tr = [], []; names = {"as assumed": "As assumed in training", "individual, sigma 0.25": "Individual exponents, $\\sigma=0.25$", "individual, sigma 0.5": "Individual exponents, $\\sigma=0.5$", "individual, sigma 1": "Individual exponents, $\\sigma=1$", "individual curvature": "Individual curvature, $t\\sim U(0,1)$", "all linear": "All users linear", "opposite curvature": "Opposite curvature, $1/\\gamma$"}; D = {}
    for p in ("qws", "ws"):
        M = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{RES}/mismatch/{p}_seed*.csv"))]); r = []
        for c, g in M.groupby("condition", sort=False): e = (g[MAIN] - g["SMAA-2"]).to_numpy(); r.append(dict(data=p, condition=c, PE=g[MAIN].mean(), PEN=g[PE].mean(), SMAA=g["SMAA-2"].mean(), BWM=g["BWM"].mean(), diff=e.mean(), wins=int((e > 0).sum()), p=wx(e)))
        r = pd.DataFrame(r); r["p_holm"] = holm(r.p); D[p] = r; rows.append(r)
    for i, (c, n) in enumerate(names.items()): tr.append(n + " & " + " & ".join(f"{D[p].PE[i]:.3f} & {D[p].SMAA[i]:.3f} & {f3(D[p]['diff'][i])} ({D[p].wins[i]}){'*' if D[p].p_holm[i] < .05 else ''}" for p in ("qws", "ws")))
    tex("mismatch", "lcccccc", ["Test users", r"\multicolumn{3}{c}{QWS}", r"\multicolumn{3}{c}{WS-DREAM}"], tr, [r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}", r" & PrefEquiRank-A & SMAA-2 & Difference (won) & PrefEquiRank-A & SMAA-2 & Difference (won) \\"]); return save(pd.concat(rows), "mismatch")

def ablation_tables():
    g = lambda s: pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{RES}/ablation/seed*_{s}.csv"))]); A = g("abl"); P = A.pivot(index="seed", columns="variant", values="ndcg5"); o = list(A.variant.unique()); rows, tr = [], []
    for v in o: e = (P[v] - P["Full model"]).to_numpy(); rows.append(dict(variant=v, ndcg5=P[v].mean(), diff=e.mean(), lo=e.mean() - ci(e), hi=e.mean() + ci(e), p=wx(e), lists_changed=A[A.variant == v].lists_changed_by_order.mean())); tr.append(f"{v} & {P[v].mean():.3f} & " + ("-- & --" if v == "Full model" else f"{f3(e.mean())} & [{MI(f'{e.mean() - ci(e):.3f}')}, {MI(f'{e.mean() + ci(e):.3f}')}]"))
    tex("ablation", "p{0.46\\columnwidth}ccc", ["Variant", "NDCG@5", "Change", "95\\% interval"], tr); return save(pd.DataFrame(rows), "ablation"), save(g("pers"), "personalisation"), save(g("rob").groupby("method")[["tau", "regret"]].mean().reset_index(), "robustness"), g("value")

def ws_table():
    rows, tr = [], []
    for c, u, k in (("first28", "First 28 (pilot)", "Shared"), ("sub28", "28 random", "Shared"), ("all_shared", "All 339", "Shared"), ("strict113", "113 random", "Separated"), ("strict226", "226 random", "Separated"), ("main", "All 339 (main study)", "Separated")):
        P = runs("ws_" + c).ndcg5.unstack(); b = P[TRAD].mean().idxmax(); e = (P[MAIN] - P[b]).to_numpy(); w = pairwise(P, MAIN, TRAD); a = int((P[MAIN] > P[TRAD].max(axis=1)).sum()); rows.append(dict(users=u, criteria=k, PE=P[MAIN].mean(), sd=P[MAIN].std(), best=b, best_ndcg=P[b].mean(), gain=e.mean(), lo=e.mean() - ci(e), hi=e.mean() + ci(e), beats_all=a, worst_p=w.p_holm.max()))
        tr.append(f"{u} & {k} & {P[MAIN].mean():.3f} & {P[b].mean():.3f} ({b}) & {f3(e.mean())} & [{e.mean() - ci(e):.3f}, {e.mean() + ci(e):.3f}] & {a}")
    tex("ws_users", "llccccc", ["Users", "Criteria", sh(MAIN), "Best preference-driven", "Gain", "95\\% interval", "Better than all seven"], tr); return save(pd.DataFrame(rows), "ws_users")

def quantum_table(N5):
    r = []
    for k, l in SET3: e = (N5[k][PEQ] - N5[k][PE]).to_numpy(); r.append(dict(comparison="4 qubits vs. bottleneck layer", setting=l, diff=e.mean(), lo=e.mean() - ci(e), hi=e.mean() + ci(e), p=wx(e)))
    r = pd.concat([pd.DataFrame(r), pd.read_csv(f"{RES}/quantum_further.csv")]); tex("quantum", "llccc", ["Comparison", "Setting", "Difference", "95\\% interval", "$p$"], [f"{a.comparison} & {a.setting} & {MI(f'{a.diff:+.4f}')} & [{MI(f'{a.lo:.4f}')}, {MI(f'{a.hi:.4f}')}] & {a.p:.2f}" if a.p >= .05 else f"{a.comparison} & {a.setting} & {MI(f'{a.diff:+.4f}')} & [{MI(f'{a.lo:.4f}')}, {MI(f'{a.hi:.4f}')}] & {a.p:.3f}" for a in r.itertuples()]); return save(r, "quantum")

STY = {"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight", "savefig.dpi": 300, "legend.frameon": False, "axes.axisbelow": True, "pdf.fonttype": 42, "font.family": "DejaVu Sans"}
C = {MAIN: "#1F5FBF", "t": "#8A6A1F", "l": "#6B6B6B"}
def out(fig, n): os.makedirs(FIG, exist_ok=True); fig.savefig(f"{FIG}/{n}.pdf"); fig.savefig(f"{FIG}/{n}.png"); return fig
def fig_methods(N5):
    plt.rcParams.update(STY); O = TRAD + [LM, PEQ, PE, PEA]; fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.9), sharey=True, layout="constrained")
    for ax, (k, l) in zip(axs, SET3):
        P = N5[k]
        for y, m in enumerate(O): c, mk = (C[MAIN], "D") if m == MAIN else (C["l"], "o") if m in REST else (C["t"], "s"); ax.errorbar(P[m].mean(), y, xerr=ci(P[m]), fmt=mk, color=c, ms=4.2, capsize=2, lw=1)
        ax.axvline(P[MAIN].mean(), color=C[MAIN], lw=.8, ls=":"); ax.set_title(l, loc="left"); ax.grid(axis="x", color="#E6E6E6", lw=.6); ax.locator_params(axis="x", nbins=4)
    axs[0].set_yticks(range(len(O))); axs[0].set_yticklabels([sh(m) for m in O]); fig.supxlabel("NDCG@5 on unseen services (higher is better; axes differ)", fontsize=8)
    fig.legend(handles=[Line2D([], [], marker=m, color=c, ls="", label=l) for c, m, l in ((C["t"], "s", "Preference-driven methods"), (C[MAIN], "D", "PrefEquiRank-A"), (C["l"], "o", "Other supervised models"))], loc="outside upper center", ncols=3); return out(fig, "methods")
def fig_sensitivity():
    plt.rcParams.update(STY); fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.5), sharey=True, layout="constrained"); sty = {"TOPSIS": ("#8A6A1F", "s", ":"), "BWM": ("#C08A00", "^", "--"), "SMAA-2": ("#A0522D", "v", "-."), PE: ("#6B6B6B", "o", "--"), PEA: ("#1F5FBF", "D", "-")}
    for ax, w, lab in zip(axs, ("curvature", "statements", "list_size"), ("Curvature $t$ (0 = linear)", "Pairwise statements per user", "Services in the list")):
        vs = [v for a, v in SENS if a == w]; Q = {v: runs(f"{w}_{v}" if (w, v) != ("list_size", 20) else "curvature_1", "sensitivity").ndcg5.unstack() for v in vs}
        for m, (c, mk, ls) in sty.items(): ax.errorbar(vs, [Q[v][m].mean() for v in vs], yerr=[ci(Q[v][m]) for v in vs], color=c, marker=mk, ls=ls, ms=3.6, lw=1.1, capsize=2, label=sh(m))
        ax.set_xticks(vs); ax.set_xlabel(lab); ax.grid(axis="y", color="#E8E8E8", lw=.6)
    axs[0].set_ylabel("NDCG@5"); h, l = axs[0].get_legend_handles_labels(); fig.legend([x[0] for x in h], l, loc="outside upper center", ncols=5); return out(fig, "sensitivity")
def fig_values(V):
    """A ranking fixes each value function only up to an additive constant, so the learned curves are shifted to 1 at z = 1."""
    plt.rcParams.update(STY); names = ["Response time", "Availability", "Throughput", "Successability", "Reliability", "Compliance", "Best practices", "Latency", "Documentation"]; fig, axs = plt.subplots(3, 3, figsize=(3.35, 3.5), sharex=True, sharey=True, layout="constrained")
    for i, ax in enumerate(axs.flat):
        for _, g in V.groupby("seed"): a = g[CRIT[i]].to_numpy(); ax.plot(g.z, a - a[-1] + 1, color=C[MAIN], lw=.6, alpha=.5)
        z = np.linspace(0, 1, 41); ax.plot(z, z ** GAMMAS["main"][i], color="black", lw=1.1, ls="--"); ax.set_title(names[i], loc="left", fontsize=7); ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.set_ylim(-.12, 1.08)
    fig.supxlabel("Normalised QoS value", fontsize=8); fig.supylabel("Value to the user", fontsize=8); fig.legend(handles=[Line2D([], [], color="black", ls="--", label="True"), Line2D([], [], color=C[MAIN], label="Learned (10 seeds)")], loc="outside upper center", ncols=2); return out(fig, "values")
def fig_ranks(R):
    plt.rcParams.update(STY); r = R[R.pooling == "Main pooling"].iloc[0]; s = r[ORDER].astype(float).sort_values(ascending=False); fig, ax = plt.subplots(figsize=(3.35, 2.6), layout="constrained")
    for y, (m, x) in enumerate(s.items()): c = C[MAIN] if m == MAIN else C["l"] if m in REST else C["t"]; ax.plot([x - r.cd / 2, x + r.cd / 2], [y, y], color=c, lw=2, alpha=.5); ax.plot(x, y, "D" if m == MAIN else "o" if m in REST else "s", color=c, ms=4.5)
    ax.set_yticks(range(len(s))); ax.set_yticklabels([sh(m) for m in s.index]); ax.set_xlabel("Average rank over 40 runs (1 = best)"); ax.grid(axis="x", color="#E6E6E6", lw=.6); return out(fig, "ranks")

def difficult_table():
    """Few, contradictory and wrong statements (deployment configuration, M = 1,000)."""
    S = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{RES}/preferences/qws_seed*.csv") + glob.glob(f"{RES}/preferences/ws_seed*.csv"))]); rows, tr = [], []
    lab = {"as stated": "All statements (2 to 5), consistent", "first two": "First two statements only", "first statement": "First statement only", "no statement": "No statement", "both ways, r=1": "One statement in both directions, $r=1$: equal weights", "contradiction, repair": "One contradiction: smallest repairs (recommended)", "contradiction, discard": "One contradiction: all statements discarded", "contradiction, literal": "One contradiction: set~\\eqref{eq:set} used as it stands", "reversed 0.1": "10\\% of the statements reversed", "reversed 0.2": "20\\% of the statements reversed", "reversed 0.3": "30\\% of the statements reversed"}
    for v, l in lab.items():
        if v in ("both ways, r=1", "reversed 0.1"): tr.append("\\midrule")
        c = [l]
        for d in ("qws", "ws"): g = S[(S.data == d) & (S.condition == v)]; e = (g[MAIN] - g["SMAA-2"]).to_numpy(); c.append(f"{g[MAIN].mean():.3f} & {g['SMAA-2'].mean():.3f} & {f3(e.mean())} ({(e > 0).sum()})"); rows.append(dict(data=d, condition=v, contradictory=g.contradictory.mean(), equal=g.equal.mean(), empty=g["empty"].mean(), A=g[MAIN].mean(), SMAA2=g["SMAA-2"].mean(), SAW=g.SAW.mean(), BWM=g.BWM.mean(), diff=e.mean(), wins=int((e > 0).sum()), p=wx(e)))
        tr.append(" & ".join(c))
    tex("difficult", "lcccccc", ["Statements of the test users", r"\multicolumn{3}{c}{QWS}", r"\multicolumn{3}{c}{WS-DREAM}"], tr, [r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}", r" & Pref.-A & SMAA-2 & Gain (won) & Pref.-A & SMAA-2 & Gain (won) \\"]); return save(pd.DataFrame(rows), "difficult")

def interaction_table():
    """Other interaction structures in the hidden utility (QWS)."""
    S = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{RES}/preferences/interactions_seed*.csv"))]); rows, tr = [], []
    for v, l in (("chosen", "As chosen"), ("half strength", "Half strength"), ("signs reversed", "All signs reversed"), ("random signs", "Same pairs, random signs"), ("random pairs", "Seven random pairs and signs"), ("none", "No interaction")):
        g = S[S.structure == v]; e = (g[MAIN] - g["SMAA-2"]).to_numpy(); rows.append(dict(structure=v, top_changes=g.top_changes.mean(), A=g[MAIN].mean(), SMAA2=g["SMAA-2"].mean(), BWM=g.BWM.mean(), diff=e.mean(), wins=int((e > 0).sum()), p=wx(e))); r = rows[-1]; tr.append(f"{l} & {100 * r['top_changes']:.0f}\\% & {r['A']:.3f} & {r['SMAA2']:.3f} & {f3(r['diff'])} ({r['wins']})")
    tex("interactions", "lcccc", ["Interaction structure", "Best changes", "Pref.-A", "SMAA-2", "Gain (won)"], tr); return save(pd.DataFrame(rows), "interactions")

def requirements_table():
    """Other SLA requirements and a sharp availability requirement (protocol 7)."""
    S = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{RES}/requirements/*_seed*.csv"))]); rows, tr, P_ = [], [], {}
    lab = [("sla", "none", "No user has an SLA"), ("sla", "10-40", "Every user, 10th--40th percentile"), ("sla", "40-70", "Every user, 40th--70th percentile"), ("sla", "70-90", "Every user, 70th--90th percentile"),
           ("step", "25%", "25\\% of the users"), ("step", "50%", "50\\% of the users"), ("step", "100%", "All users"), ("step", "100%, availability first", "All users, availability first"), ("step", "100%, retrained", "All users, retrained"), ("step", "100%, availability first, retrained", "All users, availability first, retrained")]
    gain = lambda d, part, v: (lambda g: (g, (g[MAIN] - g["SMAA-2"]).to_numpy()))(S[(S.data == d) & (S.part == part) & (S.condition == v)])
    for d in ("qws", "ws"):
        for part in ("sla", "step"): c = [l[1] for l in lab if l[0] == part]; P_.update({(d, part, x): p for x, p in zip(c, holm([wx(gain(d, part, x)[1]) for x in c]))})
    for part, v, l in lab:
        if v in ("none", "25%"): tr.append(("" if v == "none" else "\\midrule\n") + r"\multicolumn{7}{l}{\emph{" + ("SLA thresholds" if v == "none" else "Availability has value only from 99\\% upwards") + "}}" + ("" if v == "none" else r" \\"))
        c = ["\\quad " + l]
        for d in ("qws", "ws"): g, e = gain(d, part, v); p = P_[d, part, v]; c.append(f"{g[MAIN].mean():.3f} & {g['SMAA-2'].mean():.3f} & {f3(e.mean())} ({(e > 0).sum()}){'*' if p < .05 else ''}"); rows.append(dict(data=d, part=part, condition=v, lists=g.lists.mean(), none_meets_sla=g.none_meets_sla.mean(), services_ok=g.services_ok.mean(), A=g[MAIN].mean(), SMAA2=g["SMAA-2"].mean(), SAW=g.SAW.mean(), BWM=g.BWM.mean(), diff=e.mean(), wins=int((e > 0).sum()), p_holm=p, share_above_99=g.share_above_99.mean()))
        tr.append(" & ".join(c))
    tex("requirements", "lcccccc", ["Test users", r"\multicolumn{3}{c}{QWS}", r"\multicolumn{3}{c}{WS-DREAM}"], tr, [r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}", r" & Pref.-A & SMAA-2 & Gain (won) & Pref.-A & SMAA-2 & Gain (won) \\"]); return save(pd.DataFrame(rows), "requirements")
