"""Independent check. Recomputes every table of the paper from the raw run files (without analysis.py) and compares it cell by cell with tables/*.tex."""
import glob, re, sys, numpy as np, pandas as pd
from scipy import stats
A, N, Q, L = "PrefEquiRank-A (additive)", "PrefEquiRank", "PrefEquiRank-Q (quantum layer)", "LambdaMART"; S2 = "SMAA-2"
T7 = ["TOPSIS", "VIKOR", "HFBWM", "Fuzzy TOPSIS", "BWM", "SAW", S2]; SET = ["qws_main", "qws_interacting", "ws_main"]; bad = total = 0
def read(p):
    f = sorted(glob.glob(p)); assert f, p; return pd.concat([pd.read_csv(x) for x in f])
def seedmeans(p, v="ndcg5"): return read(p).groupby(["seed", "method"])[v].mean().unstack()
def r(x, k=3): x = float(f"{x:.{k}f}"); return x
def wil(d): d = np.asarray(d); return stats.wilcoxon(d).pvalue
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); out = np.empty(len(p)); m = 0
    for i, j in enumerate(o): m = max(m, min(1, p[j] * (len(p) - i))); out[j] = m
    return out
def ci(d): d = np.asarray(d); h = stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / len(d) ** .5; return d.mean() - h, d.mean() + h
def cells(name):
    """rows of numbers and stars in a table; label numbers in the first column are skipped"""
    out = []
    for l in open(f"tables/{name}.tex"):
        if "&" not in l or "multicolumn{" in l and "won" not in l and "extbf" not in l and "&" in l and "{c}{" in l: continue
        c = l.split("&"); v = []
        for x in c[1:]:
            x = re.sub(r"\\textbf\{|\}|\\\\|\\%|\$", "", x).replace("\\pm", " ").replace("{,", ","); x = re.sub(r"(\d),(\d{3})", r"\1\2", x)
            v += [float(y) for y in re.findall(r"[-+]?\d+\.\d+|[-+]?\d+", x)] + [("*" if "*" in x else "")] * ("*" in x)
        out.append((re.sub(r"\\textbf\{|\}", "", c[0]).strip(), v))
    return [(a, v) for a, v in out if v]
def cmp(table, label, want, got):
    global bad, total; want = list(want); total += len([w for w in want if w != "*"]); ok = len(want) == len(got) and all((a == b) if "*" in (a, b) else abs(abs(a) - abs(b)) < 1e-9 and (a * b >= 0) for a, b in zip(want, got))
    if not ok: bad += 1; print("DIFFERENT", table, "|", label, "| recomputed", want, "| paper", got)
def star(p): return ["*"] if p < .05 else []

M = {s: seedmeans(f"results/runs/{s}_seed*.csv.gz") for s in SET + ["qws_linear", "ws_linear"]}; O = read("results/revision/oracle_seed*.csv"); O = O[O.seed < 10]
# main
R = dict(cells("main")); nm = {**{m: m for m in T7}, L: L, Q: "PrefEquiRank-Q", N: "PrefEquiRank-N", A: "PrefEquiRank-A"}
for m, l in nm.items(): cmp("main", l, [r(x) for s in SET for x in (M[s][m].mean(), M[s][m].std())], R[l])
cmp("main", "oracle", [r(x) for s in SET for x in (O[O.setting == s].oracle_values.mean(), O[O.setting == s].oracle_values.std())], R["True value functions, stated preferences"])
# tests: gain, wins, bootstrap interval (same resampling plan, new random numbers would move the third digit, so the stored draws are used)
B = pd.read_csv("tables/bootstrap.csv"); R = dict(cells("tests"))
for m in T7:
    w = []
    for s in SET: d = M[s][A] - M[s][m]; b = B[(B.setting == s) & (B.versus == m)].iloc[0] if "versus" in B else B[(B.setting == s) & (B.method == m)].iloc[0]; w += [r(d.mean()), int((d > 0).sum()), r(b["lo99"] if "lo99" in b else b.iloc[-2]), r(b["hi99"] if "hi99" in b else b.iloc[-1])]
    cmp("tests", m, w, R[m])
# the bootstrap itself, drawn again with other random numbers: the limits may move slightly
g0 = np.random.default_rng(2027); worst = 0
for s in SET:
    b = read(f"results/bootstrap/{s}_seed*.csv"); b = b[b.rep >= 0] if (b.rep < 0).any() else b[b.rep > 0]
    for m in T7: d = (b[A] - b[m]).to_numpy().reshape(b.seed.nunique(), -1); i = g0.integers(0, len(d), (10000, len(d))); j = g0.integers(0, d.shape[1], (10000, len(d))); q = np.percentile(d[i, j].mean(1), [100 * .05 / 14, 100 - 100 * .05 / 14]); x = B[(B.setting == s) & (B.versus == m)].iloc[0]; worst = max(worst, abs(q[0] - x.lo_bonf), abs(q[1] - x.hi_bonf)); assert q[0] > 0
print(f"bootstrap repeated with new random numbers: largest change of a limit {worst:.4f}")
# learned
R = dict(cells("learned"))
P = {s: holm([wil(M[s][A] - M[s][m]) for m in (N, Q, L)]) for s in SET}
for i, m in enumerate((N, Q, L)): cmp("learned", m, [x for s in SET for x in [r(M[s][m].mean()), r(M[s][m].mean() - M[s][A].mean())] + star(P[s][i])], R[nm[m]][0 if m == L else 2:])
# linear
R = dict(cells("linear")); LS = ("qws_linear", "ws_linear"); P = {(s, m): p for s in LS for g in (T7, (N, Q, L)) for m, p in zip(g, holm([wil(M[s][A] - M[s][k]) for k in g]))}
for m, l in nm.items(): cmp("linear", l, [x for s in LS for x in [r(M[s][m].mean()), r(M[s][m].std())] + ([] if m == A else [r((M[s][A] - M[s][m]).mean()), int((M[s][A] > M[s][m]).sum())] + star(P[s, m]))], R[l])
# confirmation
R = dict(cells("confirm")); C = {s: seedmeans(f"results/confirm/{s}_seed*.csv.gz") for s in SET}; P = {(s, m): p for s in SET for g in (T7, (N, Q, L)) for m, p in zip(g, holm([wil(C[s][A] - C[s][k]) for k in g]))}
for m in T7 + [N, Q, L]: cmp("confirm", m, [x for s in SET for x in [r((C[s][A] - C[s][m]).mean()), int((C[s][A] > C[s][m]).sum())] + star(P[s, m])], R[nm[m]])
# sampler, distributions, difficult statements, interactions
lab = ["as used in the study", "M=200", "M=500", "M=1000", "burn-in 0", "burn-in 1000", "thinning 1", "thinning 100", "start near a vertex", "start near a vertex, burn-in 0", "start exactly at a vertex", "second reference"]; g_sampler = {d: read(f"results/revision/{d}_seed*_sampler.csv").groupby("variant").mean(numeric_only=True) for d in ("qws", "ws")}
for v, (l, c) in zip(lab, cells("sampler")[-12:]): cmp("sampler", l, [x for d in ("qws", "ws") for x in (r(g_sampler[d].mae[v], 4), r(g_sampler[d].ndcg_A[v]), r(g_sampler[d].ndcg_SAW[v]), r(g_sampler[d].tau[v]))], c)
def gain(table, path, col, order):
    for v, (l, c) in zip(order, cells(table)[-len(order):]):
        w = []
        for d in ("qws", "ws"): x = read(path.format(d)); x = x[x[col] == v]; e = x[A] - x[S2]; w += [r(x[A].mean()), r(x[S2].mean()), r(e.mean()), int((e > 0).sum())]
        cmp(table, l, w, c)
gain("dist", "results/revision/{}_seed*_dist.csv", "true_weights", ["as in the study", "balanced", "sparse", "extreme"])
gain("difficult", "results/preferences/{}_seed*.csv", "condition", ["as stated", "first two", "first statement", "no statement", "both ways, r=1", "contradiction, repair", "contradiction, discard", "contradiction, literal", "reversed 0.1", "reversed 0.2", "reversed 0.3"])
I = read("results/preferences/interactions_seed*.csv")
for v, (l, c) in zip(["chosen", "half strength", "signs reversed", "random signs", "random pairs", "none"], cells("interactions")[-6:]): x = I[I.structure == v]; e = x[A] - x[S2]; cmp("interactions", l, [r(100 * x.top_changes.mean(), 0), r(x[A].mean()), r(x[S2].mean()), r(e.mean()), int((e > 0).sum())], c)
# sensitivity
K = [("curvature", v) for v in ("0", "0.25", "0.5", "0.75", "1")] + [("statements", v) for v in "1358"] + [("list_size", v) for v in ("10", "20", "40")]
for (f, v), (l, c) in zip(K, cells("sensitivity")[-12:]):
    x = seedmeans(f"results/sensitivity/{'curvature_1' if v == '20' else f + '_' + v}_seed*.csv.gz"); assert x[T7].mean().idxmax() == S2; e = x[A] - x[S2]; cmp("sensitivity", f + v, [r(e.mean()), r(ci(e)[0]), r(ci(e)[1]), int((e > 0).sum())], c[1:])
# mismatch
X = {d: read(f"results/mismatch/{d}_seed*.csv") for d in ("qws", "ws")}; o = list(X["qws"].condition.unique()); P = {d: holm([wil(x[x.condition == c][A] - x[x.condition == c][S2]) for c in o]) for d, x in X.items()}
for i, (v, (l, c)) in enumerate(zip(o, cells("mismatch")[-7:])):
    w = []
    for d in X: x = X[d][X[d].condition == v]; e = x[A] - x[S2]; w += [r(x[A].mean()), r(x[S2].mean()), r(e.mean()), int((e > 0).sum())] + star(P[d][i])
    cmp("mismatch", v, w, c)
# ablation, neural analysis
a = read("results/ablation/seed*_abl.csv").pivot(index="seed", columns="variant", values="ndcg5")
for l, c in cells("ablation")[-6:]: e = a[l] - a["Full model"]; cmp("ablation", l, [r(a[l].mean())] + ([] if l == "Full model" else [r(e.mean()), r(ci(e)[0]), r(ci(e)[1])]), c)
n = {t: read(f"results/revision/neural_{t}_seed?.csv").mean(numeric_only=True) for t in ("main", "interacting")}
for k, (l, c) in zip(["full", "other_network", "other_prior", "other_context", "N_no_pref_no_context", "prior_only", "network_only", "R2_common", "R2_total_both"], cells("neural")[-9:]): cmp("neural", l, [r(n[t][k]) for t in n], c)
# ranks
for g, (l, c) in zip((SET, ["qws_main", "qws_interacting", "qws_linear", "ws_main"], SET + ["qws_linear", "ws_linear"]), cells("ranks")[-3:]):
    x = pd.concat([M[s] for s in g]); k = x.shape[1]; rk = (-x).rank(axis=1).mean(); cd = stats.studentized_range.ppf(.95, k, np.inf) / 2 ** .5 * (k * (k + 1) / 6 / len(x)) ** .5; cmp("ranks", l, [len(x), r(cd, 2), r(rk[A], 2)] + [z for m in (S2, "SAW", "BWM", "Fuzzy TOPSIS") for z in [r(rk[m], 2)] + (["*"] if rk[m] - rk[A] > cd else [])], c)
# WS-DREAM users
for f, (l, c) in zip(["ws_first28", "ws_sub28", "ws_all_shared", "ws_strict113", "ws_strict226", "ws_main"], cells("ws_users")[-6:]):
    x = seedmeans(f"results/runs/{f}_seed*.csv.gz"); b = x[T7].mean().idxmax(); e = x[A] - x[b]; assert ("Fuzzy" if b == "Fuzzy TOPSIS" else b) in open("tables/ws_users.tex").read(); cmp("ws_users", l, [r(x[A].mean()), r(x[b].mean())] + ([-2.0] if b == S2 else []) + [r(e.mean()), r(ci(e)[0]), r(ci(e)[1]), int((x[A] > x[T7].max(axis=1)).sum())], c)
# quantum
F = "supplementary_quantum/"; v = seedmeans(F + "results_cache_v2/kappa1_seed*"); m1 = seedmeans(F + "results_cache/main_seed*_lists*"); ld = seedmeans(F + "results_cache/lowdata_seed*_lists*"); fo = seedmeans(F + "results_cache_four/kappa1_seed*"); q4, tw, q9 = "Equivariant, quantum (VQC)", "Equivariant, classical twin", "Quantum, entangled (new)"; four = [c for c in fo if "uant" in c or "VQC" in c]
D = [M[s][Q] - M[s][N] for s in SET] + [ld[q4] - ld[tw], m1["abl: VQC, 6 qubits"] - m1[q4], (v[q9] - fo[four[0]]).dropna(), v[q9] - v["Quantum, no entanglement"], v[q9] - v["Classical pairwise"]]
for i, (d, (l, c)) in enumerate(zip(D, cells("quantum")[-8:])): p = wil(d) * (3 if i == 7 else 1); cmp("quantum", l, [r(d.mean(), 4), r(ci(d)[0], 4), r(ci(d)[1], 4), r(p, 3 if i == 7 else 2)], [x for x in c if x != 200][-4:])
# other requirements of the test users
Q_ = {d: read(f"results/requirements/{d}_seed*.csv") for d in ("qws", "ws")}; CO = {"sla": ["none", "10-40", "40-70", "70-90"], "step": ["25%", "50%", "100%", "100%, availability first", "100%, retrained", "100%, availability first, retrained"]}; got = [v for a, v in cells("requirements")]; got = [v for v in got if len(v) >= 8]; k = 0
for part, cs in CO.items():
    E_ = {(d, c): (lambda x: x.sort_values("seed"))(Q_[d][(Q_[d].part == part) & (Q_[d].condition == c)]) for d in Q_ for c in cs}; PV = {d: holm([wil(E_[d, c][A] - E_[d, c][S2]) for c in cs]) for d in Q_}
    for j, c in enumerate(cs): cmp("requirements", c, [x for d in Q_ for x in [r(E_[d, c][A].mean()), r(E_[d, c][S2].mean()), r((E_[d, c][A] - E_[d, c][S2]).mean()), int((E_[d, c][A] > E_[d, c][S2]).sum())] + star(PV[d][j])], got[k]); k += 1
assert k == len(got) == 10
print(total, "numbers in", 17, "tables recomputed;", bad, "rows differ")
