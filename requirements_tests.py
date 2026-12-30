"""Test users with other SLA requirements and with a sharp availability requirement (protocol 7). python requirements_tests.py 0|1 FOLDER_WITH_WSDREAM"""
import os, sys, numpy as np, pandas as pd, prefequirank as P, revision as R
_fit = P.Preprocess.fit
def fit(self, X): r = _fit(self, X); P.Preprocess.last = r; return r
P.Preprocess.fit = fit
_utility = P.utility
def run(d, seed, data, fn, raw99):
    D = P.make_data(d, seed, P.CFG, "main"); pp = P.Preprocess.last; av = P.CRIT.index("Availability"); z99 = (raw99 - pp.lo[av]) / (pp.hi[av] - pp.lo[av]); z99 = min(z99, 1.)
    te = D["te"]; U, Z = te["U"], te["Z"]; n, m, K = Z.shape; g = P.GAMMAS["main"]; rng = np.random.default_rng(90_000 + seed); net, _ = P.fit(D, seed, P.MODELS[P.PEA]); rows = []
    base = np.einsum("nmk,nk->nm", Z ** g, U["wstar"]); flat = {"SMAA-2": P.smaa2(Z, U["W"]), "SAW": P.saw(Z, U["wbar"]), "BWM": P.saw(Z, P.bwm_weights(U["wbar"]))}
    value = lambda nt: P.score_net(nt, D, "te", V=np.zeros((n, m)))
    A0 = value(net)
    def add(part, cond, Y, V, keep=None, A=A0):
        ok = (~V).any(1); ok2 = ok if keep is None else ok & keep; rel = P.relevance(Y - V, V)[ok2]
        rows.append(dict(seed=seed, data=data, part=part, condition=cond, lists=int(ok2.sum()), none_meets_sla=1 - ok.mean(), services_ok=(~V).mean(), **{k: P.ndcg(s[ok2] - 1e3 * V[ok2], rel, 5).mean() for k, s in {P.PEA: A, **flat}.items()}))
    V0 = te["V"].astype(bool); add("sla", "as in the study", base, V0)
    tr = D["Z"][np.concatenate(D["pool"]["train"]) if isinstance(D["pool"]["train"], (list, tuple)) or getattr(D["pool"]["train"], "dtype", None) == object else D["pool"]["train"]]
    add("sla", "none", base, np.zeros((n, m), bool)); k = rng.integers(0, K, n); u = rng.random(n)
    for lab, a, b in (("10-40", .1, .4), ("40-70", .4, .7), ("70-90", .7, .9)):
        tau = np.array([np.quantile(tr[:, kk], a + (b - a) * x) for kk, x in zip(k, u)]); add("sla", lab, base, P.violations(Z, dict(U, k=k, tau=tau)))
    step = base + U["wstar"][:, [av]] * ((Z[..., av] >= z99 - 1e-9) - Z[..., av] ** g[av]); r = rng.random(n); add("step", "as in the study", base, V0)
    for s in (.25, .5, 1.): add("step", f"{int(100 * s)}%", np.where((r < s)[:, None], step, base), V0)
    top = U["wbar"].argmax(1) == av; add("step", "100%, availability first", step, V0, top)
    def ustep(Zl, Uu, target="main"): return _utility(Zl, Uu, target) + Uu["wstar"][:, [av]] * ((Zl[..., av] >= z99 - 1e-9) - Zl[..., av] ** g[av])
    P.utility = ustep; va = D["va"]; old = va["Y"], va["rel"]; va["Y"] = ustep(va["Z"], va["U"]); va["rel"] = P.relevance(va["Y"], va["V"]); net2, _ = P.fit(D, seed, P.MODELS[P.PEA]); P.utility = _utility; A2 = value(net2)
    add("step", "100%, retrained", step, V0, None, A2); add("step", "100%, availability first, retrained", step, V0, top, A2)
    f = pd.DataFrame(rows); f["z99"] = z99; f["share_above_99"] = (Z[..., av] >= z99 - 1e-9).mean(); f.to_csv(fn, index=False)
def main(p, folder="results", ws="."):
    q = P.load_qws("qws.csv"); w = P.load_wsdream(ws); f = folder + "/requirements/"; os.makedirs(f, exist_ok=True)
    for s in range(p, 10, 2):
        for data, d, r99 in (("qws", q, 99.), ("ws", w, .99)):
            (P.use_qws if data == "qws" else P.use_wsdream)(); fn = f + f"{data}_seed{s}.csv"
            if not os.path.exists(fn): run(d, s, data, fn, r99); print(fn, flush=True)
    P.use_qws()
if __name__ == "__main__": main(int(sys.argv[1]), ws=sys.argv[2])
