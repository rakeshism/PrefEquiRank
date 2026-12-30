"""Revision experiments: weight sampler, distribution of the true weights, analysis of the neural scorer, oracle references, SLA rule."""
import os, sys, time, numpy as np, pandas as pd, torch
from scipy.optimize import linprog
import prefequirank as P
PE, PEA = P.PE, P.PEA

def interior(A):
    """Interior point of every feasible set: maximise the smallest slack. A real system can compute this."""
    n, c, N = A.shape; out = np.empty((n, N))
    for u in range(n):
        R = A[u][np.abs(A[u]).sum(1) > 0]; G = np.vstack([-np.eye(N), -R]); r = linprog(np.r_[np.zeros(N), -1], A_ub=np.c_[G, np.ones(len(G))], b_ub=np.zeros(len(G)), A_eq=np.r_[np.ones(N), 0][None], b_eq=[1], bounds=[(0, None)] * N + [(None, None)], method="highs"); out[u] = r.x[:N]
    return out
def vertex(A, rng):
    n, c, N = A.shape; out = np.empty((n, N))
    for u in range(n): R = A[u][np.abs(A[u]).sum(1) > 0]; r = linprog(rng.standard_normal(N), A_ub=-R, b_ub=np.zeros(len(R)), A_eq=np.ones((1, N)), b_eq=[1], bounds=[(0, None)] * N, method="highs"); out[u] = np.maximum(r.x, 0) / np.maximum(r.x, 0).sum()
    return out
def chain(A, w, M, burn, thin, rng):
    if burn: w, _ = P.hit_and_run(A, w, burn, rng)
    return P.hit_and_run(A, w, thin * M, rng, keep_every=thin)[1]

def rank_services(net, Z, A, k=-1, tau=0., M=1000, seed=0):
    """Practical use. Z: normalised QoS (m x n); A: statements, each row r with r.w >= 0; k, tau: optional SLA. Best service first."""
    A = np.asarray(A, float)[None]; wbar = chain(A, interior(A), M, 300, 20, np.random.default_rng(seed)).mean(1)[0]; v = net.value(P.t32(Z)).double().detach().numpy()
    score = (v * wbar).sum(-1); violates = Z[:, k] < tau if k >= 0 else np.zeros(len(Z), bool)
    return np.lexsort((-score, violates)), score, violates, wbar        # lexicographic: SLA first, then score

nd = lambda S, te, rel=None: P.ndcg(S - 1e3 * te["V"], te["rel"] if rel is None else rel, 5).mean()
def sampler(D, seed, data, fn):
    te = D["te"]; U = te["U"]; A = U["A"]; rng = np.random.default_rng(60_000 + seed); w0 = interior(A); R1 = chain(A, w0, 5000, 2000, 20, rng); near = .9 * vertex(A, rng) + .1 * w0; R2 = chain(A, near, 5000, 2000, 20, rng); ref = R1.mean(1)
    net, _ = P.fit(D, seed, P.MODELS[PEA]); neural, _ = P.fit(D, seed, P.MODELS[PE]); sc = lambda w, n=None: P.score_net(n or net, D, "te", wbar=w); S0 = sc(ref) - 1e3 * te["V"]; rows = []
    def rec(lab, w): S = sc(w); rows.append(dict(seed=seed, data=data, variant=lab, mae=np.abs(w - ref).mean(), ndcg_A=nd(S, te), ndcg_SAW=nd(P.saw(te["Z"], w), te), tau=P.kendall(S - 1e3 * te["V"], S0).mean(), same_top=((S - 1e3 * te["V"]).argmax(1) == S0.argmax(1)).mean()))
    rec("reference", ref); rec("second reference", R2.mean(1)); rec("as used in the study", U["wbar"])
    for lab, M, b, t, s in (("M=200", 200, 300, 20, w0), ("M=500", 500, 300, 20, w0), ("M=1000", 1000, 300, 20, w0), ("burn-in 0", 200, 0, 20, w0), ("burn-in 1000", 200, 1000, 20, w0), ("thinning 1", 200, 300, 1, w0), ("thinning 100", 200, 300, 100, w0), ("start near a vertex", 200, 300, 20, near), ("start near a vertex, burn-in 0", 200, 0, 20, near), ("start exactly at a vertex", 200, 300, 20, vertex(A, rng))): rec(lab, chain(A, s, M, b, t, rng).mean(1))
    # retrained with centroids that do not use the generating vector
    parts = {k: interior(x["A"]) for k, x in (("tr", D["Utr"]), ("va", D["va"]["U"]))}
    for M in (200, 1000):
        E = dict(D); E["Utr"] = dict(D["Utr"], wbar=chain(D["Utr"]["A"], parts["tr"], M, 300, 20, rng).mean(1)); E["va"] = dict(D["va"], U=dict(D["va"]["U"], wbar=chain(D["va"]["U"]["A"], parts["va"], M, 300, 20, rng).mean(1))); w = chain(A, w0, M, 300, 20, rng).mean(1); E["te"] = dict(te, U=dict(U, wbar=w))
        n2, _ = P.fit(E, seed, P.MODELS[PEA]); S = P.score_net(n2, E, "te"); rows.append(dict(seed=seed, data=data, variant=f"retrained, M={M}", mae=np.abs(w - ref).mean(), ndcg_A=nd(S, te), ndcg_SAW=nd(P.saw(te["Z"], w), te), tau=P.kendall(S - 1e3 * te["V"], S0).mean(), same_top=((S - 1e3 * te["V"]).argmax(1) == S0.argmax(1)).mean()))
    # C: other distributions of the true weights
    pick = rng.integers(0, R1.shape[1], len(A)); lw = np.log(np.maximum(R1, 1e-9)).sum(2); n = np.arange(len(A)); draw = lambda a: R1[n, (a * lw + rng.gumbel(size=lw.shape)).argmax(1)]; far = rng.integers(0, R1.shape[1], (len(A), 50)); F = R1[n[:, None], far]
    W = {"as in the study": U["wstar"], "uniform": R1[n, pick], "balanced": draw(2.), "sparse": draw(-.7), "extreme": F[n, np.abs(F - ref[:, None]).sum(2).argmax(1)]}; T = P.score_trad(te["Z"], U, P.user_pre(U)); M_ = {PEA: sc(U["wbar"]), PE: sc(U["wbar"], neural), **{k: T[k] for k in ("SMAA-2", "SAW", "BWM", "TOPSIS")}}; dist = []
    for lab, ws in W.items(): Y = P.utility(te["Z"], dict(U, wstar=ws), D["target"]); rel = P.relevance(Y, te["V"]); dist.append(dict(seed=seed, data=data, true_weights=lab, distance=np.abs(ws - ref).sum(1).mean(), **{k: nd(s, te, rel) for k, s in M_.items()}))
    pd.DataFrame(rows).to_csv(fn + "_sampler.csv", index=False); pd.DataFrame(dist).to_csv(fn + "_dist.csv", index=False)

def basis(Z, K=6): e = np.arange(K) / K; return np.clip((Z[..., None] - e) * K, 0, 1)
def neural(D, seed, setting, fn):
    te = D["te"]; U = te["U"]; Z, V = te["Z"], te["V"]; n, m = V.shape; net, _ = P.fit(D, seed, P.MODELS[PE]); add, _ = P.fit(D, seed, P.MODELS[PEA]); sh = np.roll(np.arange(n), 1); Zt, w, wo = P.t32(Z), U["wbar"], U["wbar"][sh]
    def corr(Z_, wb, ctx=None):
        with torch.no_grad():
            h = net.phi(P.t32(Z_)); c = (h if ctx is None else net.phi(P.t32(ctx))).mean(1, keepdim=True).expand(-1, m, -1); r = net.rho(P.t32(P.pvec(U, wb)))[:, None].expand(-1, m, -1); a = np.pi * torch.tanh(net.psi(torch.cat([h, c, r], 2)).flatten(0, 1)); return net.g(net.layer(a)).view(n, m).double().numpy()
    al = net.alpha.item(); pr = lambda wb: al * P.saw(Z, wb); c0 = corr(Z, w); assert abs((c0 + pr(w) - V) / net.T - P.score_net(net, D, "te")).max() < 1e-2
    r = dict(seed=seed, setting=setting, full=nd(c0 + pr(w), te), other_prior=nd(c0 + pr(wo), te), other_network=nd(corr(Z, wo) + pr(w), te), other_both=nd(corr(Z, wo) + pr(wo), te), other_context=nd(corr(Z, w, Z[sh]) + pr(w), te), prior_only=nd(pr(w), te), network_only=nd(c0, te))
    cen = lambda x: x - x.mean(1, keepdims=True); B = basis(Z); B1 = cen(B.reshape(n, m, -1)).reshape(n * m, -1); B2 = cen((B * w[:, None, :, None]).reshape(n, m, -1)).reshape(n * m, -1); tr = np.repeat(np.arange(n) < n // 2, m)
    def r2(X, y): b = np.linalg.lstsq(X[tr], y[tr], rcond=None)[0]; e = y[~tr] - X[~tr] @ b; return 1 - (e ** 2).sum() / (y[~tr] ** 2).sum()
    y = cen(c0).ravel(); f = cen(c0 + pr(w)).ravel(); r.update(R2_common=r2(B1, y), R2_weighted=r2(B2, y), R2_both=r2(np.c_[B1, B2], y), R2_total_weighted=r2(B2, f), R2_total_both=r2(np.c_[B1, B2], f))
    SA = P.score_net(add, D, "te"); r["tau_N_A"] = P.kendall(c0 + pr(w) - 1e3 * V, SA - 1e3 * V).mean(); eq = np.full_like(w, 1 / P.N); r.update(A_full=nd(SA, te), A_equal=nd(P.score_net(add, D, "te", wbar=eq), te), A_other=nd(P.score_net(add, D, "te", wbar=wo), te), A_top_changes=((SA - 1e3 * V).argmax(1) != (P.score_net(add, D, "te", wbar=wo) - 1e3 * V).argmax(1)).mean(), SAW=nd(P.saw(Z, w), te), SAW_equal=nd(P.saw(Z, eq), te))
    n3, _ = P.fit(D, seed, lambda: P.PrefEquiRank(head="classical", pref=False, ctx=False)); r["N_no_pref_no_context"] = nd(P.score_net(n3, D, "te"), te)
    rng = np.random.default_rng(30_000 + seed); a = []
    for _ in range(5): w1 = .5 * w + .5 * U["W"][np.arange(n), rng.integers(0, U["W"].shape[1], n)]; S1 = P.score_net(add, D, "te", wbar=w1) - 1e3 * V; a.append([P.kendall(SA - 1e3 * V, S1).mean(), np.nanmean(P.regret(S1, te["Y"], V))])
    r["A_robust_tau"], r["A_robust_regret"] = np.mean(a, 0)
    pd.DataFrame([r]).to_csv(fn, index=False)
    # F: SLA rule
    mix = V.any(1) & (~V).any(1); out = []
    for k, S in ((PEA, SA * add.T), (PE, c0 + pr(w) - V)):
        for lab, S_ in (("penalty of 1, no rule", S), ("no penalty, no rule", S + V)): bad = np.where(V, S_, -np.inf).max(1) > np.where(V, np.inf, S_).min(1); out.append(dict(seed=seed, setting=setting, model=k, rule=lab, share=bad[mix].mean(), lists=mix.sum(), ndcg5=P.ndcg(S_, te["rel"], 5).mean(), max_abs_score=np.abs(S / net.T).max()))
    pd.DataFrame(out).to_csv(fn.replace(".csv", "_sla.csv"), index=False)

def oracle(D, seed, setting):
    te = D["te"]; U, Z = te["U"], te["Z"]; g = P.GAMMAS["linear" if D["target"] == "linear" else "main"]
    S = np.mean([P.choquet9(Z, U["W"][:, s].astype(float)) for s in range(U["W"].shape[1])], 0) if D["target"] == "interacting" else P.saw(Z ** g, U["wbar"])
    return dict(seed=seed, setting=setting, oracle_values=nd(S, te), true_utility=nd(te["Y"], te))

def main(p, folder="results", ws="."):
    q = P.load_qws("qws.csv"); w = P.load_wsdream(ws); os.makedirs(folder + "/revision", exist_ok=True)
    for s in range(p, 10, 2):
        f = f"{folder}/revision/"; o = []
        for t in ("main", "interacting", "linear"):
            P.use_qws(); D = P.make_data(q, s, P.CFG, t); o.append(oracle(D, s, "qws_" + t))
            if t != "linear" and not os.path.exists(f + f"neural_{t}_seed{s}_sla.csv"): neural(D, s, "qws_" + t, f + f"neural_{t}_seed{s}.csv")
            if t == "main": sampler(D, s, "qws", f + f"qws_seed{s}")
        for t in ("main", "linear"):
            P.use_wsdream(); D = P.make_data(w, s, P.CFG, t); o.append(oracle(D, s, "ws_" + t))
            if t == "main": sampler(D, s, "ws", f + f"ws_seed{s}")
        for t in ("main", "interacting"): P.use_qws(); P.run_all(q, 20 + s, t, P.CFG, f"{folder}/confirm/qws_{t}_seed{20 + s}.csv.gz"); o.append(oracle(P.make_data(q, 20 + s, P.CFG, t), 20 + s, "qws_" + t))
        P.use_wsdream(); P.run_all(w, 20 + s, "main", P.CFG, f"{folder}/confirm/ws_main_seed{20 + s}.csv.gz"); o.append(oracle(P.make_data(w, 20 + s, P.CFG, "main"), 20 + s, "ws_main"))
        pd.DataFrame(o).to_csv(f + f"oracle_seed{s}.csv", index=False); print("revision seed", s, time.strftime("%X"), flush=True)
    P.use_qws()
if __name__ == "__main__": main(int(sys.argv[1]), ws=sys.argv[2])
