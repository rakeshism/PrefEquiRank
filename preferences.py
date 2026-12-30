"""Real statements can contradict each other. Check, repair and sample them. A statement (a, b, r) means: a is at least r times as important as b."""
import itertools, sys, os, numpy as np, pandas as pd
import prefequirank as P, revision as R

def to_list(A): return [(int(r.argmax()), int(r.argmin()), float(-r.min())) for r in np.asarray(A) if r.any()]
def reach(S, n):
    """M[a, b]: a chain of statements leads from a to b (or a = b)."""
    M = np.eye(n, dtype=bool)
    for a, b, _ in S: M[a, b] = True
    for k in range(n): M |= M[:, [k]] & M[[k]]
    return M
def contradictions(S, n):
    """Statements with r > 1 that lie on a cycle. They force every weight on the cycle to zero."""
    M = reach(S, n); return [s for s in S if s[2] > 1 and M[s[1], s[0]]]
def on_cycle(S, n): M = reach(S, n); return [s for s in S if M[s[1], s[0]]]          # what the user is asked to correct
def check(S, n):
    if not S: return "none"
    if contradictions(S, n): return "contradictory"
    M = reach(S, n); return "equal" if any(M[b, a] for a, b, _ in S) else "consistent"
def repairs(S, n):
    """All smallest sets of statements whose removal ends the contradiction; returns the statements that remain."""
    for k in range(len(S) + 1):
        out = [[s for i, s in enumerate(S) if i not in c] for c in itertools.combinations(range(len(S)), k)]; out = [s for s in out if not contradictions(s, n)]
        if out: return out
def reduce(S, n, zero=()):
    """Criteria on a cycle of r = 1 share one weight. Returns the groups and the statements between groups, in x_g = |g| w_g (uniform stays uniform)."""
    M = reach(S, n); g = []; lab = {}
    for k in range(n):
        if k in zero or k in lab: continue
        c = [j for j in range(n) if M[k, j] and M[j, k]]; [lab.__setitem__(j, len(g)) for j in c]; g.append(c)
    B = np.zeros((max(1, len(S)), len(g))); i = 0
    for a, b, r in S:
        if a in zero or b in zero or lab[a] == lab[b]: continue
        B[i, lab[a]] = 1 / len(g[lab[a]]); B[i, lab[b]] = -r / len(g[lab[b]]); i += 1
    return g, B
def sample(problems, n, M, rng, thin=20, burn=300):
    """problems: list of (groups, B). Uniform weight samples (len, M, n), batched over problems of equal size."""
    out = np.zeros((len(problems), M, n)); size = [len(g) for g, _ in problems]
    for d in sorted(set(size)):
        ix = [i for i, s in enumerate(size) if s == d]
        if d == 1: X = np.ones((len(ix), M, 1))
        else:
            c = max(problems[i][1].shape[0] for i in ix); B = np.zeros((len(ix), c, d))
            for j, i in enumerate(ix): B[j, :len(problems[i][1])] = problems[i][1]
            X = R.chain(B, R.interior(B), M, burn, thin, rng)
        for j, i in enumerate(ix):
            for q, c in enumerate(problems[i][0]): out[i][:, c] = X[j, :, [q]].T / len(c)
    return out
def weights(users, n, M=1000, rng=None, how="repair"):
    """users: list of statement lists. how: 'repair' (recommended), 'literal' (use the set as it stands) or 'discard' (contradictory users count as silent). Returns samples (users, M, n) and the status of each user."""
    rng = rng or np.random.default_rng(0); st = [check(S, n) for S in users]; prob, own = [], []
    for u, S in enumerate(users):
        if st[u] != "contradictory" or how == "repair": v = [reduce(T, n) for T in (repairs(S, n) if st[u] == "contradictory" else [S])]
        elif how == "discard": v = [reduce([], n)]
        else:
            H = reach(S, n); z = {k for a, _, _ in contradictions(S, n) for k in range(n) if H[a, k]}      # weights forced to zero
            if len(z) == n: st[u] = "empty"; v = [reduce([], n)]
            else: v = [reduce(S, n, z)]
        prob += v; own += [u] * len(v)
    X = sample(prob, n, M, rng); own = np.array(own); W = np.empty((len(users), M, n))
    for u in range(len(users)):
        ix = np.where(own == u)[0]; W[u] = X[ix[0]] if len(ix) == 1 else X[ix][np.arange(M) % len(ix), np.arange(M)]          # equal share for each repair
    return W, st

def rank(net, Z, S, k=-1, tau=0., M=1000, seed=0):
    """Deployment: normalised QoS Z (m x n), statements S, optional SLA (k, tau). Best service first."""
    n = Z.shape[1]; W, st = weights([S], n, M, np.random.default_rng(seed)); w = W[0].mean(0); s = (net.value(P.t32(Z)).double().detach().numpy() * w).sum(-1); v = Z[:, k] < tau if k >= 0 else np.zeros(len(Z), bool)
    return dict(order=np.lexsort((-s, v)), score=s, violates=v, weights=w, status=st[0], ask_again=on_cycle(S, n) if st[0] == "contradictory" else [], sla_met_by_any=bool((~v).any()))

def difficult(D, seed, data, fn):
    te = D["te"]; U = te["U"]; n = te["Z"].shape[-1]; rng = np.random.default_rng(70_000 + seed); net, _ = P.fit(D, seed, P.MODELS[P.PEA]); S0 = [to_list(a) for a in U["A"]]; rows = []
    both = lambda r: [S + [(S[0][1], S[0][0], r)] for S in S0]; eq = [[(S[0][0], S[0][1], 1.)] + S[1:] + [(S[0][1], S[0][0], 1.)] for S in S0]
    flip = lambda p: [[(b, a, r) if f else (a, b, r) for (a, b, r), f in zip(S, rng.random(len(S)) < p)] for S in S0]
    for lab, S, how in [("as stated", S0, "repair"), ("no statement", [[] for _ in S0], "repair"), ("first statement", [S[:1] for S in S0], "repair"), ("first two", [S[:2] for S in S0], "repair"), ("both ways, r=1", eq, "repair"), ("contradiction, repair", both(1.5), "repair"), ("contradiction, literal", both(1.5), "literal"), ("contradiction, discard", both(1.5), "discard")] + [(f"reversed {p}", flip(p), "repair") for p in (.1, .2, .3)]:
        W, st = weights(S, n, 1000, rng, how); w = W.mean(1); V = dict(U, W=W, wbar=w); sc = {P.PEA: P.score_net(net, D, "te", wbar=w), "SMAA-2": P.smaa2(te["Z"], W), "SAW": P.saw(te["Z"], w), "BWM": P.saw(te["Z"], P.bwm_weights(np.maximum(w, 1e-6)))}
        st = pd.Series(st); rows.append(dict(seed=seed, data=data, condition=lab, contradictory=(st == "contradictory").mean(), equal=(st == "equal").mean(), empty=(st == "empty").mean(), **{k: R.nd(s, te) for k, s in sc.items()}))
    pd.DataFrame(rows).to_csv(fn, index=False)

def interactions(q, seed, fn):
    base = [(1, 0, 1), (3, 7, 1), (2, 4, 1), (1, 4, 1), (1, 3, -1), (0, 7, -1), (5, 6, -1)]; rng = np.random.default_rng(80_000 + seed); allp = list(itertools.combinations(range(9), 2)); sg = lambda: int(rng.choice([-1, 1])); orig = P.choquet9; rows = []
    def make(pairs, h):
        d = np.maximum(1, np.bincount([x for i, j, _ in pairs for x in (i, j)], minlength=9))
        def f(Z, w):
            v = Z ** P.GAMMAS["main"]; u = np.einsum("nmk,nk->nm", v, w)
            for i, j, s in pairs: u = u - h * s * np.minimum(w[:, i] / d[i], w[:, j] / d[j])[:, None] * np.abs(v[..., i] - v[..., j])
            return u
        return f
    for lab, pairs, h in (("chosen", base, 1.), ("signs reversed", [(i, j, -s) for i, j, s in base], 1.), ("random signs", [(i, j, sg()) for i, j, _ in base], 1.), ("random pairs", [(*allp[x], sg()) for x in rng.choice(36, 7, replace=False)], 1.), ("half strength", base, .5), ("none", base, 0.)):
        P.choquet9 = make(pairs, h); D = P.make_data(q, seed, P.CFG, "interacting"); te = D["te"]; net, _ = P.fit(D, seed, P.MODELS[P.PEA]); add = P.saw(te["Z"] ** P.GAMMAS["main"], te["U"]["wstar"])
        rows.append(dict(seed=seed, structure=lab, top_changes=((te["Y"]).argmax(1) != (add - te["V"]).argmax(1)).mean(), **{P.PEA: R.nd(P.score_net(net, D, "te"), te), "SMAA-2": R.nd(P.smaa2(te["Z"], te["U"]["W"]), te), "BWM": R.nd(P.saw(te["Z"], P.bwm_weights(te["U"]["wbar"])), te)}))
    P.choquet9 = orig; pd.DataFrame(rows).to_csv(fn, index=False)

def main(p, folder="results", ws="."):
    q = P.load_qws("qws.csv"); w = P.load_wsdream(ws); f = folder + "/preferences/"; os.makedirs(f, exist_ok=True)
    for s in range(p, 10, 2):
        P.use_qws()
        if not os.path.exists(f + f"interactions_seed{s}.csv"): interactions(q, s, f + f"interactions_seed{s}.csv")
        if not os.path.exists(f + f"qws_seed{s}.csv"): difficult(P.make_data(q, s, P.CFG, "main"), s, "qws", f + f"qws_seed{s}.csv")
        P.use_wsdream()
        if not os.path.exists(f + f"ws_seed{s}.csv"): difficult(P.make_data(w, s, P.CFG, "main"), s, "ws", f + f"ws_seed{s}.csv")
        P.use_qws(); print("preferences seed", s, flush=True)
if __name__ == "__main__": main(int(sys.argv[1]), ws=sys.argv[2])
