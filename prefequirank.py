"""PrefEquiRank: preference-aware, permutation-equivariant learning to rank for cloud service selection.

One file with everything: data, simulated users, established methods, models, training, evaluation and all experiments.
The number of criteria is a module-level setting: 9 for QWS (default), 6 after use_wsdream(). Use as `import prefequirank as P`.
"""
import os, time, math, glob, warnings
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, lightgbm as lgb
from scipy.optimize import linprog
torch.set_num_threads(int(os.environ.get("P2_THREADS", "2")))

# ---------------------------------------------------------------- settings
CRIT = ["ResponseTime", "Availability", "Throughput", "Successability", "Reliability", "Compliance", "BestPractices", "Latency", "Documentation"]
COST = np.array([1, 0, 0, 0, 0, 0, 0, 1, 0], bool)      # lower is better
LOGS = np.array([1, 0, 1, 0, 0, 0, 0, 1, 0], bool)      # heavy-tailed, log1p
N = len(CRIT)
GAMMAS = {"main": np.array([0.5, 3.0, 0.5, 3.0, 2.0, 2.0, 1.0, 0.5, 0.5]), "linear": np.ones(9)}   # hidden value functions v_k(z) = z**gamma_k
NST = (2, 6)                                            # 2 to 5 pairwise statements per user

CFG = dict(m=20,                                          # candidate services per list
           M=200,                                         # weight samples per user
           n_train=3000, n_val=500, n_test=500, p_sla=0.5,  # simulated users; share with an SLA
           T=0.05, lr=3e-3, batch=64, epochs=60, patience=10)

# ---------------------------------------------------------------- data

def load_qws(path):
    d = pd.read_csv(path, encoding="latin-1")
    d.columns = [c.strip() for c in d.columns]
    host = d["WSDLAddress"].astype(str).str.extract(r"://([^/:]+)")[0].fillna("unknown")
    d["Host"] = host.str.lower().str.replace(r"^www\.", "", regex=True)
    return d

def host_split(d, rng, frac=(0.70, 0.15, 0.15)):
    """Random split into pools that share no host; each pool within 2% of its target size."""
    size = d["Host"].value_counts()
    cap = {"test": frac[2] * len(d), "val": frac[1] * len(d)}
    n = {"test": 0, "val": 0}; where = {}
    for h in rng.permutation(size.index.to_numpy()):
        for part in ("test", "val"):
            if n[part] + size[h] <= cap[part] * 1.02:
                where[h] = part; n[part] += size[h]; break
        else:
            where[h] = "train"
    part = d["Host"].map(where).to_numpy()
    return {k: np.where(part == k)[0] for k in ("train", "val", "test")}

class Preprocess:
    """log1p -> winsorise (1st/99th pct) -> min-max with cost criteria flipped; fitted on train."""
    def fit(self, X):
        X = self._log(X)
        self.lo, self.hi = np.percentile(X, 1, axis=0), np.percentile(X, 99, axis=0)
        return self
    def _log(self, X):
        X = X.astype(float).copy(); X[:, LOGS] = np.log1p(X[:, LOGS]); return X
    def transform(self, X):
        z = (np.clip(self._log(X), self.lo, self.hi) - self.lo) / (self.hi - self.lo)
        z[:, COST] = 1 - z[:, COST]
        return z

# ---------------------------------------------------------------- simulated users with incomplete preferences

def hit_and_run(A, w, steps, rng, keep_every=None):
    """Batched hit-and-run on {w>=0, sum w=1, A w>=0}. A:(n,c,9), w:(n,9) feasible start."""
    out = []
    for t in range(1, steps + 1):
        d = rng.standard_normal(w.shape); d -= d.mean(1, keepdims=True)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        g = np.concatenate([w, np.einsum("nck,nk->nc", A, w)], 1)     # slacks, all >= 0
        s = np.concatenate([d, np.einsum("nck,nk->nc", A, d)], 1)     # their slope along d
        with np.errstate(divide="ignore", invalid="ignore"):
            r = -g / s
        hi = np.where(s < -1e-12, r, np.inf).min(1); lo = np.where(s > 1e-12, r, -np.inf).max(1)
        w = w + (lo + (hi - lo) * rng.random(len(w)))[:, None] * d
        w = np.maximum(w, 0); w /= w.sum(1, keepdims=True)
        if keep_every and t % keep_every == 0: out.append(w)
    return w, (np.stack(out, 1) if out else None)

def make_users(n, Ztrain, rng, M, p_sla):
    w0 = rng.dirichlet(np.ones(N), n)            # only used to make the judgements consistent
    A = np.zeros((n, max(5, NST[1] - 1), N)); pairs = [(i, j) for i in range(N) for j in range(i + 1, N)]
    for u in range(n):
        for c, idx in enumerate(rng.choice(len(pairs), rng.integers(*NST), replace=False)):
            i, j = pairs[idx]
            if w0[u, i] < w0[u, j]: i, j = j, i
            strong = w0[u, i] >= 1.5 * w0[u, j] and rng.random() < 0.3
            A[u, c, i], A[u, c, j] = 1.0, -(1.5 if strong else 1.0)
    w, _ = hit_and_run(A, w0, 300, rng)
    w, W = hit_and_run(A, w, 20 * M, rng, keep_every=20)
    wstar, _ = hit_and_run(A, w, 300, rng)
    k = np.where(rng.random(n) < p_sla, rng.integers(0, N, n), -1)
    tau = np.array([np.quantile(Ztrain[:, kk], rng.uniform(0.1, 0.4)) if kk >= 0 else 0.0 for kk in k])
    return dict(A=A, W=W.astype(np.float32), wbar=W.mean(1), wstar=wstar, k=k, tau=tau)

def pvec(U, wbar=None):
    """Visible preference vector: centroid weights | SLA one-hot | SLA threshold (27 values)."""
    n = len(U["k"]); oh = np.zeros((n, N)); has = U["k"] >= 0
    oh[np.where(has)[0], U["k"][has]] = 1
    return np.concatenate([U["wbar"] if wbar is None else wbar, oh, oh * U["tau"][:, None]], 1)

def violations(Z, U):
    has = U["k"] >= 0
    zk = np.take_along_axis(Z, np.maximum(U["k"], 0)[:, None, None].repeat(Z.shape[1], 1), 2)[..., 0]
    return has[:, None] & (zk < U["tau"][:, None] - 1e-12)

def choquet9(Z, w):
    """Interacting setting (QWS): U = sum_k w_k v_k - 1/2 sum_{j<k} I_jk |v_j - v_k| with I_jk = 2 s_jk min(w_j/d_j, w_k/d_k).
    Monotone because 1/2 sum_k |I_jk| <= w_j for every j."""
    v = Z ** GAMMAS["main"]; u = np.einsum("nmk,nk->nm", v, w); RT, AV, TH, SU, RE, CO, BP, LA, DO = range(9)
    P = [(AV, RT, 1), (SU, LA, 1), (TH, RE, 1), (AV, RE, 1), (AV, SU, -1), (RT, LA, -1), (CO, BP, -1)]
    d = np.maximum(1, np.bincount([x for i, j, _ in P for x in (i, j)], minlength=9))
    for i, j, s in P: u = u - s * np.minimum(w[:, i] / d[i], w[:, j] / d[j])[:, None] * np.abs(v[..., i] - v[..., j])
    return u

def utility(Z, U, target="main"):
    """Hidden utility: training label and evaluation only."""
    u = choquet9(Z, U["wstar"]) if target == "interacting" else np.einsum("nmk,nk->nm", Z ** GAMMAS[target], U["wstar"])
    return u - violations(Z, U)

def draw_lists(n, pool, m, rng):
    return pool[np.argsort(rng.random((n, len(pool))), axis=1)[:, :m]]

# ---------------------------------------------------------------- established methods

def saw(Z, w): return np.einsum("nmk,nk->nm", Z, w)

def topsis(Z, w):
    V = Z / np.sqrt((Z ** 2).sum(1, keepdims=True) + 1e-12) * w[:, None]
    dp = np.sqrt(((V - V.max(1, keepdims=True)) ** 2).sum(2))
    dn = np.sqrt(((V - V.min(1, keepdims=True)) ** 2).sum(2))
    return dn / (dp + dn + 1e-12)

def vikor(Z, w, v=0.5):
    hi, lo = Z.max(1, keepdims=True), Z.min(1, keepdims=True)
    D = (hi - Z) / (hi - lo + 1e-12) * w[:, None]; S, R = D.sum(2), D.max(2)
    f = lambda x: (x - x.min(1, keepdims=True)) / (np.ptp(x, axis=1)[:, None] + 1e-12)
    return -(v * f(S) + (1 - v) * f(R))

def smaa2(Z, W):
    """Holistic acceptability: rank-acceptability indices weighted by rank-order-centroid weights."""
    m = Z.shape[1]; roc = np.array([sum(1 / r for r in range(j, m + 1)) / m for j in range(1, m + 1)])
    S = np.einsum("nmk,nsk->nsm", Z, W)
    return roc[(-S).argsort(2).argsort(2)].mean(1)

def bwm_weights(wbar):
    """Linear best-worst method, one small LP per user."""
    out = np.zeros_like(wbar)
    for u, w in enumerate(wbar):
        b, l = w.argmax(), w.argmin(); aB = np.clip(np.rint(w[b] / w), 1, 9); aW = np.clip(np.rint(w / w[l]), 1, 9)
        rows = []
        for j in range(N):
            for (p, q, a) in ((b, j, aB[j]), (j, l, aW[j])):
                if p == q: continue
                for s in (1, -1):
                    r = np.zeros(N + 1); r[p] += s; r[q] -= s * a; r[-1] = -1; rows.append(r)
        res = linprog(np.r_[np.zeros(N), 1], A_ub=np.array(rows), b_ub=np.zeros(len(rows)),
                      A_eq=np.r_[np.ones(N), 0][None], b_eq=[1], bounds=[(0, None)] * (N + 1), method="highs")
        out[u] = res.x[:N]
    return out

HQ = (.25, .5, .75)
def hesitant_sets(wbar, W):
    """Best, worst and the hesitant judgements h_Bj (best over j) and h_jW (j over worst) on the 1-9 scale: (n,9,3)."""
    n = np.arange(len(wbar)); b, l = wbar.argmax(1), wbar.argmin(1); W = np.maximum(W.astype(float), 1e-9)
    f = lambda R: np.clip(np.rint(np.quantile(R, HQ, axis=1)), 1, 9).transpose(1, 2, 0)
    return b, l, f(W[n, :, b][:, :, None] / W), f(W / W[n, :, l][:, :, None])

def hfbwm_weights(wbar, W, grid=241, iters=35):
    """min sum_j s_j  with  |w_B/(w_B+w_j) - g_Bj| <= s_j  and  |w_j/(w_j+w_W) - g_jW| <= s_j, g = h/(1+h),
    one element chosen per hesitant set. For a fixed t = w_W/w_B every criterion can be solved separately, so t is searched on a grid."""
    b, l, HB, HW = hesitant_sets(wbar, W); n = len(wbar); ts = np.exp(np.linspace(np.log(1 / 12), 0, grid)); out = np.zeros_like(wbar)
    for i in range(0, n, 50):                                   # chunks keep the memory use small
        k = slice(i, i + 50); hb, hw = HB[k][:, None, :, :, None], HW[k][:, None, :, None, :]; t = ts[None, :, None, None, None]
        x1, x2 = 1 / hb, t * hw; x1, x2 = np.broadcast_arrays(x1, x2); lo, hi = np.minimum(x1, x2), np.maximum(x1, x2)
        d1 = lambda x: np.abs(1 / (1 + x) - hb / (1 + hb)); d2 = lambda x: np.abs(x / (x + t) - hw / (1 + hw)); up = x1 <= x2
        for _ in range(iters):                                  # the two deviations cross once between x1 and x2
            m = (lo + hi) / 2; g = np.where(up, d1(m) - d2(m), d2(m) - d1(m)) < 0; lo, hi = np.where(g, m, lo), np.where(g, hi, m)
        x = (lo + hi) / 2; v = np.maximum(d1(x), d2(x)); sh = v.shape; v, x = v.reshape(*sh[:3], 9), x.reshape(*sh[:3], 9)
        c = v.argmin(3)[..., None]; v, x = np.take_along_axis(v, c, 3)[..., 0], np.take_along_axis(x, c, 3)[..., 0]        # (users, t, 9)
        r = np.arange(v.shape[0]); v[r, :, b[k]] = 0; v[r, :, l[k]] = np.abs(1 / (1 + ts)[None, :, None] - (HB[k][r, l[k]] / (1 + HB[k][r, l[k]]))[:, None]).min(2)
        x[r, :, b[k]] = 1; x[r, :, l[k]] = ts; J = v.sum(2); tie = J <= J.min(1, keepdims=True) + 1e-9
        w = x / x.sum(2, keepdims=True); out[k] = (w * tie[..., None]).sum(1) / tie.sum(1)[:, None]                        # average tied optima
    return out

def fuzzy_pre(Z, q):
    V = np.stack([np.clip(Z - .1, 0, 1), Z, np.clip(Z + .1, 0, 1)], -1) * q[:, None]; dp = np.sqrt(((V - 1) ** 2).mean(-1)).sum(-1); dn = np.sqrt((V ** 2).mean(-1)).sum(-1); return dn / (dp + dn)

def user_pre(U):
    q = np.quantile(U["W"], [.1, .5, .9], axis=1).transpose(1, 2, 0); return dict(b=bwm_weights(U["wbar"]), h=hfbwm_weights(U["wbar"], U["W"]), q=q / q[:, :, 2].max(1)[:, None, None])

def score_trad(Z, U, p):
    w = U["wbar"]; return {"TOPSIS": topsis(Z, w), "VIKOR": vikor(Z, w), "HFBWM": saw(Z, p["h"]), "Fuzzy TOPSIS": fuzzy_pre(Z, p["q"]), "BWM": saw(Z, p["b"]), "SAW": saw(Z, w), "SMAA-2": smaa2(Z, U["W"])}

# ---------------------------------------------------------------- models

def mlp(*d):
    L = []
    for a, b in zip(d[:-1], d[1:]): L += [nn.Linear(a, b), nn.SiLU()]
    return nn.Sequential(*L[:-1])

def rot(phi, theta, omega):
    c, s = torch.cos(theta / 2), torch.sin(theta / 2)
    e = lambda a: torch.polar(torch.ones_like(a), a)
    return torch.stack([torch.stack([e(-(phi + omega) / 2) * c, -e((phi - omega) / 2) * s]),
                        torch.stack([e(-(phi - omega) / 2) * s, e((phi + omega) / 2) * c])])

class QuantumLayer(nn.Module):
    """Angle (or amplitude) encoding -> StronglyEntanglingLayers -> <Z_j> on every qubit."""
    def __init__(self, q=4, layers=2, encoding="angle"):
        super().__init__(); self.q, self.L, self.enc = q, layers, encoding
        self.theta = nn.Parameter(2 * math.pi * torch.rand(layers, q, 3))
        D = 2 ** q; idx = torch.arange(D)
        bit = lambda j: (idx >> (q - 1 - j)) & 1                       # wire 0 = most significant bit
        self.register_buffer("Zs", torch.stack([1.0 - 2 * bit(j) for j in range(q)], 1).float())
        perms = []
        for l in range(layers):
            r = l % (q - 1) + 1; p = idx.clone()
            for i in range(q):                                          # CNOT(i -> i+r), applied in order
                t = (i + r) % q; src = idx ^ (bit(i) << (q - 1 - t)); p = p[src]
            perms.append(p)
        self.register_buffer("perm", torch.stack(perms))
        self.n_in = q if encoding == "angle" else D
    def unitary(self):
        U = None
        for l in range(self.L):
            K = rot(*self.theta[l, 0])
            for j in range(1, self.q): K = torch.kron(K, rot(*self.theta[l, j]))
            U = (K if U is None else K @ U)[self.perm[l]]
        return U
    def forward(self, a):
        if self.enc == "angle":
            psi = torch.ones_like(a[:, :1])
            for j in range(self.q):
                v = torch.stack([torch.cos(a[:, j] / 2), torch.sin(a[:, j] / 2)], 1)
                psi = (psi[:, :, None] * v[:, None, :]).flatten(1)
        else:
            psi = a / (a.norm(dim=1, keepdim=True) + 1e-8)
        amp = psi.to(torch.complex64) @ self.unitary().T
        return (amp.real ** 2 + amp.imag ** 2) @ self.Zs

class Bottleneck(nn.Module):
    """Classical control, d * tanh(W a + b): 24 parameters for q=4, the same as the 2-layer VQC."""
    def __init__(self, q=4):
        super().__init__(); self.lin = nn.Linear(q, q); self.d = nn.Parameter(torch.ones(q)); self.n_in = q
    def forward(self, a): return self.d * torch.tanh(self.lin(a))

class PrefEquiRank(nn.Module):
    def __init__(self, head="classical", q=4, layers=2, pref=True, ctx=True, prior=True, encoding="angle", T=0.05):
        super().__init__(); self.pref, self.ctx, self.prior, self.T, self.enc = pref, ctx, prior, T, encoding
        self.phi = nn.Sequential(mlp(N, 32, 32), nn.SiLU())
        self.rho = nn.Sequential(mlp(3 * N, 32, 16), nn.SiLU())
        self.layer = QuantumLayer(q, layers, encoding) if head == "quantum" else Bottleneck(q) if head == "classical" else nn.Identity()
        self.psi = mlp(32 + 32 + 16, 32, getattr(self.layer, "n_in", q))
        self.g = nn.Linear(q, 1); nn.init.normal_(self.g.weight, std=0.01); nn.init.zeros_(self.g.bias)
        self.alpha = nn.Parameter(torch.tensor(1.0))
    def forward(self, Z, p, V, Zin=None):
        n, m, _ = Z.shape; h = self.phi(Z if Zin is None else Zin)
        c = h.mean(1, keepdim=True).expand(-1, m, -1) * float(self.ctx)
        r = self.rho(p * float(self.pref))[:, None].expand(-1, m, -1)
        a = self.psi(torch.cat([h, c, r], 2)).flatten(0, 1)
        a = math.pi * torch.tanh(a) if self.enc == "angle" else a
        s = self.g(self.layer(a)).view(n, m)
        if self.prior: s = s + self.alpha * (Z * p[:, None, :N]).sum(2)
        return (s - V) / self.T

class ListMLP(nn.Module):
    """Plain MLP over the concatenated list: NOT equivariant, fixed list length."""
    def __init__(self, m=20, d=128, T=0.05):
        super().__init__(); self.T = T; self.f = mlp(m * N + 3 * N, d, 64, m)
    def forward(self, Z, p, V, Zin=None): return (self.f(torch.cat([Z.flatten(1), p], 1)) - V) / self.T

class AdditiveValue(nn.Module):
    """UTA-style additive value model: SAW with one learned monotone piecewise-linear v_k per criterion.
    No network, 54 parameters. It is the simplest model that can learn non-linear values from the labels."""
    def __init__(self, knots=6, T=0.05):
        super().__init__(); self.T, self.K = T, knots
        self.raw = nn.Parameter(torch.full((N, knots), math.log(math.e - 1)))       # slopes = softplus(raw)
    def value(self, Z):
        s = F.softplus(self.raw) / self.K; e = torch.arange(self.K) / self.K
        return (torch.clamp((Z[..., None] - e) * self.K, 0, 1) * s).sum(-1)
    def forward(self, Z, p, V, Zin=None): return ((self.value(Z) * p[:, None, :N]).sum(2) - V) / self.T

def t32(x): return torch.as_tensor(np.asarray(x), dtype=torch.float32)

def check_against_pennylane(q=4, layers=2, n=16):
    import pennylane as qml
    net = QuantumLayer(q, layers); a = (torch.rand(n, q) - 0.5) * 2 * math.pi
    dev = qml.device("default.qubit", wires=q)
    @qml.qnode(dev, interface="torch")
    def circ(x, th):
        qml.AngleEmbedding(x, wires=range(q), rotation="Y"); qml.StronglyEntanglingLayers(th, wires=range(q))
        return [qml.expval(qml.PauliZ(j)) for j in range(q)]
    ref = torch.stack([torch.stack(list(circ(x, net.theta))) for x in a]).float()
    return float((net(a) - ref).abs().max())

TRAD = ["TOPSIS", "VIKOR", "HFBWM", "Fuzzy TOPSIS", "BWM", "SAW", "SMAA-2"]
PE, PEA, PEQ, LM = "PrefEquiRank", "PrefEquiRank-A (additive)", "PrefEquiRank-Q (quantum layer)", "LambdaMART"
ORDER = TRAD + [PE, PEA, PEQ, LM]
MODELS = {PEQ: lambda: PrefEquiRank(head="quantum"), PE: lambda: PrefEquiRank(head="classical"), PEA: lambda: AdditiveValue()}

# ---------------------------------------------------------------- training and metrics

def train_net(net, D, cfg, seed, fixed_lists=False):
    """ListNet training with Adam and early stopping on validation NDCG@5."""
    rng = np.random.default_rng(10_000 + seed); opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    U, Ztr, tgt = D["Utr"], D["Z"], D["target"]; n = len(U["k"]); P = t32(pvec(U)); t0 = time.time()
    best, state, wait = -1, None, 0; idx = draw_lists(n, D["pool"]["train"], cfg["m"], rng)
    for ep in range(cfg["epochs"]):
        if ep and not fixed_lists: idx = draw_lists(n, D["pool"]["train"], cfg["m"], rng)
        Zl = Ztr[idx]; Y = torch.softmax(t32(utility(Zl, U, tgt)) / cfg["T"], 1); V = t32(violations(Zl, U)); Zt = t32(Zl)
        net.train()
        for b in np.array_split(rng.permutation(n), max(1, n // cfg["batch"])):
            loss = -(Y[b] * torch.log_softmax(net(Zt[b], P[b], V[b]), 1)).sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        v = ndcg(score_net(net, D, "va"), D["va"]["rel"], 5).mean()
        if v > best + 1e-5: best, state, wait = v, {k: x.clone() for k, x in net.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= cfg["patience"]: break
    net.load_state_dict(state); return dict(train_s=time.time() - t0, epochs=ep + 1, params=sum(p.numel() for p in net.parameters()))

@torch.no_grad()
def score_net(net, D, part, Z=None, wbar=None, V=None, idx=None):
    S = D[part]; net.eval(); idx = S["idx"] if idx is None else idx
    Z = S["Z"] if Z is None else Z; V = S["V"] if V is None else V
    return net(t32(Z), t32(pvec(S["U"], wbar)), t32(V)).double().detach().numpy()

def gbm_features(Z, U, wbar=None):
    """Same information as the networks, plus the helpful products w*z and the SAW score."""
    p = pvec(U, wbar); wz = Z * p[:, None, :N]
    return np.concatenate([Z, wz, wz.sum(2, keepdims=True), np.repeat(p[:, None], Z.shape[1], 1)], 2).reshape(-1, 5 * N + 1)

def train_gbm(D, cfg, seed, kind):
    rng = np.random.default_rng(20_000 + seed); U = D["Utr"]; t0 = time.time(); va = D["va"]
    Z = D["Z"][draw_lists(len(U["k"]), D["pool"]["train"], cfg["m"], rng)]; y = utility(Z, U, D["target"]); V = violations(Z, U)
    X, Xv = gbm_features(Z, U), gbm_features(va["Z"], va["U"]); best = None
    if kind == "rank":
        lab, labv, extra = relevance(y, V), va["rel"], dict(objective="lambdarank", eval_at=[5], metric="ndcg")
        g, gv = np.full(len(Z), cfg["m"]), np.full(len(va["Z"]), cfg["m"])
    else:                                  # SLA violators are handled by the common rule, so learn y + V
        lab, labv, extra, g, gv = y + V, va["Y"] + va["V"], dict(objective="regression", metric="l2"), None, None
    for leaves in (15, 63):                # small grid, chosen on validation NDCG@5
        ds = lgb.Dataset(X, lab.ravel(), group=g); dv = lgb.Dataset(Xv, labv.ravel(), group=gv, reference=ds)
        mdl = lgb.train(dict(extra, learning_rate=0.05, num_leaves=leaves, min_data_in_leaf=40, verbose=-1, seed=seed,
                             num_threads=torch.get_num_threads()), ds, 600, valid_sets=[dv], callbacks=[lgb.early_stopping(40, verbose=False)])
        v = ndcg(mdl.predict(Xv).reshape(va["V"].shape) - 1e3 * va["V"], va["rel"], 5).mean()
        if best is None or v > best[0]: best = (v, mdl)
    return best[1], dict(train_s=time.time() - t0, epochs=best[1].best_iteration, params=np.nan)

def relevance(Y, V):
    """Graded relevance 0-4 from utility quintiles inside each list; SLA violators get 0."""
    r = Y.argsort(1).argsort(1); return np.where(V, 0, r * 5 // Y.shape[1])

def ndcg(S, rel, k):
    g = 2.0 ** rel - 1; d = 1 / np.log2(np.arange(2, k + 2))
    top = np.take_along_axis(g, (-S).argsort(1, kind="stable")[:, :k], 1); ideal = -np.sort(-g, 1)[:, :k]
    return (top * d).sum(1) / np.maximum((ideal * d).sum(1), 1e-12)

def kendall(A, B):
    """Kendall tau-b, vectorised over lists."""
    i, j = np.triu_indices(A.shape[1], 1); a, b = np.sign(A[:, i] - A[:, j]), np.sign(B[:, i] - B[:, j])
    return (a * b).sum(1) / np.sqrt(np.maximum((a != 0).sum(1) * (b != 0).sum(1), 1))

def regret(S, Y, V):
    """(best utility - utility of the chosen service) / utility range of the feasible services."""
    n = np.arange(len(S)); Yf = np.where(V, np.nan, Y); ok = (~V).sum(1) >= 2
    hi, lo = np.nanmax(np.where(ok[:, None], Yf, 0), 1), np.nanmin(np.where(ok[:, None], Yf, 0), 1)
    return np.where(ok, (hi - Y[n, S.argmax(1)]) / np.maximum(hi - lo, 1e-12), np.nan)

def evaluate(S, part):
    Y, V, rel = part["Y"], part["V"], part["rel"]
    return dict(ndcg5=ndcg(S, rel, 5), kendall=kendall(S, Y), top1=(S.argmax(1) == Y.argmax(1)).astype(float), regret=regret(S, Y, V))

def make_data(d, seed, cfg, target="main", n_train=None):
    rng = np.random.default_rng(seed); X = d[CRIT].to_numpy(float); pool = host_split(d, rng)
    Z = Preprocess().fit(X[pool["train"]]).transform(X); D = dict(Z=Z, pool=pool, target=target)
    D["Utr"] = make_users(cfg["n_train"], Z[pool["train"]], rng, cfg["M"], cfg["p_sla"])
    for part, key, n in (("va", "val", cfg["n_val"]), ("te", "test", cfg["n_test"])):
        U = make_users(n, Z[pool["train"]], rng, cfg["M"], cfg["p_sla"]); idx = draw_lists(n, pool[key], cfg["m"], rng)
        Zl = Z[idx]; Y, V = utility(Zl, U, target), violations(Zl, U); D[part] = dict(U=U, idx=idx, Z=Zl, Y=Y, V=V, rel=relevance(Y, V))
    return D

# ---------------------------------------------------------------- WS-DREAM dataset 1

def load_wsdream(folder="."):
    f = lambda n: os.path.join(folder, n)
    RT_, TP_ = np.loadtxt(f("rtMatrix.txt")), np.loadtxt(f("tpMatrix.txt")); assert RT_.shape == TP_.shape == (339, 5825)
    prov = pd.read_csv(f("ws_providers.csv"))["provider"].astype(str).to_numpy(); net = pd.read_csv(f("ws_users.csv"))["network"].astype(str).to_numpy()
    return np.where(RT_ > 0, RT_, np.nan), np.where(TP_ > 0, TP_, np.nan), prov, net

def loo_quantiles(A, qs):
    """Quantiles of each column with the row's own value left out: (len(qs), users, services)."""
    R, S = A.shape; o = np.argsort(A, 0); B = np.take_along_axis(A, o, 0); rank = np.empty_like(o); np.put_along_axis(rank, o, np.arange(R)[:, None], 0)
    n = np.isfinite(A).sum(0)[None] - np.isfinite(A); out = np.full((len(qs), R, S), np.nan); B = np.vstack([B, np.full((1, S), np.nan)])
    at = lambda i: np.take_along_axis(B, np.clip(i + (i >= rank), 0, R), 0)
    for j, q in enumerate(qs):
        h = np.maximum(n - 1, 0) * q; lo = np.floor(h).astype(int); hi = np.minimum(lo + 1, np.maximum(n - 1, 0)); a, b = at(lo), at(hi); out[j] = np.where(n > 0, a + (h - lo) * (b - a), np.nan)
    return out

def ws_criteria(RT_, TP_, min_obs=10):
    """(users, services, 6): own RT and TP; from the other rows of these matrices: availability, RT p95, RT spread, TP spread."""
    ok = np.isfinite(RT_); n = ok.sum(0)[None] - ok; q = loo_quantiles(RT_, (.25, .5, .75, .95)); t = loo_quantiles(TP_, (.25, .5, .75))
    X = np.stack([RT_, TP_, n / (len(RT_) - 1), q[3], (q[2] - q[0]) / q[1], (t[2] - t[0]) / t[1]], -1); X[n < min_obs] = np.nan; X[~np.isfinite(X).all(-1)] = np.nan
    return X

def ws_split(d, seed, strict=True):
    """Users and services of the three parts. strict: users are split by network, otherwise one by one."""
    RT_, TP_, prov, net = d; rng = np.random.default_rng(seed); sp = host_split(pd.DataFrame({"Host": prov}), rng); R = len(RT_)
    if strict: us = host_split(pd.DataFrame({"Host": net}), rng)
    else: ur = rng.permutation(R); a, b = round(.7 * R), round(.85 * R); us = dict(train=ur[:a], val=ur[a:b], test=ur[b:])
    return us, sp, rng

def ws_part_criteria(d, us, sp, strict=True):
    """Raw criteria for all pairs that belong to one part. strict: every number comes from the users of that part only."""
    RT_, TP_ = d[:2]; X = np.full((*RT_.shape, 6), np.nan); full = None if strict else ws_criteria(RT_, TP_)
    for k in us: ix = np.ix_(us[k], sp[k]); X[ix] = ws_criteria(RT_[ix], TP_[ix]) if strict else full[ix]
    return X

def use_wsdream(strict=True):
    """Switch the pipeline from the nine QWS criteria to the six WS-DREAM criteria."""
    global N, CRIT, COST, LOGS, GAMMAS, draw_lists, make_data
    CRIT = ["ResponseTime", "Throughput", "Availability", "RT_p95", "RT_spread", "TP_spread"]; N = 6
    COST = np.array([1, 0, 0, 1, 1, 1], bool); LOGS = np.array([1, 1, 0, 1, 1, 1], bool)
    GAMMAS = {"main": np.array([.5, .5, 3., .5, 2., 2.]), "linear": np.ones(6)}
    def draw_lists(n, pool, m, rng):
        out = np.empty((n, m), int)
        for i, r in enumerate(rng.integers(0, len(pool), n)): out[i] = rng.choice(pool[r], m, replace=False)
        return out
    def make_data(d, seed, cfg, target="main", n_train=None):
        us, sp, rng = ws_split(d, seed, strict); R, S = d[0].shape; X = ws_part_criteria(d, us, sp, strict).reshape(R * S, 6); ok = np.isfinite(X[:, 0]).reshape(R, S)
        pool = {k: [r * S + sp[k][ok[r, sp[k]]] for r in us[k]] for k in us}; pool = {k: [p for p in v if len(p) >= 2 * cfg["m"]] for k, v in pool.items()}
        tr = np.concatenate(pool["train"]); Z = Preprocess().fit(X[tr]).transform(np.nan_to_num(X)); D = dict(Z=Z, pool=pool, target=target)
        D["Utr"] = make_users(cfg["n_train"], Z[tr], rng, cfg["M"], cfg["p_sla"])
        for part, key, n in (("va", "val", cfg["n_val"]), ("te", "test", cfg["n_test"])):
            U = make_users(n, Z[tr], rng, cfg["M"], cfg["p_sla"]); idx = draw_lists(n, pool[key], cfg["m"], rng); Zl = Z[idx]; Y, V = utility(Zl, U, target), violations(Zl, U)
            D[part] = dict(U=U, idx=idx, Z=Zl, Y=Y, V=V, rel=relevance(Y, V))
        return D

def ws_subset(d, n, seed):
    """A random subset of n measurement users."""
    i = np.sort(np.random.default_rng(50_000 + 1000 * n + seed).permutation(len(d[0]))[:n]); return d[0][i], d[1][i], d[2], d[3][i]

_QWS = {k: globals()[k] for k in ("N", "CRIT", "COST", "LOGS", "GAMMAS", "draw_lists", "make_data")}
def use_qws(): globals().update(_QWS)

# ---------------------------------------------------------------- experiments (every run is saved, so an interrupted study resumes)

def fit(D, seed, mk, cfg=None): torch.manual_seed(seed); net = mk(); ex = train_net(net, D, cfg or CFG, seed); return net, ex

def run_all(d, seed, target, cfg, fn):
    """All eleven methods on the same lists."""
    if os.path.exists(fn): return
    t0 = time.time(); D = make_data(d, seed, cfg, target); te = D["te"]; U = te["U"]; rows = []
    def rec(k, S, sec=np.nan): r = pd.DataFrame(evaluate(S - 1e3 * te["V"], te)); r.insert(0, "method", k); r.insert(1, "seed", seed); r.insert(2, "list", np.arange(len(r))); r["train_s"] = sec; rows.append(r)
    for k, S in score_trad(te["Z"], U, user_pre(U)).items(): rec(k, S)
    mdl, ex = train_gbm(D, cfg, seed, "rank"); rec(LM, mdl.predict(gbm_features(te["Z"], U)).reshape(te["V"].shape), ex.get("train_s", np.nan))
    for k, mk in MODELS.items(): net, ex = fit(D, seed, mk, cfg); rec(k, score_net(net, D, "te"), ex.get("train_s", np.nan))
    os.makedirs(os.path.dirname(fn), exist_ok=True); pd.concat(rows).to_csv(fn, index=False); print(os.path.basename(fn), round(time.time() - t0), "s", flush=True)

SENS = [("curvature", t) for t in (0, .25, .5, .75, 1)] + [("statements", k) for k in (1, 3, 5, 8)] + [("list_size", m) for m in (10, 20, 40)]
def run_sens(d, seed, what, value, out):
    global NST; cfg, target, NST = dict(CFG), "main", (2, 6)
    if what == "curvature": target = f"curv{value}"; GAMMAS[target] = GAMMAS["main"] ** value
    if what == "statements": NST = (value, value + 1)
    if what == "list_size": cfg["m"] = value
    run_all(d, seed, target, cfg, f"{out}/{what}_{value}_seed{seed}.csv.gz"); NST = (2, 6)

def ws_run(d, cond, s, folder):
    """main / linear: paper. sub28, all_shared, strict113, strict226: other sets of users."""
    shared = cond in ("sub28", "all_shared"); use_wsdream(strict=not shared)
    e = ws_subset(d, 28, s) if cond == "sub28" else ws_subset(d, int(cond[6:]), s) if cond[:6] == "strict" else d
    run_all(e, s, "linear" if cond == "linear" else "main", CFG, f"{folder}/ws_{cond}_seed{s}.csv.gz")

def run_ablation(d, seed, fn):
    """QWS, non-linear: parts of the model, order of the list, personalisation, robustness, learned value functions."""
    if os.path.exists(fn + "_abl.csv"): return
    t0 = time.time(); D = make_data(d, seed, CFG); te = D["te"]; U = te["U"]; Z, V = te["Z"], te["V"]; n, m = V.shape; C = lambda **k: (lambda: PrefEquiRank(**{"head": "classical", **k})); f = lambda S: ndcg(S, te["rel"], 5).mean()
    specs = {"Full model": C(), "Without the multi-criteria prior": C(prior=False), "Without preference input to the network": C(pref=False), "Without list context": C(ctx=False), "Without the bottleneck layer": C(head="none"), "Plain network over the list (not equivariant)": lambda: ListMLP(CFG["m"])}
    pi = np.random.default_rng(seed).permutation(m); sh = np.roll(np.arange(n), 1); rows = []; per = {}; rob = []
    for k, mk in specs.items():
        net, _ = fit(D, seed, mk); S = score_net(net, D, "te") - 1e3 * V; Sp = score_net(net, D, "te", Z=Z[:, pi], V=V[:, pi]) - 1e3 * V[:, pi]
        rows.append(dict(seed=seed, variant=k, ndcg5=f(S), lists_changed_by_order=((S[:, pi].argsort(1) != Sp.argsort(1)).any(1)).mean()))
        if k == "Full model":
            o = score_net(net, D, "te", wbar=U["wbar"][sh]) - 1e3 * V; per = dict(seed=seed, own=f(S), other=f(o), top_changes=(S.argmax(1) != o.argmax(1)).mean(), tau=kendall(S, o).mean(), alpha=net.alpha.item()); Zt = t32(Z[:100]); C_ = []
            with torch.no_grad():
                for u in range(50): p = t32(np.repeat(pvec(U)[u][None], 100, 0)); C_.append((net(Zt, p, torch.zeros(100, m)) * net.T - net.alpha * (Zt * p[:, None, :N]).sum(2)).numpy())
            C_ = np.array(C_); C_ -= C_.mean(2, keepdims=True); per["common_share"] = 1 - ((C_ - C_.mean(0)) ** 2).sum() / (C_ ** 2).sum(); full = net
    score = {PE: lambda w: score_net(full, D, "te", wbar=w), "SAW": lambda w: saw(Z, w), "TOPSIS": lambda w: topsis(Z, w)}
    for k, g in score.items():
        S0 = g(U["wbar"]) - 1e3 * V; rng = np.random.default_rng(30_000 + seed); a = []
        for _ in range(5):
            w1 = .5 * U["wbar"] + .5 * U["W"][np.arange(n), rng.integers(0, U["W"].shape[1], n)]; S1 = g(w1) - 1e3 * V; a.append([kendall(S0, S1).mean(), np.nanmean(regret(S1, te["Y"], V))])
        rob.append(dict(seed=seed, method=k, tau=np.mean(a, 0)[0], regret=np.mean(a, 0)[1]))
    net, _ = fit(D, seed, AdditiveValue); g = np.linspace(0, 1, 41)
    with torch.no_grad(): v = net.value(t32(np.tile(g[:, None], N))).numpy()
    os.makedirs(os.path.dirname(fn), exist_ok=True); pd.DataFrame(v, columns=CRIT).assign(z=g, seed=seed).to_csv(fn + "_value.csv", index=False)
    pd.DataFrame([per]).to_csv(fn + "_pers.csv", index=False); pd.DataFrame(rob).to_csv(fn + "_rob.csv", index=False); pd.DataFrame(rows).to_csv(fn + "_abl.csv", index=False); print("ablation seed", seed, round(time.time() - t0), "s", flush=True)

def net_score(net, Z, U, V):
    with torch.no_grad(): return net(t32(Z), t32(pvec(U)), t32(V)).double().detach().numpy()

def boot_seed(D, seed, groups, fn, B=200):
    """groups = (provider of every service, network of every user or None, services per user)."""
    if os.path.exists(fn): return
    t0 = time.time(); nets = {k: fit(D, seed, mk)[0] for k, mk in MODELS.items()}; te = D["te"]; U = te["U"]; pre = user_pre(U); rng = np.random.default_rng(90_000 + seed); prov, nw, S = groups; rows = []
    def ev(Z, Us, p, b):
        Y, V = utility(Z, Us, D["target"]), violations(Z, Us); rel = relevance(Y, V); sc = score_trad(Z, Us, p); sc.update({k: net_score(v, Z, Us, V) for k, v in nets.items()})
        rows.append(dict(seed=seed, rep=b, **{k: ndcg(s - 1e3 * V, rel, 5).mean() for k, s in sc.items()}))
    ev(te["Z"], U, pre, -1); pool = D["pool"]["test"]
    if nw is None: sv = np.asarray(pool); ok = np.ones((1, len(sv)), bool); base = np.zeros(1, int); un = np.zeros(1, int)
    else:
        us = np.array([p[0] // S for p in pool]); sv = np.unique(np.concatenate([p % S for p in pool])); ok = np.zeros((len(us), len(sv)), bool); base = us * S
        for a, p in enumerate(pool): ok[a, np.searchsorted(sv, p % S)] = True
        _, un = np.unique(nw[us], return_inverse=True)
    _, pv = np.unique(prov[sv], return_inverse=True); n, m = len(U["k"]), CFG["m"]
    for b in range(B):
        cp = np.bincount(rng.integers(0, pv.max() + 1, pv.max() + 1), minlength=pv.max() + 1)[pv]; cu = np.bincount(rng.integers(0, un.max() + 1, un.max() + 1), minlength=un.max() + 1)[un].astype(float)
        good = ((cp > 0) & ok).sum(1) >= m; cu = cu * good; r = rng.choice(len(cu), n, p=cu / cu.sum())
        with np.errstate(divide="ignore"): key = np.where(ok[r], np.log(cp), -np.inf) + rng.gumbel(size=(n, len(sv)))
        ix = base[r][:, None] + sv[np.argpartition(-key, m, 1)[:, :m]]; ui = rng.integers(0, n, n); ev(D["Z"][ix], {k: v[ui] for k, v in U.items()}, {k: v[ui] for k, v in pre.items()}, b)
    os.makedirs(os.path.dirname(fn), exist_ok=True); pd.DataFrame(rows).to_csv(fn, index=False); print(os.path.basename(fn), round(time.time() - t0), "s", flush=True)

def mismatch_seed(D, seed, fn):
    if os.path.exists(fn): return
    nets = {k: fit(D, seed, mk)[0] for k, mk in MODELS.items()}; te = D["te"]; U, Z, V = te["U"], te["Z"], te["V"]; rng = np.random.default_rng(80_000 + seed); g = GAMMAS["main"]; n = len(Z); rows = []
    sc = {k: net_score(v, Z, U, V) for k, v in nets.items()}; pre = user_pre(U); sc.update({k: v for k, v in score_trad(Z, U, pre).items() if True}); e = rng.standard_normal((n, N))
    C = {"as assumed": g[None].repeat(n, 0), "individual, sigma 0.25": g * np.exp(.25 * e), "individual, sigma 0.5": g * np.exp(.5 * e), "individual, sigma 1": g * np.exp(e), "individual curvature": g ** rng.random((n, 1)), "all linear": np.ones((n, N)), "opposite curvature": 1 / g[None].repeat(n, 0)}
    for c, G in C.items():
        rel = relevance(np.einsum("nmk,nk->nm", Z ** G[:, None], U["wstar"]) - V, V); rows.append(dict(seed=seed, condition=c, **{k: ndcg(s - 1e3 * V, rel, 5).mean() for k, s in sc.items()}))
    os.makedirs(os.path.dirname(fn), exist_ok=True); pd.DataFrame(rows).to_csv(fn, index=False); print(os.path.basename(fn), flush=True)

def run_everything(folder, qws="qws.csv", ws=".", seeds=range(10), what=("main", "ablation", "sens", "ws", "boot")):
    """The whole study. About three hours on two CPU cores."""
    q = load_qws(qws); w = load_wsdream(ws) if any(x in what for x in ("ws", "boot")) else None; host = q["Host"].to_numpy()
    for s in seeds:
        use_qws()
        if "main" in what:
            for t in ("main", "interacting", "linear"): run_all(q, s, t, CFG, f"{folder}/runs/qws_{t}_seed{s}.csv.gz")
        if "ablation" in what: run_ablation(q, s, f"{folder}/ablation/seed{s}")
        if "sens" in what:
            for k, v in SENS:
                if (k, v) != ("list_size", 20): run_sens(q, s, k, v, f"{folder}/sensitivity")     # list_size 20 = curvature 1
        if "boot" in what:
            D = make_data(q, s, CFG); boot_seed(D, s, (host, None, None), f"{folder}/bootstrap/qws_main_seed{s}.csv"); mismatch_seed(D, s, f"{folder}/mismatch/qws_seed{s}.csv")
            boot_seed(make_data(q, s, CFG, "interacting"), s, (host, None, None), f"{folder}/bootstrap/qws_interacting_seed{s}.csv")
            use_wsdream(); D = make_data(w, s, CFG); boot_seed(D, s, (w[2], w[3], w[0].shape[1]), f"{folder}/bootstrap/ws_main_seed{s}.csv"); mismatch_seed(D, s, f"{folder}/mismatch/ws_seed{s}.csv")
        if "ws" in what:
            for c in ("main", "linear", "all_shared", "sub28", "strict113", "strict226"): ws_run(w, c, s, f"{folder}/runs")
    use_qws()
