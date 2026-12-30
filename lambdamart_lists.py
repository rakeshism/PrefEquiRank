"""LambdaMART with as much training data as the other supervised models: K new lists per training user instead of 1. Compared with the saved runs of PrefEquiRank-A."""
import sys, os, time, numpy as np, pandas as pd, lightgbm as lgb, prefequirank as P
def train(D, seed, K):
    rng = np.random.default_rng(20_000 + seed); U = D["Utr"]; va = D["va"]; X, L = [], []
    for _ in range(K):
        Z = D["Z"][P.draw_lists(len(U["k"]), D["pool"]["train"], P.CFG["m"], rng)]; X.append(P.gbm_features(Z, U).astype(np.float32)); L.append(P.relevance(P.utility(Z, U, D["target"]), P.violations(Z, U)).ravel())
    X, L = np.concatenate(X), np.concatenate(L); Xv = P.gbm_features(va["Z"], va["U"]); m = P.CFG["m"]; best = None
    for leaves in (15, 63):
        ds = lgb.Dataset(X, L, group=np.full(len(L) // m, m)); dv = lgb.Dataset(Xv, va["rel"].ravel(), group=np.full(len(va["Z"]), m), reference=ds)
        mdl = lgb.train(dict(objective="lambdarank", eval_at=[5], metric="ndcg", learning_rate=0.05, num_leaves=leaves, min_data_in_leaf=40, verbose=-1, seed=seed, num_threads=1), ds, 600, valid_sets=[dv], callbacks=[lgb.early_stopping(40, verbose=False)])
        v = P.ndcg(mdl.predict(Xv).reshape(va["V"].shape) - 1e3 * va["V"], va["rel"], 5).mean()
        if best is None or v > best[0]: best = (v, mdl, leaves)
    return best
def score(mdl, D): te = D["te"]; return P.ndcg(mdl.predict(P.gbm_features(te["Z"], te["U"])).reshape(te["V"].shape) - 1e3 * te["V"], te["rel"], 5).mean()
if __name__ == "__main__":
    p = int(sys.argv[1]); q = P.load_qws("qws.csv"); w = P.load_wsdream(sys.argv[2]); os.makedirs("results/lambdamart", exist_ok=True)
    for s in range(p, 10, 2):
        for t in ("qws_main", "ws_main", "qws_interacting"):
            fn = f"results/lambdamart/{t}_seed{s}.csv"
            if os.path.exists(fn): continue
            (P.use_wsdream if t[0] == "w" else P.use_qws)(); D = P.make_data(w if t[0] == "w" else q, s, P.CFG, t.split("_")[1]); r = []
            for K in (1, 20): t0 = time.time(); v, mdl, lv = train(D, s, K); r.append(dict(seed=s, setting=t, lists=K, ndcg5=score(mdl, D), leaves=lv, trees=mdl.best_iteration, sec=time.time() - t0))
            pd.DataFrame(r).to_csv(fn, index=False); print(fn, r, flush=True)
