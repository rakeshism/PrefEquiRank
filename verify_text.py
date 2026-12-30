"""Checks the claims in the text against raw results: python verify_text.py main.tex. Every claim is the exact wording in the paper with the numbers recomputed."""
import sys, numpy as np, pandas as pd
sys.argv, tex = sys.argv[:1], open(sys.argv[1]).read(); from verify_tables import *; import prefequirank as P
T = " ".join(tex.split()); ok = 0; f3 = lambda x: f"{x:.3f}"; pc = lambda x: f"{100 * x:.1f}\\%"
def say(s):
    global ok
    if " ".join(s.split()) in T: ok += 1
    else: print("NOT FOUND:", s)
g = lambda m: [M[s][A].mean() / M[s][m].mean() - 1 for s in SET]; b, t, s2 = g("BWM"), g("TOPSIS"), g(S2)
say(f"rises by {pc(b[0])}, {pc(b[1])} and {pc(b[2])} over BWM, and by {pc(t[0])}, {pc(t[1])} and {pc(t[2])} over TOPSIS"); say(f"exceeds it by {pc(s2[0])}, {pc(s2[1])} and {pc(s2[2])}")
say(f"improves by {pc(min(b))} to {pc(max(b))} over the best-worst method and by {pc(min(t))} to {pc(max(t))} over TOPSIS")
o = [O[O.setting == s].oracle_values.mean() for s in SET]; c = [(M[s][A].mean() - M[s][S2].mean()) / (x - M[s][S2].mean()) for s, x in zip(SET, o)]
say(f"reaches {f3(o[0])}, {f3(o[1])} and {f3(o[2])}"); say(f"closes {100*c[0]:.0f}\\%, {100*c[1]:.0f}\\% and {100*c[2]:.0f}\\% of the gap"); say(f"closes {100*min(c):.0f}\\% to {100*max(c):.0f}\\% of the gap")
h = {s: seedmeans(f"results/runs/{s}_seed*.csv.gz", "top1").mean() for s in SET}; q = {s: seedmeans(f"results/runs/{s}_seed*.csv.gz", "regret").mean() for s in SET}
say(f"for {pc(h['qws_main'][A])} of users on QWS (BWM: {pc(h['qws_main']['BWM'])}) and for {pc(h['ws_main'][A])} on WS-DREAM (BWM: {pc(h['ws_main']['BWM'])})")
say(f"falls from {f3(q['qws_main']['BWM'])} with BWM to {f3(q['qws_main'][A])} on QWS, and from {f3(q['ws_main']['BWM'])} to {f3(q['ws_main'][A])} on WS-DREAM")
say(f"SMAA-2 is better by {f3(-(M['qws_linear'][A]-M['qws_linear'][S2]).mean())}"); hp = max(max(holm([wil(M[s][A] - M[s][m]) for m in T7])) for s in SET); say(f"$p$-value is {f3(hp)}")
assert max(stats.friedmanchisquare(*M[s].T.to_numpy()).pvalue for s in M) < 1e-11 and "p<10^{-11}" in T; ok += 1
say(f"The smallest lower limit is {f3(B[B.versus.isin(T7)].lo_bonf.min())}, against SMAA-2 on WS-DREAM"); d = [(C[s][A] - C[s][S2]).mean() for s in SET]; say(f"gains of {f3(min(d))} to {f3(max(d))} over SMAA-2")
G = globals()["g_sampler"]; Z = G["qws"]; w = G["ws"]
say(f"differs from it by only {f3(Z.mae['second reference'])} per weight"); say(f"falls from {f3(Z.mae['M=200'])} with 200 samples to {f3(Z.mae['M=500'])} with 500 and {f3(Z.mae['M=1000'])} with 1,000 on QWS")
say(f"rises from {f3(Z.ndcg_A['M=200'])} to {f3(Z.ndcg_A['M=1000'])}, and that of SAW from {f3(Z.ndcg_SAW['M=200'])} to {f3(Z.ndcg_SAW['M=1000'])}"); say(f"similar gain ({f3(Z.ndcg_A['retrained, M=200'])} to {f3(Z.ndcg_A['retrained, M=1000'])})"); say(f"NDCG@5 falls to {f3(Z.ndcg_A['thinning 1'])} on QWS"); say(f"stays there and fails ({f3(Z.ndcg_A['start exactly at a vertex'])})")
assert max(abs(w.ndcg_A["M=1000"] - w.ndcg_A["M=200"]), abs(w.ndcg_SAW["M=1000"] - w.ndcg_SAW["M=200"])) < .001 and 2.5 < Z.mae["thinning 1"] / Z.mae["M=200"] < 3.5; ok += 1
Y = {k: read(f"results/preferences/{k}_seed*.csv") for k in ("qws", "ws")}; y = lambda k, c, m=A: Y[k][Y[k].condition == c][m].mean(); v2 = lambda c: (f3(y("qws", c)), f3(y("ws", c)))
say("reach {} on QWS and {} on WS-DREAM, against {} and {} for SMAA-2".format(*v2("as stated"), f3(y("qws", "as stated", S2)), f3(y("ws", "as stated", S2)))); say("reaches {} on QWS and {} on WS-DREAM, and every additional statement".format(*v2("no statement"))); say("worst choice ({} and {})".format(*v2("contradiction, literal"))); say("The repair reaches {} and {}".format(*v2("contradiction, repair"))); say("than without any statements ({} and {})".format(*v2("reversed 0.3")))
e = lambda c: (f3(y("qws", "as stated") - y("qws", c)), f3(y("ws", "as stated") - y("ws", c))); say("remains {} and {} below".format(*e("contradiction, repair"))); say("falls by {} on QWS and {} on WS-DREAM".format(*e("reversed 0.1")))
say(f"empty for {pc(y('ws','contradiction, literal','empty'))} of users"); say(f"only {pc(y('qws','reversed 0.1','contradictory'))} of users on QWS and {pc(y('ws','reversed 0.1','contradictory'))} on WS-DREAM")
i = lambda s: I[I.structure == s]; di = lambda s: (i(s)[A] - i(s)[S2]).mean(); say(f"chosen signs ({f3(di('chosen'))}) and smallest when all signs are reversed ({f3(di('signs reversed'))})"); say(f"in {100*i('chosen').top_changes.mean():.0f}\\% of the lists"); allg = [di(s) for s in I.structure.unique()]; assert max(allg) == di("chosen") and min(allg) == di("signs reversed")
u = read("results/revision/ws_seed*_dist.csv"); z = lambda k: u[u.true_weights == k][A] - u[u.true_weights == k][S2]; say(f"shrinks to {f3(z('sparse').mean())} for sparse weights and is no longer significant for extreme ones ({f3(z('extreme').mean())}, {int((z('extreme')>0).sum())} of 10 runs, $p={wil(z('extreme')):.2f}$)")
k = n["main"]; ki = n["interacting"]; say(f"NDCG@5 falls by only {f3(k.full-k.other_network)} when the network receives the centroid of another user, but by {f3(k.full-k.other_prior)}"); say(f"{f3(ki.full-ki.N_no_pref_no_context)} when criteria interact"); assert .945 < k.R2_common < .96 and .945 < ki.R2_common < .96 and min(k.R2_total_both, ki.R2_total_both) > .99 and f"{abs(k.full-k.other_context):.3f}" == "0.000"
say(f"falls from {f3(k.A_full)} to {f3(k.A_equal)} (QWS, non-linear)"); say(f"as in SAW, it is {f3(k.SAW)}"); say(f"changes for {100*k.A_top_changes:.0f}\\% of users and NDCG@5 falls to {f3(k.A_other)}")
rb = read("results/ablation/seed*_rob.csv").groupby("method")[["tau", "regret"]].mean(); say(f"is then {f3(k.A_robust_tau)} for \\method-A, {f3(rb.tau.SAW)} for SAW and {f3(rb.tau.TOPSIS)} for TOPSIS, while the regret is {f3(k.A_robust_regret)}, {f3(rb.regret.SAW)} and {f3(rb.regret.TOPSIS)}, respectively"); say(f"slightly more stable ({f3(rb.tau[N])})")
sl = read("results/revision/neural_main_seed*_sla.csv"); x = sl[(sl.model == A) & sl.rule.str.startswith("no pen")]; say(f"in {100*x['share'].mean():.0f}\\% of these lists, and NDCG@5 of \\method-A falls from {f3(M['qws_main'][A].mean())} to {f3(x.ndcg5.mean())}"); say(f"about {round(x.lists.mean(),-1):.0f} per run")
allsl = pd.concat([sl, read("results/revision/neural_interacting_seed*_sla.csv")]); assert allsl[allsl.rule.str.startswith("penalty")]["share"].max() == 0
v_ = v.mean(); say(f"reaches an NDCG@5 of {f3(v_['Additive value (UTA-style)'])}, while a reference that knows the true value functions and all interactions reaches {f3(v_['Reference ceiling'])}"); say(f"reaches only {f3(v_['Learned Choquet (form known)'])}"); say(f"The best result, {f3(v_['Classical pairwise'])}")
val = read("results/ablation/seed*_value.csv"); zz = val.z.to_numpy(); err = {c: np.abs(val.groupby("z")[c].mean() - (val.groupby("z")[c].mean().iloc[-1] - 1) - np.unique(zz) ** P.GAMMAS["main"][j]) for j, c in enumerate(P.CRIT)}
print("largest curve error above z=0.3:", {c: round(e_[e_.index > .3].max(), 3) for c, e_ in err.items()}, "| anywhere, availability group:", round(max(err[c].max() for c in ("Availability", "Successability", "Reliability", "Compliance")), 3))
from scipy.stats import spearmanr; D0 = P.load_qws("qws.csv"); X0 = D0[P.CRIT].astype(float); sr = lambda a, b: f"{abs(spearmanr(X0[a], X0[b]).statistic):.2f}"
say(f"are {sr('Availability','Successability')} for availability and successability, {sr('ResponseTime','Latency')} for response time and latency, and {sr('Compliance','BestPractices')} for compliance and best practices"); vc = D0.Host.value_counts(); say(f"{len(D0):,} services from {len(vc):,} hosts"); say(f"two hosts supply {pc(vc.iloc[:2].sum()/len(D0))} of all services")
for m, ks in ((A, (54, 36)), (N, (5554, 5170)), (Q, (5554, 5170))):
    got = []
    for f in (P.use_qws, P.use_wsdream): f(); got.append(sum(p.numel() for p in P.MODELS[m]().parameters()))
    P.use_qws(); assert tuple(got) == ks, (m, got)
J = read("results/lambdamart/*.csv"); J = J[J.lists == 20].pivot(index="seed", columns="setting", values="ndcg5"); w_ = [int((M[t][A] > J[t]).sum()) for t in SET]; assert min(holm([wil(M[t][A] - J[t]) for t in SET])) > .05
say("it then reaches {}, {} and {} in the".format(*(f3(J[t].mean()) for t in SET))); say(f"wins {w_[0]}, {w_[1]} and {w_[2]} of the 10 runs")
rq = {d: read(f"results/requirements/{d}_seed*.csv") for d in ("qws", "ws")}; rm = lambda d, p_, c, m=A: rq[d][(rq[d].part == p_) & (rq[d].condition == c)][m].mean(); rg = lambda d, p_, c: rm(d, p_, c) - rm(d, p_, c, S2)
assert f3(rg("qws", "sla", "70-90")) == f3(rg("ws", "sla", "70-90")); say(f"shrinks to {f3(rg('qws','sla','70-90'))} for the strictest thresholds"); say(f"only {100*rm('qws','sla','70-90','services_ok'):.0f}\\% of the services on QWS and {100*rm('ws','sla','70-90','services_ok'):.0f}\\% on WS-DREAM"); say(f"in {pc(rm('qws','sla','70-90','none_meets_sla'))} and {pc(rm('ws','sla','70-90','none_meets_sla'))} of the lists")
say(f"by {f3(rg('qws','step','100%'))} on QWS and {f3(rg('ws','step','100%'))} on WS-DREAM"); say(f"availability first ({f3(rg('qws','step','100%, availability first'))}, 7 of 10 runs)"); say(f"(from {f3(rm('ws','step','100%'))} to {f3(rm('ws','step','100%, retrained'))})"); say(f"only {100*rq['qws'].share_above_99.mean():.0f}\\% of the services reach 99")
print(ok, "claims in the text agree with the raw results")
