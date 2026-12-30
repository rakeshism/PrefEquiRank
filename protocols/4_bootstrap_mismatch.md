# Protocol: hierarchical bootstrap and preference mismatch (written before any of these results)

**A. Hierarchical bootstrap** (three main settings; answers: how certain are the gains given shared services and correlated lists?)
Models are trained once per seed as in the paper. Inside the test part of each seed, 200 replicates: (1) resample providers with replacement (WS-DREAM: also the users' networks), (2) resample the 500 simulated users with replacement, (3) draw new lists of 20 services from the resampled pool, (4) score all methods on these lists. Outer level: 10,000 times, draw 10 seeds with replacement and one inner replicate for each. Report percentile intervals of the difference QEquiRank minus method: 95%, and 99.29% (Bonferroni for seven methods). A gain counts as supported if the 99.29% interval excludes 0.
Limit: services are shared between seeds, so the outer level does not make seeds independent.

**B. Preference mismatch** (QWS and WS-DREAM, non-linear; answers: what if real users differ from the assumed value functions?)
Models are trained with the assumed exponents. Test users then have other exponents: (1) as assumed; (2) individual exponents, gamma * exp(sigma * N(0,1)) per user and criterion, sigma = 0.25, 0.5, 1; (3) individual curvature gamma^t, t uniform on [0,1]; (4) all linear; (5) opposite curvature 1/gamma. Methods: QEquiRank, additive value model, SMAA-2, BWM, TOPSIS. 10 seeds, Wilcoxon signed-rank test with Holm correction over the seven conditions, QEquiRank against SMAA-2.
All results are reported, whatever the outcome.
