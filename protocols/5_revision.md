# Protocol: revision experiments (written before any of these results)

**A. Confirmation.** PrefEquiRank-A (additive) becomes the recommended model. This choice was made AFTER its test results on seeds 0-9 were known, so those results cannot confirm it. All methods are therefore run on ten new seeds (20-29) in the three main settings. Claim to confirm: PrefEquiRank-A is better than each of the seven established methods in each setting (Wilcoxon, Holm over seven, 0.05). Limit: the services are the same, only splits, users, lists and initialisation are new.

**B. Weight sampler** (seeds 0-9, QWS and WS-DREAM, non-linear). The study used M=200, burn-in 300, thinning 20 and started each chain at the vector that generated the user's statements, which a real system does not know. Reference: 5,000 samples from an interior point found by linear programming; a second independent reference gives its own error. Variants from the interior point: M=200/500/1000; burn-in 0/300/1000; thinning 1/20/100; start at a vertex. Measures: mean absolute error of the centroid, NDCG@5 of PrefEquiRank-A and SAW, Kendall tau with the ranking of the reference centroid. PrefEquiRank-A is also retrained with interior-start centroids for all users (M=200 and M=1000).

**C. Distribution of the true weights.** The true weights of test users are redrawn, independently of the sampler, from: uniform; balanced (density prop. to prod w^2); sparse (prod w^-0.7); extreme (the farthest of 50 uniform draws from the centroid). Trained models are unchanged. Methods: PrefEquiRank-A, -N, SMAA-2, SAW, BWM.

**D. What the neural scorer learns** (seeds 0-9, QWS non-linear and interacting). Swap another user's centroid into (i) the prior only, (ii) the network only, (iii) both; swap the list context. Explain the correction of the network by regression on additive functions common to all users, on centroid-weighted additive functions, and on both. Retrain without preference input AND list context. For the additive scorer: learned values with equal weights, to separate values from preferences.

**E. Oracle references.** True value functions (and interactions) with the feasible weight set, but without the true weights; and the true utility (NDCG = 1).

**F. SLA.** Share of lists in which a violating service would rank above a compliant one if the lexicographic rule were not applied.
All results are reported.

**Amendment (after the first two QWS seeds of part B).** A hit-and-run chain that starts exactly at a vertex cannot move, because almost every random direction leaves the set on both sides. The second reference, which started there, was therefore invalid. It now starts at 0.9 vertex + 0.1 interior point. The exact vertex start is kept as a variant, and a start at 0.9 vertex + 0.1 interior is added. All seeds were run again.
