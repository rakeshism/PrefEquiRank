# Protocol: WS-DREAM, sensitivity analysis and statistical tests (written before any of these results)

**WS-DREAM #1.** Available here: the first 28 of 339 measurement users (complete rows of both matrices) and all 5,825 services. The notebook uses all 339 users if the full files are present.
Six criteria, all computed from real measurements, for each pair (measurement user r, service s) that r actually observed; missing values are never imputed:
1. response time seen by r (cost); 2. throughput seen by r (benefit); and, from the OTHER measurement users: 3. availability = share of users whose call succeeded (benefit);
4. 95th percentile of response time (cost); 5. response-time spread = IQR / median (cost); 6. throughput spread = IQR / median (cost).
Split: service providers AND measurement users are disjoint between training, validation and test (70/15/15). A list = 20 services observed by one measurement user. Decision-maker preferences are simulated as for QWS.
Value-function exponents follow the QWS principle: performance 0.5 (criteria 1, 2, 4), availability 3, consistency 2 (criteria 5, 6). Settings: non-linear and linear. Seeds 0-9. No tuning on WS-DREAM; the QWS settings are reused.

**Sensitivity (QWS, 10 seeds each, everything retrained).** (a) curvature: gamma^t for t = 0, 0.25, 0.5, 0.75, 1; (b) number of pairwise statements per user: 1, 3, 5, 8; (c) list size: 10, 20, 40.
All results are reported, including those where the proposed model does not win.

**Statistical tests.** Per dataset setting: Friedman test over the 10 seeds with all methods, then Wilcoxon signed-rank with Holm correction against the proposed model.
Over the four non-degenerate settings (QWS non-linear, QWS interacting, QWS linear, WS-DREAM non-linear): Friedman test and Nemenyi critical difference on average ranks. The classical twin, the additive model and LambdaMART are included in every test.
