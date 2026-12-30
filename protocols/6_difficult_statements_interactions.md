# Protocol v7 (written before the results)
A. Difficult statements (`preferences.py`). Deployment configuration: M=1,000, interior LP start, thinning 20. Models are the unchanged PrefEquiRank-A of seeds 0-9 (trained with M=200). QWS and WS-DREAM, non-linear.
 Conditions on the same test users and lists: as stated; no statement; first statement only; first two only; one statement given in both directions with r=1 (equality); one statement contradicted with r=1.5 (contradiction) handled by (i) repair, (ii) literal set, (iii) discarding all statements; every statement reversed with probability 0.1, 0.2, 0.3.
 Repair: remove the fewest statements that end the contradiction; if several smallest removals exist, pool their samples equally.
 Methods: PrefEquiRank-A, SMAA-2, SAW, BWM with the same weights. Report NDCG@5, runs won, Wilcoxon p of A against SMAA-2.
B. Interaction structure (QWS, interacting; PrefEquiRank-A retrained): chosen; all signs reversed; random signs on the same pairs; seven random pairs with random signs; half strength; no interaction. Report A, SMAA-2, difference, wins, p, share of lists whose best service differs from the additive utility.
All results are reported whatever they show.
Amendment (after a crash on the first seed, no results seen): BWM needs ratios of weights, so zero weights of the literal set are floored at 1e-6 for BWM only.

# Addition, 2026-12-29 (not planned before; prompted by a check of the text)
LambdaMART in the study saw one list per training user, while the framework's scorers draw a new list every epoch. `lambdamart_lists.py` retrains it with 20 lists per user (seeds 0-9, three main settings). Results are in results/lambdamart and are reported whatever they show.
