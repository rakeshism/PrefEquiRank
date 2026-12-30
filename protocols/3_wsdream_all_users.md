# Protocol: WS-DREAM with all 339 users and strict separation (written before any of these results)

**Why.** The earlier WS-DREAM study used the first 28 rows of the matrices, because only the start of each file could be read. This was a technical limit and not a sampling design. The rows are ordered by IP address: 27 of the 28 users are in the United States (all users: 161 of 339). In addition, criteria 3-6 of a training pair were computed from all other users, including validation and test users.

**Main study (replaces the WS-DREAM numbers of the paper whatever the outcome).** All 339 users.
- Providers: every provider belongs to one of training/validation/test (70/15/15 of services).
- Users: every autonomous system (AS, the network of the user) belongs to one part (70/15/15 of users), so users of the same network are never separated by the split.
- A part contains only the measurements of ITS users on ITS services. Criteria 3-6 of the pair (r, s) use only the other users of the same part (never r itself; at least 10 successful observations). Hence no measurement is used in two parts.
- Normalisation limits come from training pairs only. Everything else, the 10 seeds and all hyperparameters are unchanged. Settings: non-linear and linear.

**Robustness (non-linear setting, one run per seed 0-9, everything retrained).**
A. Random subsets of 28 users with the earlier criteria: were the first 28 users a lucky choice?
B. All 339 users with the earlier criteria (all other users): what did the missing user separation change?
C. Random subsets of 113 and 226 users with the strict separation: does the result depend on the number of users?
All results are reported.
