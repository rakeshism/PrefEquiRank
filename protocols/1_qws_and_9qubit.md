# Protocol for the redesigned quantum ranker (written before any result)

**Question.** When QoS criteria interact, does a quantum circuit with one qubit per criterion rank services better than fair classical models?

**Simulated utility.** A 2-additive Choquet integral over the value functions of the first study:

U = sum_k w_k v_k - 1/2 * sum_(j,k) I_jk |v_j - v_k| - 1[SLA violated],  I_jk = s_jk * kappa * 2 * min(w_j/d_j, w_k/d_k)

d_k is the number of interactions of criterion k. This keeps the utility monotone for kappa <= 1. Interacting pairs, chosen from their meaning and unknown to every method except the oracle:

- Complementary (both needed, s = +1): availability & response time; successability & latency; throughput & reliability; availability & reliability.
- Redundant (either is enough, s = -1): availability & successability; response time & latency; compliance & best practices.

**Settings.** Main: kappa = 1, 3,000 training users. Secondary: kappa = 0.5; kappa = 0 (no interaction, negative control); kappa = 1 with only 200 and only 50 training users.

**Proposed circuit.** 9 qubits, 3 data uploads, trainable ZZ entanglement on all 36 pairs scaled by the user's weights, weighted <Z_k> readout. No classical hidden layer.

**Primary comparisons (NDCG@5, main setting).** Quantum against
1. the same circuit without entanglement,
2. a classical neural network with at least as many parameters,
3. a classical pairwise model (additive value functions plus products of pairs).

**Rule.** "Quantum benefit" is claimed only if the quantum model beats 2 and 3, each with a mean gain of at least 0.005, a 95% interval above zero and Holm-corrected p < 0.05. Beating only 1 means that entanglement helps the circuit, not that quantum beats classical.

**Seeds.** Ten new seeds (10-19). The learning rate of each model is chosen from {0.003, 0.01, 0.03} by validation NDCG@5 on development seed 99, which is never reported.

**Changes after this point** are listed at the end of the report.
