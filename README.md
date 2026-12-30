# PrefEquiRank

Code and saved results for the paper *PrefEquiRank: A Preference-Aware Learning-to-Rank Framework for Cloud Service Selection Under Incomplete Preferences* (manuscript in preparation).

PrefEquiRank ranks cloud services for users who can only make a few statements such as "availability is at least as important as throughput". The recommended model, PrefEquiRank-A, combines a weight estimate for the individual user with one learned value function per criterion.

**User preferences and utilities in this study are simulated.** Only the quality-of-service values are measured. The results show performance under the stated preference models, not with real customers.

## Quick start

```bash
conda env create -f environment.yml
conda activate prefequirank
python verify_tables.py          # recomputes the paper's tables from the saved runs; needs no dataset
jupyter notebook PrefEquiRank.ipynb   # rebuilds all tables and figures; needs qws.csv
```

## Data

The original datasets are not included. Please obtain them from their authors and cite them.

| File to place in this folder | Source |
|---|---|
| `qws.csv` | QWS dataset (E. Al-Masri and Q. H. Mahmoud). 2,500 rows with the header `ResponseTime,Availability,Throughput,Successability,Reliability,Compliance,BestPractices,Latency,Documentation,ServiceName,WSDLAddress` |
| `rtMatrix.txt`, `tpMatrix.txt` | WS-DREAM dataset 1, https://github.com/wsdream/wsdream-dataset. Needed only to train the WS-DREAM models again and for section 10 of the notebook |

`ws_users.csv` (country and network of each user) and `ws_providers.csv` (provider of each service) are small tables derived from WS-DREAM dataset 1. They are used to split users and services.

## Files

| File | Content |
|---|---|
| `PrefEquiRank.ipynb` | Start here: rebuilds every table and figure |
| `prefequirank.py` | Models, comparison methods, data handling, main experiments |
| `preferences.py` | `rank()` for practical use; finds and repairs contradictory statements |
| `revision.py` | Sampler, neural-scorer, SLA and confirmation experiments |
| `lambdamart_lists.py` | LambdaMART trained on 20 lists per user |
| `requirements_tests.py` | Test users with other SLA thresholds or a sharp availability requirement |
| `analysis.py` | Statistics, tables and figures |
| `verify_tables.py` | Independent check of every table against the saved runs |
| `verify_text.py` | Checks the numbers in the paper's text (needs `qws.csv` and the paper's `main.tex`) |
| `results/` | Saved results of all runs |
| `protocols/` | Plans written before each group of experiments, with later amendments |
| `supplementary_quantum/` | Earlier 6-qubit and 9-qubit experiments |

## Names in the code

| In the code | In the paper |
|---|---|
| `PrefEquiRank-A (additive)` | PrefEquiRank-A, the recommended model |
| `PrefEquiRank` | PrefEquiRank-N, the neural scorer |
| `PrefEquiRank-Q (quantum layer)` | PrefEquiRank-Q, the quantum variant |

## Train everything again

Set `RECOMPUTE = True` in the first cell of the notebook. This takes many hours and resumes if interrupted. New results go to `my_results/`; the saved results are not changed.

## Licence

MIT, see `LICENSE`. The licence covers the code and saved results, not the QWS and WS-DREAM datasets.
