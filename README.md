# Bayesian intelligence and defense allocation

Replication code for *To Know, to Harden, or to Strike First? A Closed-Form Value of Intelligence in Attacker–Defender Games with Preemption*. The scripts implement the model, validate the closed forms, and reproduce the numerical experiments and the wheat and milled-rice illustration.

## Run the replication

Run these commands from the repository root using Python 3.13 in a virtual environment.

```shell
python -m pip install -r requirements-verified.txt
python code/run_all.py --jobs 4
```

The direct dependency versions in `requirements-verified.txt` were checked with Python 3.13.5. The broader dependency ranges from the research package are in `requirements.txt`. The runner uses one BLAS thread per analysis process. Use `--jobs 1` for serial execution or `--output PATH` to write the generated files to a separate directory. The default is `results/`. The full run uses the paper's numerical settings. Figure and table generation starts after all analyses finish.

| Paper item | Script | Generated output |
| --- | --- | --- |
| Figure 1 | `figures.py` with `vi_model.py` | `figures/fig1_value_of_intelligence.png` |
| Figure 2 | `regime_map.py`, `figures.py` | `regime_map.npz`, `figures/fig2_regimes.png` |
| Figure 3 and Table EC.2 | `robustness.py`, `figures.py`, `make_tables.py` | `robust_concentrated.json`, `figures/fig3_robustness.png`, `tables/tab_robust.tex` |
| Table 1, Figure 4, and Tables EC.3–EC.5, EC.7 | `application.py`, `figures.py`, `make_tables.py` | `app_out/`, `figures/fig4_application.png`, corresponding `tables/` |
| Table EC.1 and EC.2 worked examples | `verify_theory.py`, `counterexamples.py`, `make_tables.py` | `verify_theory.json`, `counterexamples.json`, `tables/tab_verify.tex` |
| Table EC.6 and parameter heterogeneity | `sensitivity.py`, `make_tables.py` | `app_out/app_sensitivity.csv`, `app_out/app_heterogeneous.csv`, `tables/tab_sensitivity.tex` |
| Propositions 4 and 7, EC.3–EC.5 | `comparisons.py` | `finite_bounds.csv`, `comparisons.json`, `rolling_shares.csv` |
| Table EC.8 and model extensions in EC.6 | `extensions.py`, `make_tables.py` | `extensions.json`, `tables/tab_timing.tex` |

## Reading the results

The finite-threat comparison uses a truncated feasible policy to bound the gap to the limit. The simulation in Table EC.2 is reported separately. The minimum margin over the multi-front ceiling is about 0.07161 across the 15 designs. The curvature check records the scaled Hessian determinant along the path in the proof of Proposition 4.

For wheat, the best portfolio without monitoring has expected cost 10.05418. A feasible portfolio at the rounded spending levels in EC.4 costs 9.73633. Comparing these costs establishes that monitoring is required at an optimum without assuming global convergence of the joint solver. Each leave-one-year-out file includes the fold-specific threshold in `rho_bar`. When Proposition 3 certifies zero monitoring, the same policy is used on both sides of each noisy-monitoring comparison.

The rolling check in EC.5 reselects the eight largest exporters and their shares for each year from 2010 through 2024 using exports in the preceding five years. Savings are model cost differences conditional on historical production anomalies. To reproduce just the additional comparisons, run `python code/comparisons.py data/psd_wheat_rice_production_exports.csv results`.

The application estimates anomalies over market years 1999–2024. In the baseline analyses, exporter membership and shares use 2020–2024 averages and are held fixed when the production trends and covariances are refit in historical folds. The model uses assumed behavioral parameters, which are recorded in `app_out/app_summary.json`. The Gaussian reference summaries use Monte Carlo draws with NumPy's default multivariate-normal factorization. Exact draws can vary across NumPy builds even with the same seed. The baseline solves use a multistart local optimizer, and the regime map uses a refined symmetric grid plus checks at sampled asymmetric starts. The generated tables are LaTeX fragments for the paper's electronic companion (Tables EC.1–EC.8); Table 1 in the main text summarizes the baseline portfolio outputs from `app_out/app_summary.json`.

## Data and license

See [data provenance and license](data/README.md). The analysis code is covered by the [MIT License](LICENSE).
