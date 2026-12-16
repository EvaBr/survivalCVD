# survivalCVD
Code for survival analysis (CVD)

Random survival forests (RSF) predicting incident cardiovascular disease (CVD) in SCAPIS, used to answer
three questions:

1. **Does physical activity (PA) add predictive value?** A model *with* PA is compared with an otherwise
   identical model *without* PA.
2. **How important is PA compared with the other risk factors?** (permutation importance)
3. **How does predicted risk change when people spend their day differently?** (reallocating minutes
   between sitting, light activity and MVPA)

This README explains how to rerun **everything from scratch**, in order. No programming is needed beyond
typing the commands below in a terminal.

---

## 0. Before you start

### 0.1 Python environment
Use a Python 3.11 environment with these packages (in our setup: the conda environment `survival`):

```
conda create -n survival python=3.11
conda activate survival
pip install numpy pandas scipy scikit-learn scikit-survival joblib matplotlib seaborn tqdm
```

Every time you open a new terminal, first activate the environment: `conda activate survival`.

### 0.2 Always run from this folder
All scripts use paths relative to this folder. In the terminal, go to the folder first, e.g.:

```
cd path/to/this/folder
```

### 0.3 The data file
All scripts read the long-format imputed dataset (5 imputations stacked, column `imputation` = 1–5):

```
P:/H1_Scapis/Data/Imputed datasets/imputed_datasets_long_final.csv
```

All scripts use this P: path by default. If the data is somewhere else (e.g. a local copy), give the
path with `--data "<path>"`; the commands below always show it explicitly. (Exception: `main.py` has the
path written inside the file and has no `--data` option; see step 1.)

The individual-level data must stay on approved systems. Nothing here copies data anywhere else.

### 0.4 Starting from scratch: move old results away first
Most scripts **reuse results that already exist** (so that an interrupted run can continue where it
stopped). To redo everything, first move these folders into an archive folder (e.g. `old_results/`),
otherwise the old results are simply reloaded:

```
exp_Main_PA/   exp_Main_noPA/   added_value_results/   retrain_results/   importance_results/
km_results/    reallocation_results/   landscape_results/   typical_person_results/
```

### 0.5 Rough run times
One forest (300 trees) takes about 2 minutes on a laptop. Long steps are marked below. Long scripts save
their progress as they go: if one stops (e.g. the computer goes to sleep), run the **same command** again
and it continues.

---

## 1. Train the models (`main.py`) — run TWICE

`main.py` trains 25 random survival forests (5 imputations x 5 cross-validation folds), computes the
test-fold C-index and the permutation importance of every variable, and saves everything in a folder
`exp_<name>/`.

It trains **one** model type per run; which one is set **inside the file** (lines near the top):

| Run | Line `EXP_NAME = ...` | Line `df.drop(columns=[...])` |
|---|---|---|
| **a) without PA** (as the file is now) | `EXP_NAME = "Main_noPA"` | keep `'lipa_z', 'sed_z', 'mvpa_z'` in the list |
| **b) with PA** | `EXP_NAME = "Main_PA"` | **remove** `'lipa_z', 'sed_z', 'mvpa_z'` from the list |

Everything else stays the same. If the data is not at the P: path, also change the `pd.read_csv(...)`
line to the correct path.

```
python main.py        # run a): without PA
```

Before run b), **copy the cross-validation folds** from run a), so that both models are guaranteed to use
exactly the same split of participants into folds. `main.py` reads `cv_indices.json` from the folder of the
model it is training if the file exists, and otherwise creates new folds:

```
mkdir exp_Main_PA
cp exp_Main_noPA/cv_indices.json exp_Main_PA/      # Windows: copy exp_Main_noPA\cv_indices.json exp_Main_PA\
```

Then edit the two lines as in the table, save, and:

```
python main.py        # run b): with PA
# (afterwards you can change the two lines back)
```

Time: several hours per run (25 forests plus permutation importance). The run can be restarted: finished
models and importances are reused.

Output per run, in `exp_Main_noPA/` and `exp_Main_PA/`:
- `saved_models/rsf_imp<i>_fold<k>.joblib`: the 25 trained forests (~45 MB each); all later steps use them
- `cv_indices.json`: which participants are in which fold (copied from run a) to run b), see above;
  `evaluate_added_value.py` checks that both folders contain the same folds)
- `experiment_details.json`: C-index per imputation/fold and the pooled C-index (Rubin's rules)
- `importance_imp<i>_f<k>.csv`, `variable_importance_summary.csv`, `feature_importance_pooled.png`:
  permutation importance (used in step 4)

Settings (fixed in the code): 300 trees, minimum 50 people per leaf, no maximum depth, random seed 42,
5-fold cross-validation stratified on event status and follow-up time.

---

## 2. Part 1a — Does PA add predictive value? (`evaluate_added_value.py`)

Compares the two models on exactly the same test participants: Harrell's C, Uno's C, time-dependent AUC
(5 and 8 years), Brier score / integrated Brier score, IPA, and calibration at 8 years. Uncertainty: paired
bootstrap within folds, then Rubin's rules across imputations.

```
python evaluate_added_value.py --data "P:/H1_Scapis/Data/Imputed datasets/imputed_datasets_long_final.csv"
```

Time: ~30 minutes. Output in `added_value_results/`:
- `pooled_summary.csv`: the main results table (both models and the difference PA − noPA, with 95% CI)
- `metrics_per_run.csv`, `calibration_8y.csv/.png`, `delta_per_run.png`

It also checks that it reproduces the C-indices saved in step 1; a WARNING means the data or preprocessing
differs from the training run.

---

## 3. Part 1b — Permutation test for the added value (`retrain_tests.py`)  ⏱ long

Trains forests in which the PA columns are shuffled between participants (so they carry no information)
and compares their gain with the real PA gain. Done on imputation 1.

```
python retrain_tests.py --mode null --n-perm 99 --imps 1 --data "P:/H1_Scapis/Data/Imputed datasets/imputed_datasets_long_final.csv"
```

- `--n-perm` is the **total** number of shuffles (99 gives the smallest possible p = 0.01).
- Time: 99 x 5 = 495 forests, roughly 16 hours. Resumable: rerun the same command to continue.

Output in `retrain_results/`: `null_summary.csv` (observed difference, null distribution, p-value),
`null_runs.csv`, `null_distribution.png`.

---

## 4. Part 2 — Importance of PA vs other factors (`importance_pooled.py`)

Pools the permutation importances already computed in step 1 (PA model) into estimates with 95% CIs.
No data needed, takes seconds.

```
python importance_pooled.py
```

Output in `importance_results/`:
- `importance_pooled.csv`: pooled drop in C-index per variable/block, 95% CI, share of runs > 0, median rank
- `importance_pooled_CI.png`: figure without the genetic ancestry PCs (summarised in a footnote)
- `importance_pooled_CI_all.png`: figure with all variables

---

## 5. Part 3 — How risk changes with the daily activity pattern

All of these use the saved **PA models** from step 1 (`exp_Main_PA/`).

### 5.1 Observed incidence by MVPA (raw data, no model) — `km_by_mvpa.py`
```
python km_by_mvpa.py --data "P:/H1_Scapis/Data/Imputed datasets/imputed_datasets_long_final.csv"
```
Seconds. Output in `km_results/`: Kaplan–Meier curves by fifths of MVPA minutes/day, and a table with
observed 5- and 8-year incidence per fifth.

### 5.2 Reallocation curves — `reallocation_curves.py`  ⏱ ~1 hour
Moves 10–30 min/day between sitting, light activity and MVPA for every participant and averages the
change in predicted 8-year risk; also by sex, age group, PRS, baseline risk and current MVPA level.

```
python reallocation_curves.py --data "P:/H1_Scapis/Data/Imputed datasets/imputed_datasets_long_final.csv" --imps 1
python reallocation_curves.py --data "P:/H1_Scapis/Data/Imputed datasets/imputed_datasets_long_final.csv"
```
The first line (imputation 1, ~10 min) is a quick check; the second adds imputations 2–5 and pools them.
Running it again after it has finished only redraws the figures.

Output in `reallocation_results/`: `reallocation_curves.png/.csv` (everyone) and
`reallocation_by_<sex|age|prs|baseline_risk|mvpa_level>.png/.csv`. Shaded bands are 95% CIs from the
variation between folds and imputations.

### 5.3 Activity landscape — `composition_landscape.py`  ⏱ ~30 minutes
Mean predicted 8-year risk for every combination of sedentary % and MVPA % of wear time (light activity =
the rest). Combinations that fewer than 20 participants have are greyed out.

```
python composition_landscape.py --data "P:/H1_Scapis/Data/Imputed datasets/imputed_datasets_long_final.csv"
```
Uses imputation 1 (add `--imps 1 2 3 4 5` for all; ~5x longer). Output in `landscape_results/`.

### 5.4 Illustrative typical man and woman — `typical_person.py`
Predicted risk over follow-up for a constructed typical man and woman (median / most common values of
their sex and age group) with a low, average or high MVPA day. Illustration only.

```
python typical_person.py --data "P:/H1_Scapis/Data/Imputed datasets/imputed_datasets_long_final.csv" --age 2
```
`--age`: 0 = 50–54, 1 = 55–59, 2 = 60–65. ~5 minutes. Output in `typical_person_results/`: one figure for
men, one for women, and a summary table with minutes/day and predicted 5- and 8-year risk.

---

## 6. Overview of the files

| File | Role |
|---|---|
| `main.py` | Step 1: trains all models (run twice, see above) |
| `survival_analysis.py` | Helper functions: data encoding, CV folds, permutation importance (used by everything) |
| `plotting.py` | Helper: importance bar plot used by `main.py` |
| `evaluate_added_value.py` | Step 2, also helper functions used by later scripts |
| `retrain_tests.py` | Step 3 (`--mode null`); `--mode drop` (leave-one-block-out) exists but was not used |
| `importance_pooled.py` | Step 4 |
| `pa_composition.py` | Helper: converts minutes/day of activity to the model's PA variables |
| `km_by_mvpa.py`, `reallocation_curves.py`, `composition_landscape.py`, `typical_person.py` | Step 5 |
| `risk_over_time.py` | Helper for `typical_person.py`; its own figures were not used, no need to run it |
| `sandbox.py`, `IBS_results.txt`, `*.npy`, `survival_days.png` | Old exploratory work, not needed |

## 7. Good to know

- **PA variables**: `sed_z`, `lipa_z`, `mvpa_z` are z-scores of *total* minutes summed over all valid
  wear days. The step-5 scripts detect this automatically from the raw columns `sed`, `lipa`, `mvpa`,
  `validDays` and stop with an error if the relationship does not hold.
- **Follow-up**: time is counted from the baseline examination; everyone in the data has at least 2 years
  of follow-up and no events occur before ~day 810 (events in the first 2 years appear to be excluded).
- **Interpretation**: all step-5 results are model predictions from observational data, not effects of an
  intervention.
