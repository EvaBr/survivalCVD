#%%
"""
README:

File for pooling (after the train osv) permutation importance, from the existing results.
No retraining and no re-computation is needed for the existing variables/blocks
(pooling importance_imp{i}_f{k}.csv files written by main.py)

What changes compared to the bar plot from main.py:
  * 95% confidence intervals instead of +-1 SD. Per imputation, the mean over the 5 disjoint
    test folds is the estimate and (fold-to-fold variance)/5 its variance; imputations are
    then combined with Rubin's rules (same scheme as evaluate_added_value.py).
    The fold-to-fold variance already contains the Monte-Carlo noise of the 3 shuffles per run,
    so n_repeats=3 does not invalidate the intervals (it just makes them a bit wider).
  * "nr runs > 0": in how many of the 25 runs the variable helped at all.
  * Optional extra blocks (e.g. the 10 genetic-ancestry PCs as ONE block): these needs new 
    computation (saved models + data, no training). Run with --compute-extra.
  * Clear labels; blocks are marked; individual PCs can be hidden when the PC block exists.
  * If retrain_results/drop_summary.csv exists, a second figure shows
    "reliance" (permutation) next to "unique contribution" (leave-one-block-out).

Usage (from the folder with exp_Main_PA/ ...):
    python importance_pooled.py                         # pooling + plots only 
    python importance_pooled.py --compute-extra --data "your_path_to.csv" # if adding new blocks
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

EXP = "exp_Main_PA"
VAR_COL, IMP_COL = "Variable / Block", "OOB Importance Drop"   # names used in the existing CSVs
EXTRA_BLOCKS = {"ANCESTRY_PCs": [f"PC{i}_z" for i in range(1, 11)]}

LABELS = {"TOTAL_LIFESTYLE": "Physical activity (sed, LIPA, MVPA) [block]",
          "SMOKING": "Smoking [block]", "MARITAL": "Marital status [block]",
          "ANCESTRY_PCs": "Genetic ancestry PCs 1–10 [block]",
          "Age_group": "Age group", "PRS_z": "Polygenic risk score", "Usl_sleep_hours": "Usual sleep hours",
          "Sleep_quality": "Sleep quality", "Unfors.Events": "Unforeseen events",
          "Expenses": "Unexpected expenses", "heredity_MI": "Family history MI",
          "heredity_Stroke": "Family history stroke", "Alkohol": "Alcohol (hazardous)"}
# B2 block names for the importance table
B2_TO_B1 = {"PA": "TOTAL_LIFESTYLE", "SMOKING": "SMOKING", "MARITAL": "MARITAL",
            "ANCESTRY_PCs": "ANCESTRY_PCs", "PRS": "PRS_z", "SEX": "Sex", "AGE": "Age_group",
            "DIET": "Diet", "COMORBIDITY": "Comorbidity", "EDUCATION": "Education",
            "SNUS": "Snus", "ALCOHOL": "Alkohol"}


def rubin(q, u):
    q, u = np.asarray(q, float), np.asarray(u, float)
    m = len(q)
    Q, W = q.mean(), u.mean()
    B = q.var(ddof=1) if m > 1 else 0.0
    T = W + (1 + 1 / m) * B
    dof = (m - 1) * (1 + W / ((1 + 1 / m) * B)) ** 2 if (m > 1 and B > 0) else np.inf
    t = stats.t.ppf(0.975, dof) if np.isfinite(dof) else stats.norm.ppf(0.975)
    se = np.sqrt(T)
    return Q, Q - t * se, Q + t * se, se


#optional new blocks for block perm
def compute_extra(exp, data, n_repeats):
    """Permutation importance of EXTRA_BLOCKS on each test fold (needs sksurv + data)."""
    import json, joblib
    from sksurv.metrics import concordance_index_censored
    from survival_analysis import prepare_data
    from evaluate_added_value import load_data

    cv = json.load(open(Path(exp, "cv_indices.json")))
    df = load_data(data)
    for imp in range(1, 6):
        df_one = df[df.imputation == imp].drop(columns=["imputation"]).reset_index(drop=True)
        for k in range(1, 6):
            f = Path(exp, f"importance_extra_imp{imp}_f{k}.csv")
            if f.exists():
                continue
            X_test, y_test, _, _ = prepare_data(df_one, test_index=cv[f"fold_{k}"]["test"])
            model = joblib.load(Path(exp, "saved_models", f"rsf_imp{imp}_fold{k}.joblib"))
            X_test = X_test[list(model.feature_names_in_)]
            c0 = concordance_index_censored(y_test["Status"], y_test["Time"], model.predict(X_test))[0]
            rng = np.random.default_rng([imp, k, 7])                 # different seed per run
            rows = []
            for name, cols in EXTRA_BLOCKS.items():
                cols = [c for c in cols if c in X_test.columns]
                drops = []
                for _ in range(n_repeats):
                    Xp = X_test.copy()
                    Xp[cols] = X_test[cols].values[rng.permutation(len(Xp))]   # joint row shuffle
                    c = concordance_index_censored(y_test["Status"], y_test["Time"], model.predict(Xp))[0]
                    drops.append(c0 - c)
                rows.append({VAR_COL: name, IMP_COL: np.mean(drops), "repeats": ";".join(f"{x:.6f}" for x in drops),
                             "Fold": k, "Imputation": imp})
            pd.DataFrame(rows).to_csv(f, index=False)
            print(f"extra blocks imp{imp} fold{k} done")


# pooling
def pool(exp):
    files = sorted(Path(exp).glob("importance_imp*_f*.csv")) + sorted(Path(exp).glob("importance_extra_imp*_f*.csv"))
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d = d.rename(columns={VAR_COL: "variable", IMP_COL: "drop_C"})
    d = d.groupby(["variable", "Imputation", "Fold"], as_index=False).drop_C.mean()
    rows = []
    for v, g in d.groupby("variable"):
        gi = g.groupby("Imputation").drop_C
        K = g.Fold.nunique()
        est, lo, hi, se = rubin(gi.mean().values, (gi.var(ddof=1) / K).values)
        rows.append(dict(variable=v, estimate=est, ci_low=lo, ci_high=hi, se=se,
                         pct_runs_positive=100 * (g.drop_C > 0).mean(), n_runs=len(g)))
    res = pd.DataFrame(rows).sort_values("estimate", ascending=False)
    # rank of the pooled estimate, and median per-run rank (more robust than mean rank)
    d["rank"] = d.groupby(["Imputation", "Fold"]).drop_C.rank(ascending=False, method="min")
    res = res.merge(d.groupby("variable")["rank"].median().rename("median_run_rank"), on="variable")
    res["label"] = res.variable.map(lambda v: LABELS.get(v, v))
    return res


def plot_importance(res, out, hide_single_pcs=True, fname="importance_pooled_CI.png"):
    r = res.copy()
    note = "(blue CIs exclude 0)"
    is_pc = r.variable.str.match(r"PC\d+_z")
    if hide_single_pcs and is_pc.any():
        pcs = r[is_pc]
        if "ANCESTRY_PCs" not in set(r.variable):
            note = (f"Genetic ancestry PCs 1–{len(pcs)} not shown: pooled estimates "
                    f"{pcs.estimate.min():.4f} to {pcs.estimate.max():.4f}; "
                    f"{int((pcs.ci_low > 0).sum())} of {len(pcs)} with 95% CI exclude 0.")
        r = r[~is_pc]
    r = r.sort_values("estimate")
    is_block = r.label.str.contains(r"activity")#r"\[block\]")
    colors = np.where(r.ci_low > 0, "#1f77b4", "#b0b0b0")
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(r) + 1.2), dpi=300)
    y = np.arange(len(r))
    ax.barh(y, r.estimate, color=colors, height=0.7)
    ax.errorbar(r.estimate, y, xerr=[r.estimate - r.ci_low, r.ci_high - r.estimate],
                fmt="none", ecolor="#333333", lw=1, capsize=2)
    ax.set_yticks(y, [f"{l}" for l in r.label])
    for t, b in zip(ax.get_yticklabels(), is_block):
        t.set_fontweight("bold" if b else "normal")
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("Drop in test-fold C-index when permuted (95% CI, pooled over 5 folds × 5 imputations)", fontsize=7)
    ax.set_title("Permutation importance", fontsize=9)
    ax.tick_params(labelsize=7)
    if note:
        fig.text(0.01, 0.005, note, fontsize=6, style="italic", ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.03 if note else 0, 1, 1))
    fig.savefig(Path(out, fname))


def plot_reliance_vs_unique(res, drop_csv, out):
    dr = pd.read_csv(drop_csv)
    dr = dr[dr.metric == "Harrell_C"].copy()
    dr["variable"] = dr.block.map(lambda b: B2_TO_B1.get(b, b))
    m = res.merge(dr[["variable", "estimate", "ci_low", "ci_high"]], on="variable",
                  suffixes=("_perm", "_drop")).sort_values("estimate_perm")
    if m.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(m) + 1.2), dpi=300)
    y = np.arange(len(m))
    for off, sfx, col, lab in ((0.18, "_perm", "#1f77b4", "Reliance: permutation importance"),
                               (-0.18, "_drop", "#ff7f0e", "Unique contribution: retrained without block")):
        ax.barh(y + off, m["estimate" + sfx], height=0.34, color=col, label=lab)
        ax.errorbar(m["estimate" + sfx], y + off,
                    xerr=[m["estimate" + sfx] - m["ci_low" + sfx], m["ci_high" + sfx] - m["estimate" + sfx]],
                    fmt="none", ecolor="#333333", lw=0.8, capsize=2)
    ax.set_yticks(y, m.label)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("Drop in C-index (95% CI)")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(Path(out, "reliance_vs_unique.png"))
    m.to_csv(Path(out, "reliance_vs_unique.csv"), index=False)


def main(args):
    if args.compute_extra:
        compute_extra(args.exp, args.data, args.n_repeats)
    out = Path(args.out)
    out.mkdir(exist_ok=True, parents=True)
    res = pool(args.exp)
    res.to_csv(out / "importance_pooled.csv", index=False)
    print(res[["label", "estimate", "ci_low", "ci_high", "pct_runs_positive", "median_run_rank"]]
          .round(5).to_string(index=False))
    plot_importance(res, out, hide_single_pcs=False, fname="importance_pooled_CI_all.png")
    plot_importance(res, out, hide_single_pcs=True, fname="importance_pooled_CI.png")
    if Path(args.drop_summary).exists():
        plot_reliance_vs_unique(res, args.drop_summary, out)
        print("reliance_vs_unique.png written")
    print(f"Saved in {out.resolve()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default=EXP)
    ap.add_argument("--out", default="importance_results")
    ap.add_argument("--compute-extra", action="store_true")
    ap.add_argument("--data", default="P:/H1_Scapis/Data/Imputed datasets/imputed_datasets_long_final.csv")
    ap.add_argument("--n-repeats", type=int, default=10)
    ap.add_argument("--drop-summary", default="retrain_results/drop_summary.csv")
    #main(ap.parse_args())
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(exist_ok=True, parents=True)
    res = pd.read_csv(out / "importance_pooled.csv")
    plot_importance(res, out, hide_single_pcs=True, fname="importance_pooled_CI.png")