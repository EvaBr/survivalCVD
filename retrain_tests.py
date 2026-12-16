""" This is for the permutation test; does experiments that need RE-TRAINING of forests 
(the saved models from the original run are reused as reference).

MODE "null"  (permutation test for the added value of PA)
    Question: is the gain from adding PA (dC = C_PA - C_noPA) larger than what you get by
    adding three columns that look exactly like PA but carry no information about CVD?
    For each permutation p and fold k, the PA block (lipa_z, mvpa_z, sed_z) is shuffled JOINTLY
    across rows of the TRAINING data (so each person's composition stays intact, but it is
    disconnected from their outcome), a forest with the same settings as the real one is
    trained, and its test-fold metrics are compared with the saved noPA model.
    p-value = (1 + #null >= observed) / (N_perm + 1), using the mean dC over folds.
    -> with N_perm = 19 the smallest possible p is 0.05; with 49 it is 0.02.

MODE "drop"  (leave-one-block-out = UNIQUE contribution of each block)
    For each block, a forest is retrained WITHOUT that block (starting from the PA model's
    variables) and compared with the saved full PA model on the same test folds:
        unique contribution = metric(full model) - metric(model without block)
    For the PA block the saved noPA models are used directly (no retraining needed).
    Uncertainty: paired bootstrap within folds + Rubin's rules across imputations
    (with a single imputation there is no between-imputation part; that was negligible in A1/A2).

Both modes write one row per finished (imputation, fold, permutation/block) to a CSV straight
away, so the script can be stopped and restarted: finished rows are skipped.

Run from the folder with exp_Main_PA/, exp_Main_noPA/, survival_analysis.py, evaluate_added_value.py.
    # null: 19 permutations x 5 folds on imputation 1  (= 95 forests)
    python retrain_tests.py --mode null --n-perm 19 --imps 1
    # drop (not currenlty used): selected blocks, imputation 1 (each block = 5 forests)
    python retrain_tests.py --mode drop --blocks SMOKING PRS DIET COMORBIDITY SEX AGE --imps 1
    # list the available block names:
    python retrain_tests.py --list-blocks 
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sksurv.ensemble import RandomSurvivalForest

from survival_analysis import prepare_data
from evaluate_added_value import (EXP_FULL, EXP_BASE, Evaluator, load_data, surv_at, rubin)

# same settings as main.py
N_TREES, MIN_LEAF, MAX_DEPTH, SEED = 300, 50, None, 42

# metrics reported here (subset of evaluate_added_value.METRICS)
METRICS = ["Harrell_C", "Uno_C", "AUC_8y", "IPA"]

# blocks are lists of column-name prefixes/names in the PA model
BLOCKS = {
    "PA":            ["lipa_z", "mvpa_z", "sed_z"],
    "SMOKING":       ["Smoking_"],
    "MARITAL":       ["Marital_status_"],
    "ANCESTRY_PCs":  [f"PC{i}_z" for i in range(1, 11)],
    "PRS":           ["PRS_z"],
    "SEX":           ["Sex"],
    "AGE":           ["Age_group"],
    "DIET":          ["Diet"],
    "COMORBIDITY":   ["Comorbidity"],
    "EDUCATION":     ["Education"],
    "SNUS":          ["Snus"],
    "ALCOHOL":       ["Alkohol"],
    "SLEEP":         ["Sleep_quality", "Usl_sleep_hours"],
    "HEREDITY":      ["heredity_MI", "heredity_Stroke"],
    "ECONOMY_EVENTS": ["Expenses", "Unfors.Events"],
}


def block_cols(block, columns):
    pref = BLOCKS.get(block, [block])
    cols = [c for c in columns if any(c == p or (p.endswith("_") and c.startswith(p)) for p in pref)]
    if not cols:
        raise ValueError(f"block {block}: no matching columns")
    return cols


def new_forest():
    return RandomSurvivalForest(n_estimators=N_TREES, max_depth=MAX_DEPTH,
                                min_samples_leaf=MIN_LEAF, oob_score=False,
                                random_state=SEED, n_jobs=-1)


def evaluate(model, X_test, y_test, ev):
    risk = model.predict(X_test)
    return ev.prepare(y_test, risk, surv_at(model, X_test, ev.ibs_times),
                      surv_at(model, X_test, ev.h_times))


def load_saved(exp, imp, k):
    return joblib.load(Path(exp, "saved_models", f"rsf_imp{imp}_fold{k}.joblib"))


def done_keys(csv, keys):
    if not csv.exists():
        return set()
    d = pd.read_csv(csv)
    return set(map(tuple, d[keys].astype(str).values))


def append_row(csv, row):
    pd.DataFrame([row]).to_csv(csv, mode="a", header=not csv.exists(), index=False)



def run_null(args, df, cv, out):
    csv = out / "null_runs.csv"
    done = done_keys(csv, ["imp", "fold", "perm"])
    for imp in args.imps:
        df_one = df[df.imputation == imp].drop(columns=["imputation"]).reset_index(drop=True)
        for k in args.folds:
            todo = [p for p in range(args.n_perm) if (str(imp), str(k), str(p)) not in done]
            obs_todo = (str(imp), str(k), "-1") not in done
            if not todo and not obs_todo:
                continue
            X_test_all, y_test, X_train_all, y_train = prepare_data(
                df_one, test_index=cv[f"fold_{k}"]["test"])
            ev = Evaluator(y_train)
            base = load_saved(EXP_BASE, imp, k)
            m_base = ev.metrics(evaluate(base, X_test_all[list(base.feature_names_in_)], y_test, ev))
            full = load_saved(EXP_FULL, imp, k)
            cols = list(full.feature_names_in_)
            pa = block_cols("PA", cols)
            if obs_todo:   # observed difference (perm = -1)
                m_full = ev.metrics(evaluate(full, X_test_all[cols], y_test, ev))
                append_row(csv, {"imp": imp, "fold": k, "perm": -1,
                                 **{m: m_full[m] - m_base[m] for m in METRICS}})
            del full, base
            X_train = X_train_all[cols]
            for p in todo:
                t0 = time.time()
                rng = np.random.default_rng([imp, k, p, 2026])
                Xp = X_train.copy()
                Xp[pa] = X_train[pa].values[rng.permutation(len(Xp))]    # joint shuffle of the block
                model = new_forest().fit(Xp, y_train)
                m_null = ev.metrics(evaluate(model, X_test_all[cols], y_test, ev))
                append_row(csv, {"imp": imp, "fold": k, "perm": p,
                                 **{m: m_null[m] - m_base[m] for m in METRICS}})
                print(f"null imp{imp} fold{k} perm{p}: dHarrell={m_null['Harrell_C'] - m_base['Harrell_C']:+.4f}"
                      f" ({time.time() - t0:.0f}s)")
                del model
    summarise_null(csv, out)


def summarise_null(csv, out):
    d = pd.read_csv(csv)
    # mean over folds (and imputations) -> one value per permutation
    full_sets = d.groupby("perm").fold.count()
    complete = full_sets[full_sets == full_sets.max()].index
    d = d[d.perm.isin(complete)]
    per_perm = d.groupby("perm")[METRICS].mean()
    obs = per_perm.loc[-1]
    null = per_perm.drop(index=-1)
    if len(null) == 0:
        print("No complete permutations yet.")
        return
    rows = []
    for m in METRICS:
        n_ge = int((null[m] >= obs[m]).sum())
        rows.append(dict(metric=m, observed_diff=obs[m], null_mean=null[m].mean(),
                         null_sd=null[m].std(ddof=1), null_q95=null[m].quantile(0.95),
                         n_perm=len(null), p_value=(1 + n_ge) / (len(null) + 1)))
    res = pd.DataFrame(rows)
    res.to_csv(out / "null_summary.csv", index=False)
    print("\n=== A4 permutation test (difference vs noPA, mean over folds) ===")
    print(res.round(5).to_string(index=False))

    fig, axes = plt.subplots(1, len(METRICS), figsize=(3.2 * len(METRICS), 3), dpi=200)
    for ax, m in zip(axes, METRICS):
        ax.hist(null[m], bins=15, color="#999999")
        ax.axvline(obs[m], color="#d62728", lw=2, label="observed (real PA)")
        ax.axvline(0, color="k", lw=0.8, ls=":")
        ax.set(title=f"Δ {m}", xlabel="model − noPA")
    axes[0].set_ylabel("# permutations")
    axes[0].legend(fontsize=6, frameon=False)
    fig.suptitle("Null distribution: PA block shuffled in training", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "null_distribution.png")


def run_drop(args, df, cv, out):
    csv = out / "drop_runs.csv"
    done = done_keys(csv, ["imp", "fold", "block"])
    rng = np.random.default_rng(2027)
    for imp in args.imps:
        df_one = df[df.imputation == imp].drop(columns=["imputation"]).reset_index(drop=True)
        for k in args.folds:
            todo = [b for b in args.blocks if (str(imp), str(k), b) not in done]
            if not todo:
                continue
            X_test_all, y_test, X_train_all, y_train = prepare_data(
                df_one, test_index=cv[f"fold_{k}"]["test"])
            ev = Evaluator(y_train)
            full = load_saved(EXP_FULL, imp, k)
            cols = list(full.feature_names_in_)
            p_full = evaluate(full, X_test_all[cols], y_test, ev)
            m_full = ev.metrics(p_full)
            del full
            n = len(y_test)
            boot_idx = [rng.integers(0, n, n) for _ in range(args.n_boot)]
            boot_full = [ev.metrics(p_full, i) for i in boot_idx]
            for b in todo:
                t0 = time.time()
                drop = block_cols(b, cols)
                keep = [c for c in cols if c not in drop]
                if b == "PA":
                    model = load_saved(EXP_BASE, imp, k)        # already trained without PA
                    assert set(model.feature_names_in_) == set(keep)
                    keep = list(model.feature_names_in_)
                else:
                    model = new_forest().fit(X_train_all[keep], y_train)
                p_red = evaluate(model, X_test_all[keep], y_test, ev)
                m_red = ev.metrics(p_red)
                diffs = pd.DataFrame([{m: bf[m] - ev.metrics(p_red, i)[m] for m in METRICS}
                                      for bf, i in zip(boot_full, boot_idx)])
                append_row(csv, {"imp": imp, "fold": k, "block": b, "n_cols_dropped": len(drop),
                                 **{m: m_full[m] - m_red[m] for m in METRICS},
                                 **{f"bootvar_{m}": diffs[m].var(ddof=1) for m in METRICS}})
                print(f"drop imp{imp} fold{k} {b}: unique dHarrell={m_full['Harrell_C'] - m_red['Harrell_C']:+.4f}"
                      f" ({time.time() - t0:.0f}s)")
                del model
    summarise_drop(csv, out)


def summarise_drop(csv, out):
    d = pd.read_csv(csv)
    rows = []
    for b, g in d.groupby("block"):
        K = g.fold.nunique()
        for m in METRICS:
            gi = g.groupby("imp")
            r = rubin(gi[m].mean().values, (gi[f"bootvar_{m}"].sum() / K ** 2).values)
            rows.append(dict(block=b, metric=m, n_runs=len(g), n_runs_positive=int((g[m] > 0).sum()), **r))
    res = pd.DataFrame(rows)
    res.to_csv(out / "drop_summary.csv", index=False)
    print("\n=== B2 unique contribution (full model − model without block) ===")
    show = res[res.metric == "Harrell_C"].sort_values("estimate", ascending=False)
    print(show[["block", "estimate", "ci_low", "ci_high", "p_vs_0", "n_runs_positive", "n_runs"]]
          .round(5).to_string(index=False))



def main(args):
    if args.list_blocks:
        for b, c in BLOCKS.items():
            print(f"{b:16s} {c}")
        return
    global N_TREES, MIN_LEAF
    N_TREES, MIN_LEAF = args.n_trees, args.min_leaf
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(Path(EXP_FULL, "cv_indices.json")) as f:
        cv = json.load(f)
    if args.summarise_only:
        (summarise_null if args.mode == "null" else summarise_drop)(
            out / ("null_runs.csv" if args.mode == "null" else "drop_runs.csv"), out)
        return
    df = load_data(args.data)
    if args.mode == "null":
        run_null(args, df, cv, out)
    else:
        if not args.blocks:
            raise SystemExit("--blocks is required for --mode drop (see --list-blocks)")
        run_drop(args, df, cv, out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["null", "drop"])
    ap.add_argument("--data", default="P:/H1_Scapis/Data/Imputed datasets/imputed_datasets_long_final.csv")
    ap.add_argument("--imps", type=int, nargs="+", default=[1])
    ap.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--n-perm", type=int, default=19)
    ap.add_argument("--blocks", nargs="+", default=[])
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--n-trees", type=int, default=N_TREES, help="keep 300 to match the saved models")
    ap.add_argument("--min-leaf", type=int, default=MIN_LEAF)
    ap.add_argument("--out", default="retrain_results")
    ap.add_argument("--summarise-only", action="store_true")
    ap.add_argument("--list-blocks", action="store_true")
    main(ap.parse_args())
