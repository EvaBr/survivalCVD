#%%
"""
Answer to Q: "If people moved X minutes per day from one behaviour to another, how would their
predicted CVD risk change?"  ...and does that differ between men/women, age groups, genetic
risk, or people at low/high baseline risk?

How it works (no reference person needed; everybody is used as they are):
  1. Each person's model prediction of risk at HORIZON years is computed with their real data
     (baseline). Each person is predicted by the model of the fold where they were TEST data,
     so nobody is predicted by a model that saw them in training.
  2. For one pair (e.g. sedentary -> MVPA) and one amount (e.g. +30 min/day), every person's
     day is changed: 30 min less sedentary, 30 min more MVPA, light PA and total wear time
     unchanged. Their z-scores are recomputed exactly as in the data (see pa_composition.py),
     all other variables (sex, age, smoking...) stay as they are, and the risk is predicted again.
  3. Change in risk = new risk - baseline risk, averaged over people (in percentage points).
     Negative amounts mean the reverse move (e.g. -30 = 30 min MVPA -> sedentary).
  4. To avoid predicting for impossible/unseen days, only people whose day stays within the
     observed range (0.5th-99.5th percentile of minutes/day) are used. This is checked
     SEPARATELY for the two halves of a curve: the right half (+ amounts) uses everyone who can
     give the maximum amount of the first behaviour and receive it in the second; the left half
     (- amounts) everyone who can do the reverse. (A single population for both halves would
     drop everybody with < 30 min MVPA from the "+ MVPA" side, i.e. exactly the low-active
     people who are most interesting there.) n for each half is reported in the legend.
  5. 95% CI (default, --ci folds): within each imputation, the spread of the result between the
     5 folds (each fold = its own model AND its own test people, so this includes how much the
     forests themselves differ), then Rubin's rules across imputations. The same logic as the
     fold-to-fold variation in part 1. (--ci people gives the much narrower interval that only
     reflects which people are averaged, given the trained models.) Not a causal effect.
  The same pass also stores the averages within subgroups (sex, age group, PRS tertile,
  baseline-risk tertile, current-MVPA tertile), so subgroup figures need no extra computation.

Legends: first line = the curve/subgroup; second line = mean predicted baseline risk and number
of people used for the left half (n₋: removing, negative x) and right half (n₊: adding, positive
x) of the curve. The two halves can contain different people (see 4.), hence two values.
To only redraw the figures after a finished run, run the same command again (nothing is recomputed).

Output (reallocation_results/):
  reallocation_curves.png / .csv          all people, one line per pair
  reallocation_by_<group>.png / .csv      one panel per pair, one line per subgroup
                                          (<group> = sex, age, prs, baseline_risk, mvpa_level)
  fold_sums.csv                           raw sums (makes the script resumable)

Run (from the folder with exp_Main_PA/ ...):
  python reallocation_curves.py --imps 1            # ~ 5-10 min, check that it looks sensible
  python reallocation_curves.py                     # all 5 imputations (resumes imputation 1)
Options: --horizon 8 --max-shift 30 --step 10 --pairs sed:mvpa sed:lipa lipa:mvpa
  (a larger --max-shift, e.g. 60, restricts the curves to people who have >= 60 min of each
   behaviour to give away, so fewer people; n is shown in the legend)
"""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from survival_analysis import prepare_data
from evaluate_added_value import EXP_FULL, YEAR, rubin
from pa_composition import (ACT, NICE, ZCOL, PAMap, load_with_pa, per_day, reallocate, risk_at,
                            split_imputation, support)

COLORS = {"sed:mvpa": "#d62728", "sed:lipa": "#1f77b4", "lipa:mvpa": "#2ca02c"}
GROUP_TITLES = {"sex": "Sex", "age": "Age group", "prs": "Polygenic risk score (tertile)",
                "baseline_risk": "Predicted baseline risk (tertile)",
                "mvpa_level": "Current MVPA (tertile of min/day)"}
GROUP_ORDER = {"sex": ["Men", "Women"], "age": ["50–54", "55–59", "60–65"],
               "prs": ["Low", "Middle", "High"], "baseline_risk": ["Low", "Middle", "High"],
               "mvpa_level": ["Low", "Middle", "High"]}
FEAS_MODE = "per_direction"     # stored in fold_sums.csv; rows from older versions are ignored


def feasible_people(pdy, sup, frm, to, max_shift, direction):
    """direction +1: frm gives max_shift to `to`; -1: `to` gives max_shift to frm."""
    lo_f, hi_f = sup[frm]
    lo_t, hi_t = sup[to]
    f, t = pdy[frm].values, pdy[to].values
    if direction > 0:
        return (f - max_shift >= lo_f) & (t + max_shift <= hi_t)
    return (f + max_shift <= hi_f) & (t - max_shift >= lo_t)


def subgroups(Xr, r0, prs_cuts, mvpa_now, mvpa_cuts):
    """Subgroup label per person (Sex: MALE=0/FEMALE=1, Age_group 0/1/2 as in prepare_data)."""
    tert = lambda v, c: np.array(GROUP_ORDER["prs"])[np.searchsorted(c, v, side="right")]
    return {
        "all": np.array(["All"] * len(Xr)),
        "sex": np.where(Xr["Sex"].values == 0, "Men", "Women"),
        "age": np.array(GROUP_ORDER["age"])[Xr["Age_group"].values.astype(int)],
        "prs": tert(Xr["PRS_z"].values, prs_cuts),
        "baseline_risk": tert(r0, np.quantile(r0, [1 / 3, 2 / 3])),
        "mvpa_level": tert(mvpa_now, mvpa_cuts),
    }


def main(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    csv = out / "fold_sums.csv"
    done = set()
    if csv.exists():
        prev = pd.read_csv(csv)
        if "feas" not in prev.columns:
            # results from the previous version (one population per curve): keep them aside, start fresh
            old_csv = out / "fold_sums_old_version.csv"
            csv.rename(old_csv)
            print(f"Old-format results moved to {old_csv.name}; computing again with the new version.")
        else:
            prev = prev[(prev.horizon == args.horizon) & (prev.max_shift == args.max_shift) & (prev.feas == FEAS_MODE)]
            done = set(zip(prev.imp, prev.fold))
    cv = json.load(open(Path(EXP_FULL, "cv_indices.json")))
    shifts = np.arange(-args.max_shift, args.max_shift + 1e-9, args.step)
    shifts = shifts[shifts != 0]
    pairs = [p.split(":") for p in args.pairs]
    t_days = args.horizon * YEAR

    model_df, aux = load_with_pa(args.data)
    for imp in args.imps:
        if all((imp, k) in done for k in args.folds):
            continue
        d, a = split_imputation(model_df, aux, imp)
        pamap = PAMap().fit(d, a)
        pdy = per_day(a)
        sup = support(pdy)
        prs_cuts = np.quantile(d["PRS_z"], [1 / 3, 2 / 3])
        mvpa_cuts = np.quantile(pdy["mvpa"], [1 / 3, 2 / 3])
        print(f"imp {imp}: MVPA tertile cut-points {mvpa_cuts[0]:.0f} and {mvpa_cuts[1]:.0f} min/day")
        print(f"imp {imp}: observed minutes/day range used: "
              + ", ".join(f"{NICE[x]} {sup[x][0]:.0f}-{sup[x][1]:.0f}" for x in ACT))
        for k in args.folds:
            if (imp, k) in done:
                continue
            X_test, y_test, _, _ = prepare_data(d, test_index=cv[f"fold_{k}"]["test"])
            model = joblib.load(Path(EXP_FULL, "saved_models", f"rsf_imp{imp}_fold{k}.joblib"))
            X_test = X_test[list(model.feature_names_in_)]
            p_test = pdy.loc[X_test.index].reset_index(drop=True)
            Xr = X_test.reset_index(drop=True)
            # sanity check: a 0-minute reallocation must reproduce the real z-scores
            X0, _ = reallocate(Xr, p_test, pamap, "sed", "mvpa", 0.0)
            err = max(np.abs(X0[ZCOL[x]] - Xr[ZCOL[x]]).max() for x in ACT)
            assert err < 1e-3, f"minutes->z conversion does not reproduce the data (max error {err})"
            r0 = risk_at(model, Xr, t_days)
            groups = subgroups(Xr, r0, prs_cuts, p_test["mvpa"].values, mvpa_cuts)
            rows = []
            for frm, to in pairs:
                feas_dir = {sgn: feasible_people(p_test, sup, frm, to, args.max_shift, sgn) for sgn in (1, -1)}
                for s in shifts:
                    feas = feas_dir[1 if s > 0 else -1]
                    Xn, _ = reallocate(Xr[feas], p_test[feas].reset_index(drop=True), pamap, frm, to, s)
                    dr = risk_at(model, Xn, t_days) - r0[feas]
                    for gvar, lab in groups.items():
                        lab = lab[feas]
                        for g in np.unique(lab):
                            m = lab == g
                            rows.append(dict(group_var=gvar, group=g, imp=imp, fold=k,
                                             pair=f"{frm}:{to}", shift=s, n=int(m.sum()),
                                             sum=dr[m].sum(), sumsq=(dr[m] ** 2).sum(),
                                             sum_base=r0[feas][m].sum(),
                                             horizon=args.horizon, max_shift=args.max_shift,
                                             feas=FEAS_MODE))
            pd.DataFrame(rows).to_csv(csv, mode="a", header=not csv.exists(), index=False)
            print(f"  imp {imp} fold {k} done")
            del model

    summarise(csv, args, out)


def pool(d, ci="folds"):
    """Estimate = mean change over all people in an imputation; Rubin across imputations.
    ci="folds"  : within-imputation variance = variance of the 5 fold means / 5. Each fold has its
                  own model and its own people, so this includes MODEL variability (default; same
                  logic as the fold-to-fold variation in part 1).
    ci="people" : variance of the person-level changes / n (conditional on the trained models;
                  much narrower)."""
    keys = ["group_var", "group", "pair", "shift", "imp"]
    g = d.groupby(keys)[["n", "sum", "sumsq", "sum_base"]].sum().reset_index()
    g["mean"] = g["sum"] / g.n
    if ci == "folds":
        f = d.assign(fm=d["sum"] / d.n).groupby(keys).fm.agg(["var", "count"]).reset_index()
        g = g.merge(f, on=keys)
        g["var_mean"] = g["var"] / g["count"]
    else:
        g["var_mean"] = (g.sumsq / g.n - g["mean"] ** 2) / (g.n - 1)
    rows = []
    for (gv, grp, pair, s), gg in g.groupby(["group_var", "group", "pair", "shift"]):
        r = rubin(gg["mean"].values, gg.var_mean.values)
        rows.append(dict(group_var=gv, group=grp, pair=pair, shift_min_per_day=s,
                         n_people=int(gg.n.mean()), baseline_risk_pct=100 * (gg.sum_base / gg.n).mean(),
                         change_pp=100 * r["estimate"], ci_low_pp=100 * r["ci_low"],
                         ci_high_pp=100 * r["ci_high"], n_imputations=len(gg), ci_type=ci))
    return pd.DataFrame(rows).sort_values(["group_var", "group", "pair", "shift_min_per_day"])


def halves(r):
    """n and mean baseline risk for the left (−, removing) and right (+, adding) half of a curve."""
    neg, pos = r[r.shift_min_per_day < 0], r[r.shift_min_per_day > 0]
    get = lambda h, c: h[c].iloc[0] if len(h) else float("nan")
    return dict(n_neg=get(neg, "n_people"), n_pos=get(pos, "n_people"),
                b_neg=get(neg, "baseline_risk_pct"), b_pos=get(pos, "baseline_risk_pct"))


def legend_label(line1, r):
    h = halves(r)
    return (f"{line1}\n[baseline risk {h['b_neg']:.1f}% (n₋ = {h['n_neg']:,.0f}) / "
            f"{h['b_pos']:.1f}% (n₊ = {h['n_pos']:,.0f})]")


def group_descriptions(gv, mvpa_cuts=None):
    """First legend line for each subgroup."""
    if gv == "mvpa_level" and mvpa_cuts is not None:
        lo, hi = mvpa_cuts
        return {"Low": f"Low (< {lo} min MVPA/day)", "Middle": f"Middle ({lo}–{hi} min MVPA/day)",
                "High": f"High (> {hi} min MVPA/day)"}
    if gv == "mvpa_level":
        return {g: f"{g} third of current MVPA" for g in GROUP_ORDER[gv]}
    if gv == "prs":
        return {g: f"{g} third of polygenic risk score" for g in GROUP_ORDER[gv]}
    if gv == "baseline_risk":
        return {g: f"{g} third of predicted {'{h}'}-y risk" for g in GROUP_ORDER[gv]}
    if gv == "age":
        return {g: f"{g} years" for g in GROUP_ORDER[gv]}
    return {g: g for g in GROUP_ORDER[gv]}


def mvpa_cut_text(data_path, imps):
    """MVPA tertile cut-points (min/day), as integers; a range if imputations differ."""
    try:
        model_df, aux = load_with_pa(data_path)
    except Exception as e:                      # figure still gets made, just without numbers
        print(f"(could not reload data for MVPA cut-points: {e})")
        return None
    cuts = np.array([np.quantile(per_day(split_imputation(model_df, aux, i)[1])["mvpa"], [1 / 3, 2 / 3])
                     for i in imps])
    fmt = lambda c: f"{c.min():.0f}" if round(c.min()) == round(c.max()) else f"{c.min():.0f}–{c.max():.0f}"
    return fmt(cuts[:, 0]), fmt(cuts[:, 1])


def n_halves(r):
    n_neg = r.loc[r.shift_min_per_day < 0, "n_people"]
    n_pos = r.loc[r.shift_min_per_day > 0, "n_people"]
    return f"n = {n_neg.iloc[0] if len(n_neg) else 0:,} (−) / {n_pos.iloc[0] if len(n_pos) else 0:,} (+)"


def with_zero(r):
    x = np.r_[r.shift_min_per_day.values, 0]
    o = np.argsort(x)
    return (x[o], np.r_[r.change_pp.values, 0][o], np.r_[r.ci_low_pp.values, 0][o],
            np.r_[r.ci_high_pp.values, 0][o])


def summarise(csv, args, out):
    d = pd.read_csv(csv)
    if "feas" not in d.columns:
        raise SystemExit("fold_sums.csv only has rows from the old version; rerun the computation.")
    d = d[(d.horizon == args.horizon) & (d.max_shift == args.max_shift) & (d.feas == FEAS_MODE)]
    res = pool(d, args.ci)
    xlabel = "Minutes per day moved\n(positive: first → second behaviour; negative: reverse)"
    ylabel = f"Change in predicted {args.horizon:g}-year\nCVD risk (percentage points, 95% CI)"

    # ---- main figure: everybody
    allr = res[res.group_var == "all"]
    allr.drop(columns=["group_var", "group"]).to_csv(out / "reallocation_curves.csv", index=False)
    print(allr.drop(columns=["group_var", "group"]).round(3).to_string(index=False))
    fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=300)
    for pair, r in allr.groupby("pair"):
        frm, to = pair.split(":")
        x, y, lo, hi = with_zero(r)
        c = COLORS.get(pair)
        ax.plot(x, y, "o-", ms=3, color=c, label=legend_label(f"{NICE[frm]} → {NICE[to]}", r))
        ax.fill_between(x, lo, hi, color=c, alpha=0.15, lw=0)
    ax.axhline(0, color="k", lw=0.8)
    ax.axvline(0, color="grey", lw=0.6, ls=":")
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.set_title(f"Reallocating time between behaviours (mean predicted {args.horizon:g}-y risk "
                 f"as observed: {allr.baseline_risk_pct.mean():.1f}%)", fontsize=9)
    ax.legend(fontsize=6.5, frameon=False, labelspacing=0.9)
    fig.tight_layout()
    fig.savefig(out / "reallocation_curves.png")
    plt.close(fig)

    # ---- subgroup figures: one panel per pair, one line per subgroup
    mvpa_cuts = mvpa_cut_text(args.data, sorted(d.imp.unique())) if (d.group_var == "mvpa_level").any() else None
    for gv, title in GROUP_TITLES.items():
        desc = {g: t.replace("{h}", f"{args.horizon:g}") for g, t in group_descriptions(gv, mvpa_cuts).items()}
        sub = res[res.group_var == gv]
        if sub.empty:
            continue
        sub.drop(columns=["group_var"]).to_csv(out / f"reallocation_by_{gv}.csv", index=False)
        prs = sorted(sub.pair.unique(), key=lambda p: list(COLORS).index(p) if p in COLORS else 9)
        fig, axes = plt.subplots(1, len(prs), figsize=(4.2 * len(prs), 3.8), dpi=300, sharey=True)
        cmap = plt.get_cmap("viridis")
        order = [g for g in GROUP_ORDER[gv] if g in set(sub.group)]
        for ax, pair in zip(np.atleast_1d(axes), prs):
            frm, to = pair.split(":")
            for i, g in enumerate(order):
                r = sub[(sub.pair == pair) & (sub.group == g)]
                x, y, lo, hi = with_zero(r)
                c = cmap(i / max(len(order) - 1, 1) * 0.85)
                ax.plot(x, y, "o-", ms=2.5, color=c, label=legend_label(desc.get(g, g), r))
                ax.fill_between(x, lo, hi, color=c, alpha=0.12, lw=0)
            ax.axhline(0, color="k", lw=0.8)
            ax.axvline(0, color="grey", lw=0.6, ls=":")
            ax.set_title(f"{NICE[frm]} → {NICE[to]}", fontsize=9)
            ax.set_xlabel(xlabel, fontsize=7)
            ax.legend(fontsize=5.5, frameon=False, labelspacing=0.9)
        np.atleast_1d(axes)[0].set_ylabel(ylabel, fontsize=8)
        fig.suptitle(f"Reallocation curves by {title[0].lower() + title[1:]}", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / f"reallocation_by_{gv}.png")
        plt.close(fig)
    print(f"Saved in {out.resolve()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="results_tmp.csv") #"P:/H1_Scapis/Data/Imputed datasets/imputed_datasets_long_final.csv")
    ap.add_argument("--imps", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--horizon", type=float, default=8, help="years")
    ap.add_argument("--max-shift", type=float, default=30, help="minutes per day")
    ap.add_argument("--step", type=float, default=10)
    ap.add_argument("--pairs", nargs="+", default=["sed:mvpa", "sed:lipa", "lipa:mvpa"])
    ap.add_argument("--out", default="reallocation_results")
    ap.add_argument("--ci", choices=["folds", "people"], default="folds",
                    help="folds: CI includes model variability (default); people: conditional on the models")
    main(ap.parse_args())
