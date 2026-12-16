#%%
"""
Q: How PA changes the whole risk curve over follow-up timewindow

Three figures, each answering a different question:

  1. risk_over_time_by_sex.png  — MODEL, population level
     Mean predicted cumulative CVD risk over follow-up for everybody (out-of-fold predictions),
     under three scenarios: as observed, 30 min/day moved sedentary -> MVPA, and 30 min/day
     moved MVPA -> sedentary. Men and women in separate panels (very different baseline risk).
     Same people in all three scenarios (those who have 30 min of each to give/receive).

  2. typical_person.png  — MODEL, one illustrative (synthetic) person
     A "typical" person of a chosen sex and age group (median/most common value of every other
     variable in that subgroup — not a real participant) given three realistic activity
     compositions: low / average / high MVPA (the average day of people around the 10th, 50th
     and 90th percentile of MVPA share in that subgroup). Line = mean over all models,
     band = range over the models (shows model variability, not a CI).

  3. km_by_mvpa.png  — DATA, no model
     Observed (Kaplan–Meier) cumulative CVD incidence by fifths of MVPA minutes/day.
     Unadjusted: groups also differ in sex, age, etc. Shows what the raw data look like, as a
     sanity check for the model-based figures.

Run (from the folder with exp_Main_PA/ ...):
  python risk_over_time.py                         # all 5 imputations x 5 folds, ~5-10 min
  python risk_over_time.py --imps 1                # quicker
  python risk_over_time.py --person-sex female --person-age 1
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
from sksurv.nonparametric import kaplan_meier_estimator

from survival_analysis import prepare_data
from evaluate_added_value import EXP_FULL, YEAR
from pa_composition import ACT, NICE, PAMap, load_with_pa, per_day, reallocate, split_imputation, support

T_GRID_Y = np.linspace(0, 9, 91)
X_LIM = (2, 9)        # follow-up starts at 2 y; few people are followed beyond ~9 y
SCEN = [("As observed", None, "#555555", "-"),
        ("30 min/day sedentary → MVPA", ("sed", "mvpa", 30), "#2ca02c", "-"),
        ("30 min/day MVPA → sedentary", ("sed", "mvpa", -30), "#d62728", "--")]
AGE_LAB = {0: "50–54", 1: "55–59", 2: "60–65"}


def risk_curves(model, X):
    S = model.predict_survival_function(X, return_array=True)
    idx = np.searchsorted(model.unique_times_, T_GRID_Y * YEAR, side="right") - 1
    R = np.zeros((len(X), len(T_GRID_Y)))
    ok = idx >= 0
    R[:, ok] = 1 - S[:, idx[ok]]
    return R


def typical_person(Xall, pdy, sex, age, pamap):
    """Synthetic typical person + three compositions (low/average/high MVPA)."""
    m = (Xall["Sex"] == sex) & (Xall["Age_group"] == age)
    sub, psub = Xall[m], pdy[m.values]
    row = {}
    groups = {}
    for c in Xall.columns:
        block = next((b for b in ("Smoking_", "Marital_status_") if c.startswith(b)), None)
        if block:
            groups.setdefault(block, []).append(c)
        elif sub[c].nunique() > 10:
            row[c] = sub[c].median()
        else:
            row[c] = sub[c].mode().iloc[0]
    for cols in groups.values():                       # one-hot blocks: most common category
        top = sub[cols].sum().idxmax()
        for c in cols:
            row[c] = float(c == top)
    share = psub["mvpa"] / psub["wear"]
    wear, vd = psub["wear"].median(), 7.0
    profiles = {}
    for name, q in (("Low MVPA", 10), ("Average", 50), ("High MVPA", 90)):
        near = (share - share.quantile(q / 100)).abs() <= share.std() * 0.1
        comp = {a: (psub.loc[near, a] / psub.loc[near, "wear"]).mean() for a in ACT}
        tot = sum(comp.values())
        mins = {a: comp[a] / tot * wear for a in ACT}
        z = pamap.to_z({a: np.array([mins[a]]) for a in ACT}, np.array([vd]), np.array([wear]))
        r = dict(row)
        r.update({k: v[0] for k, v in z.items()})
        profiles[name] = (r, mins)
    return profiles


def main(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cv = json.load(open(Path(EXP_FULL, "cv_indices.json")))
    model_df, aux = load_with_pa(args.data)
    sex_code = 0 if args.person_sex == "male" else 1

    pop = {sx: {s[0]: [] for s in SCEN} for sx in ("Men", "Women")}
    n_pop = {"Men": 0, "Women": 0}
    person = {}
    person_mins = None
    for imp in args.imps:
        d, a = split_imputation(model_df, aux, imp)
        pamap, pdy = PAMap().fit(d, a), per_day(a)
        sup = support(pdy)
        _, _, Xall, _ = prepare_data(d, test_index=[])      # everyone, encoded like the models
        profiles = None
        for k in args.folds:
            X_test, _, _, _ = prepare_data(d, test_index=cv[f"fold_{k}"]["test"])
            model = joblib.load(Path(EXP_FULL, "saved_models", f"rsf_imp{imp}_fold{k}.joblib"))
            cols = list(model.feature_names_in_)
            if profiles is None:
                profiles = typical_person(Xall[cols], pdy, sex_code, args.person_age, pamap)
                person_mins = {n: m for n, (_, m) in profiles.items()}
            X_test = X_test[cols]
            p = pdy.loc[X_test.index].reset_index(drop=True)
            Xr = X_test.reset_index(drop=True)
            feas = ((p.sed - 30 >= sup["sed"][0]) & (p.sed + 30 <= sup["sed"][1]) &
                    (p.mvpa - 30 >= sup["mvpa"][0]) & (p.mvpa + 30 <= sup["mvpa"][1])).values
            Xf, pf = Xr[feas].reset_index(drop=True), p[feas].reset_index(drop=True)
            sexlab = np.where(Xf["Sex"].values == 0, "Men", "Women")
            for name, change, *_ in SCEN:
                Xs = Xf if change is None else reallocate(Xf, pf, pamap, *change)[0]
                R = risk_curves(model, Xs)
                for sx in ("Men", "Women"):
                    pop[sx][name].append(R[sexlab == sx].sum(axis=0))
            for sx in ("Men", "Women"):
                n_pop[sx] += int((sexlab == sx).sum())
            Xp = pd.DataFrame([r for r, _ in profiles.values()])[cols]
            R = risk_curves(model, Xp)
            for i, name in enumerate(profiles):
                person.setdefault(name, []).append(R[i])
            print(f"imp {imp} fold {k} done")
            del model

    #figure 1: population, by sex
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), dpi=300, sharey=True)
    rows = []
    for ax, sx in zip(axes, ("Men", "Women")):
        for name, _, c, ls in SCEN:
            curve = 100 * np.sum(pop[sx][name], axis=0) / n_pop[sx]
            ax.plot(T_GRID_Y, curve, ls, color=c, lw=1.6, label=name)
            rows += [dict(sex=sx, scenario=name, years=t, risk_pct=v) for t, v in zip(T_GRID_Y, curve)]
        ax.set_title(f"{sx} (n per imputation ≈ {n_pop[sx] // len(args.imps):,})", fontsize=9)
        ax.set_xlabel("Years since baseline")
        ax.set_xlim(*X_LIM)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Mean predicted cumulative CVD risk (%)")
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "risk_over_time_by_sex.png")
    pd.DataFrame(rows).to_csv(out / "risk_over_time_by_sex.csv", index=False)
    plt.close(fig)

    # fig 2: typical person
    fig, ax = plt.subplots(figsize=(6, 4), dpi=300)
    colors = {"Low MVPA": "#d62728", "Average": "#555555", "High MVPA": "#2ca02c"}
    rows = []
    for name, curves in person.items():
        C = 100 * np.array(curves)
        m = person_mins[name]
        lab = f"{name}: sed {m['sed']:.0f}, light {m['lipa']:.0f}, MVPA {m['mvpa']:.0f} min/day"
        ax.plot(T_GRID_Y, C.mean(axis=0), color=colors[name], lw=1.8, label=lab)
        ax.fill_between(T_GRID_Y, C.min(axis=0), C.max(axis=0), color=colors[name], alpha=0.12, lw=0)
        rows += [dict(profile=name, years=t, risk_pct=v) for t, v in zip(T_GRID_Y, C.mean(axis=0))]
    who = f"{'Man' if sex_code == 0 else 'Woman'}, {AGE_LAB[args.person_age]} y"
    ax.set_title(f"Typical person ({who}; all other variables at the subgroup's typical value)", fontsize=8)
    ax.set_xlabel("Years since baseline")
    ax.set_xlim(*X_LIM)
    ax.set_ylabel("Predicted cumulative CVD risk (%)")
    ax.legend(fontsize=6.5, frameon=False, loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "typical_person.png")
    pd.DataFrame(rows).to_csv(out / "typical_person.csv", index=False)
    plt.close(fig)

    # fig 3: raw data, Kaplan-Meier by MVPA fifths (first imputation used) - OBS: this is 
    # just a sanity check to start with, hasnt got anything to do with our experiments!
    d, a = split_imputation(model_df, aux, args.imps[0])
    mv = per_day(a)["mvpa"]
    q = pd.qcut(mv, 5, labels=False)
    fig, ax = plt.subplots(figsize=(6, 4), dpi=300)
    cmap = plt.get_cmap("viridis")
    for g in range(5):
        m = (q == g).values
        t, s = kaplan_meier_estimator(d.CVD.values[m].astype(bool), d.time_days.values[m].astype(float))
        ax.step(t / YEAR, 100 * (1 - s), where="post", color=cmap(g / 4 * 0.9),
                label=f"MVPA {mv[m].min():.0f}–{mv[m].max():.0f} min/day (n={m.sum():,})")
    ax.set_xlabel("Years since baseline")
    ax.set_xlim(*X_LIM)
    ax.set_ylabel("Observed cumulative CVD incidence (%)")
    ax.set_title("Observed data (Kaplan–Meier), by fifths of MVPA — unadjusted", fontsize=9)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "km_by_mvpa.png")
    plt.close(fig)
    print(f"Saved in {out.resolve()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="P:/H1_Scapis/Data/Imputed datasets/imputed_datasets_long_final.csv")
    ap.add_argument("--imps", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--person-sex", choices=["male", "female"], default="male")
    ap.add_argument("--person-age", type=int, choices=[0, 1, 2], default=2, help="0=50-54, 1=55-59, 2=60-65")
    ap.add_argument("--out", default="risk_over_time_results")
    main(ap.parse_args())
