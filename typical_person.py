#%%
"""
Plot illustrative example: a typical man and a typical woman

For ONE chosen age group, builds a typical man/woman: every non-PA variable is set
to the median (continuous) or most common value (categories) of men / women in that age group.
These are CONSTRUCTED, not real participants.

Each of them is given three realistic activity days, taken from real people of the same sex and
age group: the average composition of people around the 10th ("low MVPA"), 50th ("average") and
90th ("high MVPA") percentile of MVPA share, scaled to the subgroup's median wear time.

All 25 models (5 imputations x 5 folds) predict the cumulative CVD risk curve for the 6 profiles.
Two figures (men, women; same y-axis so they can be compared): colour = activity day
(red low / grey average / green high). Lines = mean over the 25 models; --bands adds the range over the models
(off by default: six overlapping bands make the figure hard to read; the summary CSV has the numbers).

Output (typical_person_results/): typical_person_age<k>_men.png, _women.png, .csv (curves) and
typical_person_age<k>_summary.csv (the minutes/day of each profile and risk at 5 and 8 y).

Run:  python typical_person.py                 # age group 60-65 (default)
      python typical_person.py --age 1         # 55-59   (0 = 50-54, 1 = 55-59, 2 = 60-65)
Label the figure as ILLUSTRATIVE in ppaper: one constructed person, not an average effect.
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
from evaluate_added_value import EXP_FULL
from pa_composition import PAMap, load_with_pa, per_day, split_imputation
from risk_over_time import AGE_LAB, T_GRID_Y, X_LIM, risk_curves, typical_person

COLORS = {"Low MVPA": "#d62728", "Average": "#555555", "High MVPA": "#2ca02c"}
SEXES = {0: ("Man", "-"), 1: ("Woman", "-")}


def main(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cv = json.load(open(Path(EXP_FULL, "cv_indices.json")))
    model_df, aux = load_with_pa(args.data)
    curves = {}                    # (sex, profile) -> list of curves (one per model)
    minutes = {}                   # (sex, profile) -> list of minutes/day dicts (one per imputation)
    for imp in args.imps:
        d, a = split_imputation(model_df, aux, imp)
        pamap, pdy = PAMap().fit(d, a), per_day(a)
        _, _, Xall, _ = prepare_data(d, test_index=[])            # everyone, encoded like the models
        profiles = None
        for k in args.folds:
            model = joblib.load(Path(EXP_FULL, "saved_models", f"rsf_imp{imp}_fold{k}.joblib"))
            cols = list(model.feature_names_in_)
            if profiles is None:
                profiles = {sex: typical_person(Xall[cols], pdy, sex, args.age, pamap) for sex in SEXES}
                for sex, prof in profiles.items():
                    for name, (_, mins) in prof.items():
                        minutes.setdefault((sex, name), []).append(mins)
            rows, keys = [], []
            for sex, prof in profiles.items():
                for name, (row, _) in prof.items():
                    rows.append(row)
                    keys.append((sex, name))
            R = risk_curves(model, pd.DataFrame(rows)[cols])
            for key, r in zip(keys, R):
                curves.setdefault(key, []).append(100 * r)
            print(f"imp {imp} fold {k} done")
            del model

    age = AGE_LAB[args.age]
    long_rows, summ = [], []
    top = (lambda C: C.max()) if args.bands else (lambda C: C.mean(axis=0).max())
    ymax = 1.05 * max(top(np.array(c)) for c in curves.values())     # same y-axis for both figures
    for sex, (sexlab, _) in SEXES.items():             # one figure per sex, same y-axis for comparison
        fig, ax = plt.subplots(figsize=(6.5, 4.4), dpi=300)
        for name, c in COLORS.items():
            C = np.array(curves[(sex, name)])
            mins = pd.DataFrame(minutes[(sex, name)]).mean()
            lab = (f"{'Average MVPA' if name == 'Average' else name}: "
                   f"sed {mins.sed:.0f}, light {mins.lipa:.0f}, MVPA {mins.mvpa:.0f} min/day")
            ax.plot(T_GRID_Y, C.mean(axis=0), "-", color=c, lw=1.8, label=lab)
            if args.bands:
                ax.fill_between(T_GRID_Y, C.min(axis=0), C.max(axis=0), color=c, alpha=0.12, lw=0)
            long_rows += [dict(sex=sexlab, profile=name, years=t, risk_pct=v, risk_min=lo, risk_max=hi)
                          for t, v, lo, hi in zip(T_GRID_Y, C.mean(axis=0), C.min(axis=0), C.max(axis=0))]
            at = lambda y: C.mean(axis=0)[np.argmin(np.abs(T_GRID_Y - y))]
            summ.append(dict(sex=sexlab, age=age, profile=name, sed_min=mins.sed, light_min=mins.lipa,
                             mvpa_min=mins.mvpa, risk_5y_pct=at(5), risk_8y_pct=at(8), n_models=len(C)))
        ax.set_xlim(*X_LIM)
        ax.set_ylim(0, ymax)
        ax.set_xlabel("Years since baseline")
        ax.set_ylabel("Predicted cumulative CVD risk (%)")
        ax.set_title(f"A typical {sexlab.lower()} aged {age} with three different activity profiles", fontsize=10) #\n"
                     #f"(constructed profile; lines = mean of {len(C)} models"
                     #+ ("; bands = range across models)" if args.bands else ")"), fontsize=10)
        ax.legend(fontsize=8.5, frameon=False, loc="upper left")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / f"typical_person_age{args.age}_{'men' if sex == 0 else 'women'}.png")
        plt.close(fig)
    pd.DataFrame(long_rows).to_csv(out / f"typical_person_age{args.age}.csv", index=False)
    s = pd.DataFrame(summ)
    s.to_csv(out / f"typical_person_age{args.age}_summary.csv", index=False)
    print(s.round(2).to_string(index=False))
    print(f"Saved in {out.resolve()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="P:/H1_Scapis/Data/Imputed datasets/imputed_datasets_long_final.csv")
    ap.add_argument("--age", type=int, choices=[0, 1, 2], default=2, help="0=50-54, 1=55-59, 2=60-65")
    ap.add_argument("--imps", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--out", default="typical_person_results")
    ap.add_argument("--bands", action="store_true", help="add the range across the 25 models as light bands")
    main(ap.parse_args())
