"""
km_by_mvpa.py — observed CVD incidence by fifths of daily MVPA (raw data, no model, unadjusted)

Kaplan–Meier cumulative incidence (1 − survival) for five equal-sized groups of MVPA minutes per
valid day, using the same participants as the models (imputation 1 by default).
Output: km_results/km_by_mvpa.png and km_by_mvpa.csv (n, events, observed 5- and 8-year incidence).

Run:  python km_by_mvpa.py            (options: --data, --imp, --groups)
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sksurv.nonparametric import kaplan_meier_estimator

from pa_composition import load_with_pa, per_day, split_imputation

YEAR = 365.25

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="P:/H1_Scapis/Data/Imputed datasets/imputed_datasets_long_final.csv")
ap.add_argument("--imp", type=int, default=1)
ap.add_argument("--groups", type=int, default=5)
ap.add_argument("--out", default="km_results")
args = ap.parse_args()

d, a = split_imputation(*load_with_pa(args.data), args.imp)
mvpa = per_day(a)["mvpa"]
grp = pd.qcut(mvpa, args.groups, labels=False)
risk_at = lambda t, s, yr: 100 * (1 - s[np.searchsorted(t, yr * YEAR, side="right") - 1])

out = Path(args.out)
out.mkdir(exist_ok=True)
fig, ax = plt.subplots(figsize=(6, 4), dpi=300)
rows = []
for g in range(args.groups):
    m = (grp == g).values
    t, s = kaplan_meier_estimator(d.CVD.values[m].astype(bool), d.time_days.values[m].astype(float))
    lab = f"{mvpa[m].min():.0f}–{mvpa[m].max():.0f} min/day"
    ax.step(t / YEAR, 100 * (1 - s), where="post", color=plt.cm.viridis(g / (args.groups - 1) * 0.9), label=lab)
    rows.append(dict(group=g + 1, mvpa_min_per_day=lab, n=int(m.sum()), events=int(d.CVD.values[m].sum()),
                     incidence_5y_pct=risk_at(t, s, 5), incidence_8y_pct=risk_at(t, s, 8)))
ax.set(xlim=(2, 9), xlabel="Years since baseline", ylim=(None,10), ylabel="Observed cumulative CVD incidence (%)")
ax.set_title("Observed CVD incidence by fifths of daily MVPA (Kaplan–Meier, unadjusted)", fontsize=9)
ax.legend(title="MVPA", fontsize=7, title_fontsize=7, frameon=False, loc="upper left")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(out / "km_by_mvpa.png")
tab = pd.DataFrame(rows)
tab.to_csv(out / "km_by_mvpa.csv", index=False)
print(tab.round(2).to_string(index=False))
