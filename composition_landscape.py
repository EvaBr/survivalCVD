#%%
"""
README: 

For answering the question: "How does predicted CVD risk depend on how the day is split between sedentary time,
light PA and MVPA?"

How it works (a compositional partial-dependence plot):
  * The composition is described by the SHARES of wear time: sedentary %, MVPA %, and light PA %
    (= 100 - the other two, so only two axes are needed).
  * For every point (sed %, MVPA %) of a grid, EVERY person in a test fold is given that
    composition of their OWN daily wear time (so total wear time is unchanged); all other
    variables stay as they are. The model of that fold predicts their risk at HORIZON years and
    the risks are averaged. -> one number per grid point = "the average predicted risk in this
    cohort if everybody had this day".
  * Grid points where (almost) nobody in the real data has such a day are masked (grey):
    forests cannot extrapolate, so predictions there would be meaningless.
    A cell is shown only if >= --min-count real people have a composition inside that cell.
  * The black cross marks the cohort's average composition; thin contours show where the real
    data is (density of observed people).

Read it as: colour change along a direction = how risk changes when time is moved between
behaviours. Straight horizontal move = sedentary <-> light; vertical = MVPA <-> light;
diagonal (up-left) = sedentary -> MVPA. The reallocation curves (reallocation_curves.py)
are the precise, quantified version of a few of these directions.

Output (landscape_results/): composition_landscape.png, landscape_grid.csv, cells_done.csv (resume)
Run:
  python composition_landscape.py                  # imputation 1, ~15-30 min
  python composition_landscape.py --imps 1 2 3     # average over more imputations (slower)
Options: --horizon 8 --n-grid 20 --min-count 20 --n-sample 1500 (people per fold used for averaging)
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
from evaluate_added_value import EXP_FULL, YEAR
from pa_composition import PAMap, load_with_pa, per_day, risk_at, set_shares, split_imputation


def grid_and_mask(pdy, n_grid, min_count):
    sh = pd.DataFrame({a: pdy[a] / pdy["wear"] for a in ["sed", "lipa", "mvpa"]})
    sx = np.linspace(*np.percentile(sh.sed, [0.5, 99.5]), n_grid)
    sy = np.linspace(*np.percentile(sh.mvpa, [0.5, 99.5]), n_grid)
    hx, hy = (sx[1] - sx[0]) / 2, (sy[1] - sy[0]) / 2
    cells = []
    for i, my in enumerate(sy):
        for j, sx_ in enumerate(sx):
            cnt = int(((sh.sed - sx_).abs() <= hx).mul((sh.mvpa - my).abs() <= hy).sum())
            ok = cnt >= min_count and (1 - sx_ - my) > 0
            cells.append(dict(i=i, j=j, sed=sx_, mvpa=my, lipa=1 - sx_ - my, n_obs=cnt, show=ok))
    return pd.DataFrame(cells), sh, sx, sy


def main(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    done_csv = out / "cells_done.csv"
    cv = json.load(open(Path(EXP_FULL, "cv_indices.json")))
    model_df, aux = load_with_pa(args.data)
    t_days = args.horizon * YEAR
    rng = np.random.default_rng(11)
    done = pd.read_csv(done_csv) if done_csv.exists() else pd.DataFrame(columns=["imp", "fold"])
    done_keys = set(zip(done.imp, done.fold))

    # grid is defined on imputation 1 so that all imputations use the same points
    d1, a1 = split_imputation(model_df, aux, 1)
    cells, shares_obs, sx, sy = grid_and_mask(per_day(a1), args.n_grid, args.min_count)
    show = cells[cells.show]
    print(f"{len(show)} of {len(cells)} grid points have enough real data and will be computed")

    for imp in args.imps:
        d, a = split_imputation(model_df, aux, imp)
        pamap = PAMap().fit(d, a)
        pdy = per_day(a)
        for k in args.folds:
            if (imp, k) in done_keys:
                continue
            X_test, _, _, _ = prepare_data(d, test_index=cv[f"fold_{k}"]["test"])
            model = joblib.load(Path(EXP_FULL, "saved_models", f"rsf_imp{imp}_fold{k}.joblib"))
            X_test = X_test[list(model.feature_names_in_)]
            if args.n_sample and len(X_test) > args.n_sample:
                X_test = X_test.loc[rng.choice(X_test.index, args.n_sample, replace=False)]
            p_test = pdy.loc[X_test.index].reset_index(drop=True)
            Xr = X_test.reset_index(drop=True)
            rows = []
            for c in show.itertuples():
                Xn = set_shares(Xr, p_test, pamap, {"sed": c.sed, "lipa": c.lipa, "mvpa": c.mvpa})
                r = risk_at(model, Xn, t_days)
                rows.append(dict(imp=imp, fold=k, i=c.i, j=c.j, n=len(r), sum_risk=r.sum()))
            pd.DataFrame(rows).to_csv(done_csv, mode="a", header=not done_csv.exists(), index=False)
            print(f"imp {imp} fold {k} done")
            del model

    res = pd.read_csv(done_csv)
    res = res[res.imp.isin(args.imps)]
    per_imp = res.groupby(["imp", "i", "j"])[["n", "sum_risk"]].sum()
    per_imp["risk"] = per_imp.sum_risk / per_imp.n
    grid = per_imp.groupby(["i", "j"]).risk.mean().reset_index().merge(cells, on=["i", "j"])
    grid.to_csv(out / "landscape_grid.csv", index=False)

    Z = np.full((len(sy), len(sx)), np.nan)
    for r in grid.itertuples():
        Z[r.i, r.j] = r.risk * 100
    fig, ax = plt.subplots(figsize=(6.2, 5), dpi=300)
    ax.set_facecolor("#e6e6e6")
    pm = ax.pcolormesh(sx * 100, sy * 100, np.ma.masked_invalid(Z), cmap="RdYlBu_r", shading="nearest")
    fig.colorbar(pm, ax=ax, label=f"Mean predicted {args.horizon:g}-year CVD risk (%)")
    H, xe, ye = np.histogram2d(shares_obs.sed * 100, shares_obs.mvpa * 100, bins=30)
    # contours enclosing the densest regions that contain 50% (inner) and 90% (outer) of participants
    hs = np.sort(H.ravel())[::-1]
    cum = np.cumsum(hs) / hs.sum()
    levels = sorted({hs[np.searchsorted(cum, q)] for q in (0.9, 0.5)})
    ax.contour((xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2, H.T,
               levels=levels, colors="k", linewidths=0.6, alpha=0.7)
    ax.plot(shares_obs.sed.mean() * 100, shares_obs.mvpa.mean() * 100, "kx", ms=9, mew=2)  # average day (caption)
    # axes limited to the computed (non-grey) region plus half a cell
    hx, hy = (sx[1] - sx[0]) * 50, (sy[1] - sy[0]) * 50
    ax.set_xlim(grid.sed.min() * 100 - hx, grid.sed.max() * 100 + hx)
    ax.set_ylim(max(0, grid.mvpa.min() * 100 - hy), grid.mvpa.max() * 100 + hy)
    ax.set_xlabel("Sedentary time (% of wear time)")
    ax.set_ylabel("MVPA (% of wear time)")
    ax.set_title("Light PA = remaining % of wear time", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "composition_landscape.png")
    print(f"Saved in {out.resolve()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="P:/H1_Scapis/Data/Imputed datasets/imputed_datasets_long_final.csv")
    ap.add_argument("--imps", type=int, nargs="+", default=[1])
    ap.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--horizon", type=float, default=8)
    ap.add_argument("--n-grid", type=int, default=20)
    ap.add_argument("--min-count", type=int, default=20)
    ap.add_argument("--n-sample", type=int, default=1500)
    ap.add_argument("--out", default="landscape_results")
    main(ap.parse_args())
