
"""
Q: Does physical activity (PA) add any predictive value?

Compares the saved RSF models WITH PA (exp_Main_PA) and WITHOUT PA (exp_Main_noPA)
on exactly the same test folds and imputations (both experiments share cv_indices.json).

For every imputation x fold, on the held-out test fold, it computes for both models:
    - Harrell's C                        (overall ranking of risk)
    - Uno's C (IPCW, truncated at TAU)   (less sensitive to the censoring pattern)
    - time-dependent AUC at 5 and 8 years (can you tell who gets CVD before t?)
    - Brier score at 5 and 8 years, and IBS over [2.5, 8] years (accuracy of the predicted probabilities)
    - IPA = 1 - IBS_model / IBS_KaplanMeier  (% improvement over a "no-information" model)
    - predicted vs observed 8-year risk (calibration)

Uncertainty:
    * within an imputation: paired bootstrap of each test fold (same resampled people for
      both models -> the difference PA - noPA gets a proper paired SE). The 5 test folds are
      disjoint, so var(mean over folds) = sum_k var_k / K^2.
    * across imputations: Rubin's rules.
    This is uncertainty conditional on the trained models (test-sampling variability), which
    is the standard for held-out evaluation.

Produced outputs (in OUT_DIR):
    metrics_per_run.csv       one row per imputation x fold x model (+ the PA-noPA difference)
    pooled_summary.csv        Rubin-pooled estimate, 95% CI for each model and for the difference
    calibration_8y.png/.csv   decile calibration plot at 8 years, both models
    delta_per_run.png         paired differences per fold/imputation (shows consistency)

Run from the folder that contains exp_Main_PA/, exp_Main_noPA/ and survival_analysis.py:
    python evaluate_added_value.py --data "your_path_to.csv"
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
from scipy import stats
from sksurv.metrics import (concordance_index_censored, concordance_index_ipcw,
                            cumulative_dynamic_auc)
from sksurv.nonparametric import CensoringDistributionEstimator, kaplan_meier_estimator

from survival_analysis import prepare_data

_trapz = getattr(np, "trapezoid", None) or np.trapz   # numpy>=2 renamed trapz

#%% 
#  SET PARAMETERS:

EXP_FULL = "exp_Main_PA"      # model with PA
EXP_BASE = "exp_Main_noPA"    # nested model without PA
# same column handling as in main.py; the PA model keeps lipa_z / mvpa_z / sed_z
DROP_COLS = ['wearTimeTotal', 'total_PA_z', 'lipa', 'sed', 'mvpa', 'total_PA', 'PRS',
             'validDays', 'wearTimeDaily', 'Age']
YEAR = 365.25
HORIZONS_Y = [5, 8]                          # time points for AUC / Brier
IBS_GRID_Y = np.linspace(2.5, 8, 23)         # IBS over 2.5..8 y (follow-up starts at 2 y; first event ~day 810)
TAU_Y = 8                                    # truncation for Uno's C
CAL_HORIZON_Y = 8                            # calibration horizon
N_CAL_GROUPS = 10

METRICS = ["Harrell_C", "Uno_C"] + [f"AUC_{h}y" for h in HORIZONS_Y] + \
          [f"Brier_{h}y" for h in HORIZONS_Y] + ["IBS", "IBS_KM", "IPA"]
LOWER_IS_BETTER = {"IBS", "IBS_KM"} | {f"Brier_{h}y" for h in HORIZONS_Y}


#HELPER FUNCTIONS
def load_data(path):
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    df = df.dropna(axis=0, how="any")
    return df.drop(columns=["Subject"])


def surv_at(model, X, times):
    """Predicted survival S(t|x) at `times` (days); returns (n, len(times))."""
    S = model.predict_survival_function(X, return_array=True)           # over unique_times_
    idx = np.searchsorted(model.unique_times_, times, side="right") - 1
    out = np.ones((S.shape[0], len(times)))
    ok = idx >= 0
    out[:, ok] = S[:, idx[ok]]
    return out


def admin_censor(y, t_max):
    """Administratively censor at t_max (needed so IPCW never extrapolates beyond follow-up)."""
    y = y.copy()
    late = y["Time"] > t_max
    y["Status"][late] = False
    y["Time"][late] = t_max
    return y


class Evaluator:
    """Everything that depends only on the training fold (censoring distribution, KM)."""

    def __init__(self, y_train):
        self.y_train = y_train
        self.cens = CensoringDistributionEstimator().fit(y_train)
        self.ibs_times = IBS_GRID_Y * YEAR
        self.h_times = np.array(HORIZONS_Y) * YEAR
        self.tau = TAU_Y * YEAR
        # evaluation follow-up is cut a bit after the last horizon, safely inside train follow-up
        self.t_eval_max = min(self.ibs_times.max() * 1.05, y_train["Time"].max() - 1)
        # Kaplan-Meier "no-information" prediction (same for everybody)
        t_km, s_km = kaplan_meier_estimator(y_train["Status"], y_train["Time"])
        self.km_at = lambda t: s_km[np.clip(np.searchsorted(t_km, t, side="right") - 1, 0, None)]

    def brier_contrib(self, y, S, times):
        """Per-person IPCW Brier contributions (n, len(times)); mean over people = Brier score."""
        T, E = y["Time"], y["Status"]
        G_t = self.cens.predict_proba(times)                                # G(t)
        G_T = self.cens.predict_proba(np.minimum(T, self.t_eval_max))       # G(T_i)
        G_T = np.where(G_T > 0, G_T, np.inf)
        case = (T[:, None] <= times[None, :]) & E[:, None]
        ctrl = T[:, None] > times[None, :]
        return (S ** 2) * case / G_T[:, None] + ((1 - S) ** 2) * ctrl / G_t[None, :]

    def prepare(self, y_test, risk, S_ibs, S_h):
        """Pre-computes per-person pieces so that bootstrapping is cheap."""
        yt = admin_censor(y_test, self.t_eval_max)
        S_km_ibs = np.tile(self.km_at(self.ibs_times), (len(yt), 1))
        return dict(
            y=y_test, yt=yt, risk=risk, S_h=S_h,
            bs_ibs=self.brier_contrib(yt, S_ibs, self.ibs_times),
            bs_km=self.brier_contrib(yt, S_km_ibs, self.ibs_times),
            bs_h=self.brier_contrib(yt, S_h, self.h_times),
        )

    def metrics(self, p, idx=None):
        if idx is None:
            idx = np.arange(len(p["y"]))
        y, yt = p["y"][idx], p["yt"][idx]
        out = {}
        out["Harrell_C"] = concordance_index_censored(y["Status"], y["Time"], p["risk"][idx])[0]
        out["Uno_C"] = concordance_index_ipcw(self.y_train, yt, p["risk"][idx], tau=self.tau)[0]
        auc, _ = cumulative_dynamic_auc(self.y_train, yt, 1 - p["S_h"][idx], self.h_times)
        bs_h = p["bs_h"][idx].mean(axis=0)
        for j, h in enumerate(HORIZONS_Y):
            out[f"AUC_{h}y"] = auc[j]
            out[f"Brier_{h}y"] = bs_h[j]
        width = self.ibs_times[-1] - self.ibs_times[0]
        out["IBS"] = _trapz(p["bs_ibs"][idx].mean(axis=0), self.ibs_times) / width
        out["IBS_KM"] = _trapz(p["bs_km"][idx].mean(axis=0), self.ibs_times) / width
        out["IPA"] = 1 - out["IBS"] / out["IBS_KM"]
        return out


def rubin(q, u):
    """Rubin's rules. q: per-imputation estimates, u: per-imputation variances."""
    q, u = np.asarray(q, float), np.asarray(u, float)
    m = len(q)
    Q, W = q.mean(), u.mean()
    B = q.var(ddof=1) if m > 1 else 0.0
    T = W + (1 + 1 / m) * B
    if m > 1 and B > 0:
        r = (1 + 1 / m) * B / W
        dof = (m - 1) * (1 + 1 / r) ** 2
    else:
        dof = np.inf
    t = stats.t.ppf(0.975, dof) if np.isfinite(dof) else stats.norm.ppf(0.975)
    se = np.sqrt(T)
    p = 2 * stats.t.sf(abs(Q / se), dof) if np.isfinite(dof) else 2 * stats.norm.sf(abs(Q / se))
    return dict(estimate=Q, se=se, ci_low=Q - t * se, ci_high=Q + t * se, df=dof, p_vs_0=p,
                within_var=W, between_var=B)


def km_risk(y, t):
    if y["Status"].sum() == 0:
        return 0.0
    tt, ss = kaplan_meier_estimator(y["Status"], y["Time"])
    i = np.searchsorted(tt, t, side="right") - 1
    return 1 - (ss[i] if i >= 0 else 1.0)



def main(args):
    rng = np.random.default_rng(2026)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(Path(EXP_FULL, "cv_indices.json")) as f:
        cv = json.load(f)
    with open(Path(EXP_BASE, "cv_indices.json")) as f:
        assert json.load(f) == cv, "PA and noPA experiments do not use the same folds!"
    saved = {e: json.load(open(Path(e, "experiment_details.json")))["test_scores"]
             for e in (EXP_FULL, EXP_BASE)}

    df = load_data(args.data)
    rows, boot_store, cal_rows = [], {}, []
    cal_t = CAL_HORIZON_Y * YEAR

    for imp in args.imps:
        df_one = df[df.imputation == imp].drop(columns=["imputation"]).reset_index(drop=True)
        for k in args.folds:
            t0 = time.time()
            X_test_all, y_test, X_train_all, y_train = prepare_data(
                df_one, test_index=cv[f"fold_{k}"]["test"])
            ev = Evaluator(y_train)
            prepared = {}
            for name, exp in (("PA", EXP_FULL), ("noPA", EXP_BASE)):
                model = joblib.load(Path(exp, "saved_models", f"rsf_imp{imp}_fold{k}.joblib"))
                cols = list(model.feature_names_in_)
                missing = set(cols) - set(X_test_all.columns)
                assert not missing, f"{exp}: columns missing from data: {missing}"
                X_test = X_test_all[cols]
                risk = model.predict(X_test)
                S_ibs = surv_at(model, X_test, ev.ibs_times)
                S_h = surv_at(model, X_test, ev.h_times)
                prepared[name] = ev.prepare(y_test, risk, S_ibs, S_h)
                # sanity check: reproduce the C-index stored by main.py
                c = concordance_index_censored(y_test["Status"], y_test["Time"], risk)[0]
                c_saved = saved[exp][f"imp_{imp}"][k - 1]
                if c_saved is not None and abs(c - c_saved) > 1e-6:
                    print(f"  WARNING {exp} imp{imp} f{k}: C={c:.5f} but saved {c_saved:.5f} "
                          "-> data/preprocessing differs from training!")
                # calibration data at 8 y
                S_cal = surv_at(model, X_test, np.array([cal_t]))[:, 0]
                cal_rows.append(pd.DataFrame({"model": name, "imp": imp, "fold": k,
                                              "pred_risk": 1 - S_cal,
                                              "time": y_test["Time"], "event": y_test["Status"]}))
                del model

            # point estimates
            point = {n: ev.metrics(p) for n, p in prepared.items()}
            # paired bootstrap (same people for both models)
            n = len(y_test)
            boots = {n_: [] for n_ in ("PA", "noPA", "diff")}
            for _ in range(args.n_boot): #number of bootstraps
                idx = rng.integers(0, n, n)
                mp, mb = ev.metrics(prepared["PA"], idx), ev.metrics(prepared["noPA"], idx)
                boots["PA"].append(mp)
                boots["noPA"].append(mb)
                boots["diff"].append({m: mp[m] - mb[m] for m in METRICS})
            point["diff"] = {m: point["PA"][m] - point["noPA"][m] for m in METRICS}
            for name in ("PA", "noPA", "diff"):
                bvar = pd.DataFrame(boots[name]).var(ddof=1)
                rows.append({"imp": imp, "fold": k, "model": name, "n_test": n,
                             "n_events": int(y_test["Status"].sum()),
                             **point[name], **{f"bootvar_{m}": bvar[m] for m in METRICS}})
            print(f"imp {imp} fold {k}: Harrell C PA={point['PA']['Harrell_C']:.4f} "
                  f"noPA={point['noPA']['Harrell_C']:.4f}  diff={point['diff']['Harrell_C']:+.4f}"
                  f"  ({time.time() - t0:.0f}s)")

    per_run = pd.DataFrame(rows)
    per_run.to_csv(out_dir / "metrics_per_run.csv", index=False)

    # pooling: folds within imputation, then Rubin across imputations
    summary = []
    K = per_run.fold.nunique()
    for name in ("PA", "noPA", "diff"):
        sub = per_run[per_run.model == name]
        for m in METRICS:
            g = sub.groupby("imp")
            q = g[m].mean()                                   # mean over the K disjoint test folds
            u = g[f"bootvar_{m}"].sum() / K ** 2              # var of that mean
            res = rubin(q.values, u.values)
            res.update(model=name, metric=m,
                       n_runs_better=(int((sub[m] < 0).sum()) if m in LOWER_IS_BETTER
                                      else int((sub[m] > 0).sum())) if name == "diff" else None,
                       n_runs=len(sub))
            summary.append(res)
    summary = pd.DataFrame(summary)[["metric", "model", "estimate", "ci_low", "ci_high", "se",
                                     "p_vs_0", "df", "within_var", "between_var",
                                     "n_runs_better", "n_runs"]]
    summary.to_csv(out_dir / "pooled_summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print("\n=== Pooled (Rubin) results; 'diff' = PA minus noPA ===")
        print(summary[["metric", "model", "estimate", "ci_low", "ci_high", "p_vs_0",
                       "n_runs_better"]].round(4).to_string(index=False))
    print("Note: for Brier/IBS lower is better, so a NEGATIVE diff favours the PA model. "
          "p_vs_0 is only meaningful for 'diff'.")

    # calibration at 8 y (out-of-fold predictions; each person once per imputation)
    cal = pd.concat(cal_rows, ignore_index=True)
    cal_tab = []
    for (name, imp), g in cal.groupby(["model", "imp"]):
        g = g.copy()
        g["grp"] = pd.qcut(g.pred_risk, N_CAL_GROUPS, labels=False, duplicates="drop")
        for grp, gg in g.groupby("grp"):
            yy = np.array(list(zip(gg.event.astype(bool), gg.time.astype(float))),
                          dtype=[("Status", "?"), ("Time", "<f8")])
            cal_tab.append(dict(model=name, imp=imp, group=grp, n=len(gg),
                                predicted=gg.pred_risk.mean(), observed=km_risk(yy, cal_t)))
        yy = np.array(list(zip(g.event.astype(bool), g.time.astype(float))),
                      dtype=[("Status", "?"), ("Time", "<f8")])
        cal_tab.append(dict(model=name, imp=imp, group="ALL", n=len(g),
                            predicted=g.pred_risk.mean(), observed=km_risk(yy, cal_t)))
    cal_tab = pd.DataFrame(cal_tab)
    cal_tab.to_csv(out_dir / "calibration_8y.csv", index=False)
    overall = cal_tab[cal_tab.group == "ALL"].groupby("model")[["predicted", "observed"]].mean()
    overall["E/O"] = overall.predicted / overall.observed
    print(f"\n=== Overall calibration at {CAL_HORIZON_Y} y (mean over imputations) ===")
    print(overall.round(4).to_string())

    dec = cal_tab[cal_tab.group != "ALL"].groupby(["model", "group"])[["predicted", "observed"]].mean()
    fig, ax = plt.subplots(figsize=(5, 5), dpi=200)
    for name, color in (("PA", "#1f77b4"), ("noPA", "#ff7f0e")):
        d = dec.loc[name]
        ax.plot(d.predicted * 100, d.observed * 100, "o-", color=color, label=name, ms=4)
    lim = max(dec.predicted.max(), dec.observed.max()) * 100 * 1.08
    ax.plot([0, lim], [0, lim], ls="--", color="grey", lw=1)
    ax.set(xlim=(0, lim), ylim=(0, lim), xlabel=f"Predicted {CAL_HORIZON_Y}-year CVD risk (%)",
           ylabel=f"Observed (Kaplan–Meier) {CAL_HORIZON_Y}-year risk (%)",
           title="Calibration by risk decile (out-of-fold)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "calibration_8y.png")

    # paired differences per run
    show = ["Harrell_C", "Uno_C", "AUC_5y", "AUC_8y", "IPA"]
    d = per_run[per_run.model == "diff"]
    fig, axes = plt.subplots(1, len(show), figsize=(3 * len(show), 3.5), dpi=200, sharey=False)
    for ax, m in zip(np.atleast_1d(axes), show):
        for imp, g in d.groupby("imp"):
            ax.scatter(g.fold + (imp - 3) * 0.06, g[m], s=14, label=f"imp {imp}")
        s = summary[(summary.model == "diff") & (summary.metric == m)].iloc[0]
        ax.axhspan(s.ci_low, s.ci_high, color="grey", alpha=0.2, lw=0)
        ax.axhline(s.estimate, color="k", lw=1)
        ax.axhline(0, color="red", lw=0.8, ls=":")
        ax.set(title=f"Δ {m} (PA − noPA)", xlabel="fold")
    np.atleast_1d(axes)[0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "delta_per_run.png")
    print(f"\nSaved results in {out_dir.resolve()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="P:/H1_Scapis/Data/Imputed datasets/imputed_datasets_long_final.csv")
    ap.add_argument("--imps", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--out", default="added_value_results")
    main(ap.parse_args())
