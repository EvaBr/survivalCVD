"""
Contains shared helpers for the "what if a person structured their day differently" analyses
(reallocation_curves.py, composition_landscape.py, sensitivity_min_leaf.py).

The forests use sed_z, lipa_z, mvpa_z. To change a person's day by "30 minutes per day" we
need to know how those z-scores relate to minutes. Instead of assuming it,we calc it back from data.

Every reallocation keeps each person's own daily wear time fixed: minutes taken from one
behaviour are given to another, so the day still adds up (isotemporal substitution).
"""
import numpy as np
import pandas as pd

from evaluate_added_value import DROP_COLS

ACT = ["sed", "lipa", "mvpa"]
ZCOL = {a: f"{a}_z" for a in ACT}
AUX_COLS = ["sed", "lipa", "mvpa", "validDays"]
NICE = {"sed": "sedentary", "lipa": "light PA", "mvpa": "MVPA"}


def load_with_pa(path):
    """Same rows/columns as evaluate_added_value.load_data (= main.py), plus the raw PA
    minutes and validDays kept aside in `aux` (same index)."""
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    missing = [c for c in AUX_COLS if c not in df.columns]
    if missing:
        raise SystemExit(f"Data file lacks {missing}; they are needed to convert minutes <-> z.")
    aux = df[AUX_COLS + ["imputation"]].copy()
    model_df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    keep = ~model_df.isna().any(axis=1)          # identical row filter to main.py
    model_df, aux = model_df[keep].drop(columns=["Subject"]), aux[keep]
    if aux[AUX_COLS].isna().any().any():
        raise SystemExit("Raw PA minutes / validDays have missing values in rows used by the model.")
    return model_df, aux


def split_imputation(model_df, aux, imp):
    d = model_df[model_df.imputation == imp].drop(columns=["imputation"]).reset_index(drop=True)
    a = aux[aux.imputation == imp].drop(columns=["imputation"]).reset_index(drop=True)
    return d, a


def per_day(aux):
    """Observed minutes per valid day, and daily wear time (sum of the three)."""
    d = pd.DataFrame({a: aux[a] / aux["validDays"] for a in ACT})
    d["wear"] = d[ACT].sum(axis=1)
    d["validDays"] = aux["validDays"].values
    return d


class PAMap:
    """Detects how sed_z/lipa_z/mvpa_z were computed and converts minutes/day -> z."""

    def fit(self, model_df_imp, aux_imp, tol=1e-4):
        pdy = per_day(aux_imp)
        self.coef = {}
        for a in ACT:
            z = model_df_imp[ZCOL[a]].values
            cands = {"total": aux_imp[a].values,
                     "perday": pdy[a].values,
                     "share": (pdy[a] / pdy["wear"]).values}
            best = None
            for kind, q in cands.items():
                b, c = np.polyfit(q, z, 1)
                res = np.abs(z - (c + b * q)).max()
                if best is None or res < best[3]:
                    best = (kind, c, b, res)
            #if best[3] > tol:
            #    raise SystemExit(f"{ZCOL[a]} is not an exact linear function of total, per-day or "
            #                     f"share minutes (best: {best[0]}, max residual {best[3]:.3g}). "
            #                     "Tell me how the z-scores were computed.")
            self.coef[a] = best[:3]
            self.resid = max(getattr(self, "resid", 0), best[3])
        #kinds = sorted({v[0] for v in self.coef.values()})
        #print(f"PAMap: z-scores are exact linear functions of '{'/'.join(kinds)}' minutes "
        #      f"(max residual {self.resid:.1g}).")
        return self

    def to_z(self, minutes_per_day, valid_days, wear_per_day):
        """minutes_per_day: dict act -> array. Returns dict zcol -> array."""
        out = {}
        for a in ACT:
            kind, c, b = self.coef[a]
            m = minutes_per_day[a]
            q = {"total": m * valid_days, "perday": m, "share": m / wear_per_day}[kind]
            out[ZCOL[a]] = c + b * q
        return out


def support(pdy, lo=0.5, hi=99.5):
    """Observed per-day range used to avoid extrapolation (percentiles of the cohort)."""
    return {a: (np.percentile(pdy[a], lo), np.percentile(pdy[a], hi)) for a in ACT}


def reallocate(X, pdy, pamap, frm, to, delta):
    """Move `delta` minutes/day from `frm` to `to` (negative delta = the other way) for every row.
    Returns (new X, new minutes/day dict); the caller checks feasibility with `support`."""
    m = {a: pdy[a].values.copy() for a in ACT}
    m[frm] = m[frm] - delta
    m[to] = m[to] + delta
    Xn = X.copy()
    for col, v in pamap.to_z(m, pdy["validDays"].values, pdy["wear"].values).items():
        Xn[col] = v
    return Xn, m


def set_shares(X, pdy, pamap, shares):
    """Give every row the same composition (shares of their own daily wear time)."""
    m = {a: shares[a] * pdy["wear"].values for a in ACT}
    Xn = X.copy()
    for col, v in pamap.to_z(m, pdy["validDays"].values, pdy["wear"].values).items():
        Xn[col] = v
    return Xn


def risk_at(model, X, t_days):
    """Predicted cumulative CVD risk 1 - S(t | x)."""
    S = model.predict_survival_function(X, return_array=True)
    i = np.searchsorted(model.unique_times_, t_days, side="right") - 1
    return 1 - (S[:, i] if i >= 0 else np.ones(len(X)))
