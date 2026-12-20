"""
libAutoCuts : automatic quality cuts from the distributions of the parameters,
and evaluation of their effect on the PWV repeatability.

Method
------
1. For each (parameter, filter) the bounds are derived from the distribution of the
   parameter with robust statistics, asymmetric to follow skewed distributions :
       lo = median - k * (median - q16)       hi = median + k * (q84 - median)
   (q16 / q84 : 15.865 % and 84.135 % percentiles, i.e. the +-1 sigma of a Gaussian).
   Loose / medium / strict cuts only differ by k.
   No information on the PWV is used to define the bounds, so the evaluation is not circular.
2. The effect of the cuts is measured with the PWV repeatability, computed on triplets of
   consecutive measurements (previous, current, next) of the same (target, night, filter) :
       repeatdiff   = PWV_next - PWV_prev
       repeatinterp = PWV_cur - [(1-w) PWV_prev + w PWV_next],  w = (t_cur - t_prev) / (t_next - t_prev)
   The cuts change the neighbours (a selection with fewer spectra has larger time gaps), so two
   protocols are available :
       "B" : fixed triplets. The triplets are built once on the sample without cuts and a triplet
             is kept if its 3 spectra pass the cuts. The time gaps are the same for all the cuts,
             so the change of sigma only reflects the quality of the selected spectra.
       "A" : neighbours recomputed in the selected sample (what the notebooks QCUT11 / QCUT14 do).
   Both protocols can be restricted to triplets with t_next - t_prev <= dtmax_min.
"""

import numpy as np
import pandas as pd

__all__ = [
    "robust_sigma",
    "robust_bounds",
    "auto_cuts",
    "find_k_for_yield",
    "pass_mask",
    "build_triplets",
    "RepeatabilityEvaluator",
]


# ----------------------------------------------------------------------------
# Robust statistics
# ----------------------------------------------------------------------------
def robust_sigma(x, kind="mad"):
    """Dispersion of x : "mad" (1.4826 x median absolute deviation), "iqr" (IQR/1.349) or "std" (ddof=1)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return np.nan
    if kind == "mad":
        return 1.4826 * np.median(np.abs(x - np.median(x)))
    if kind == "iqr":
        q25, q75 = np.percentile(x, [25, 75])
        return (q75 - q25) / 1.349
    if kind == "std":
        return np.std(x, ddof=1)
    raise ValueError(f"unknown kind {kind}")


def robust_bounds(x, k, side="both", min_n=50):
    """
    Asymmetric robust bounds (lo, hi) of the values x.

    :param k: half width of the accepted range, in units of the robust one-sided sigma
    :param side: "both", "upper" (only a maximum, for positive quantities such as a chi2)
                 or "lower" (only a minimum)
    :return: (lo, hi, info) ; lo / hi are None when there is no bound. (None, None, info) if
             the parameter has too few values or no spread (no cut possible).
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    info = {"n": int(len(x)), "median": np.nan, "s_lo": np.nan, "s_hi": np.nan}
    if len(x) < min_n:
        return None, None, info
    q16, q50, q84 = np.percentile(x, [15.865, 50.0, 84.135])
    s_lo, s_hi = q50 - q16, q84 - q50
    # a collapsed side (values piled up at the median) takes the scale of the other side
    if s_lo <= 0 and s_hi <= 0:
        mad = robust_sigma(x, "mad")
        s_lo = s_hi = mad
    elif s_lo <= 0:
        s_lo = s_hi
    elif s_hi <= 0:
        s_hi = s_lo
    info.update(median=float(q50), s_lo=float(s_lo), s_hi=float(s_hi))
    if s_lo <= 0 and s_hi <= 0:
        return None, None, info
    lo = q50 - k * s_lo
    hi = q50 + k * s_hi
    if side == "upper":
        lo = None
    elif side == "lower":
        hi = None
    elif side != "both":
        raise ValueError(f"unknown side {side}")
    return lo, hi, info


def _clean(v):
    return None if v is None else float(f"{v:.6g}")


def auto_cuts(df, params, k, filters, filter_col="FILTER", side=None, min_n=50):
    """
    Cuts dictionary {param: {filter: {"min": lo, "max": hi}}} (same format as the JSON files
    read by ParameterCutTools.load_cuts_json) and a DataFrame describing the bounds.

    :param side: dict {param: "both" | "upper" | "lower"}, default "both"
    """
    side = side or {}
    filt_values = df[filter_col].astype(object).to_numpy()
    cuts, rows = {}, []
    for p in params:
        if p not in df.columns:
            continue
        x_all = pd.to_numeric(df[p], errors="coerce").to_numpy(dtype=float)
        for f in filters:
            x = x_all[filt_values == f]
            lo, hi, info = robust_bounds(x, k, side.get(p, "both"), min_n=min_n)
            if lo is None and hi is None:
                rows.append(dict(param=p, filter=f, k=k, min=None, max=None, **info))
                continue
            cuts.setdefault(p, {})[f] = {"min": _clean(lo), "max": _clean(hi)}
            rows.append(dict(param=p, filter=f, k=k, min=_clean(lo), max=_clean(hi), **info))
    return cuts, pd.DataFrame(rows)


def pass_mask(df, cuts, filter_col="FILTER", params=None):
    """
    Boolean numpy array : the spectrum passes all the cuts.
    Same rules as ParameterCutSelection.apply_cuts : the bounds are inclusive, a NaN fails when a
    bound exists, and a (parameter, filter) without bounds is not cut.
    """
    mask = np.ones(len(df), dtype=bool)
    filt = df[filter_col].astype(object).to_numpy()
    for p, per_filter in cuts.items():
        if params is not None and p not in params:
            continue
        if p not in df.columns:
            continue
        x = pd.to_numeric(df[p], errors="coerce").to_numpy(dtype=float)
        for f, b in per_filter.items():
            m = filt == f
            if not m.any():
                continue
            ok = np.ones(int(m.sum()), dtype=bool)
            if b.get("min") is not None:
                ok &= x[m] >= b["min"]
            if b.get("max") is not None:
                ok &= x[m] <= b["max"]
            mask[m] &= ok
    return mask


def find_k_for_yield(df, params, target_frac, filters, filter_col="FILTER", side=None,
                     k_min=1.0, k_max=20.0, n_iter=30):
    """k such that the fraction of spectra of the filters `filters` passing all the cuts is target_frac (bisection)."""
    sel = df[df[filter_col].astype(object).isin(filters)]

    def frac(k):
        cuts, _ = auto_cuts(sel, params, k, filters, filter_col, side)
        return pass_mask(sel, cuts, filter_col).mean()

    lo, hi = k_min, k_max
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        if frac(mid) < target_frac:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ----------------------------------------------------------------------------
# Triplets (previous, current, next) and repeatability
# ----------------------------------------------------------------------------
def build_triplets(df, time_col="Time", night_col="nightObs", filter_col="FILTER", target_col="TARGET"):
    """
    Triplets of consecutive spectra of the same (target, night, filter), sorted in time.
    ip / ic / inx are the POSITIONS (0..len(df)-1) of the previous / current / next spectrum in df.
    dt_min = t_next - t_prev in minutes, w = (t_cur - t_prev) / (t_next - t_prev).
    """
    t = (pd.to_datetime(df[time_col], utc=True) - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
    d = pd.DataFrame({
        "target": df[target_col].astype(object).to_numpy(),
        "night": df[night_col].to_numpy(),
        "filt": df[filter_col].astype(object).to_numpy(),
        "t": t.to_numpy(),
        "pos": np.arange(len(df)),
    })
    d = d.sort_values(["target", "night", "filt", "t"], kind="mergesort").reset_index(drop=True)
    g = d.groupby(["target", "night", "filt"], sort=False).ngroup().to_numpy()
    if len(d) < 3:
        return pd.DataFrame(columns=["ip", "ic", "inx", "night", "filt", "dt_min", "w"])
    same = (g[:-2] == g[1:-1]) & (g[1:-1] == g[2:])
    ts = d["t"].to_numpy()
    tp, tc, tn = ts[:-2][same], ts[1:-1][same], ts[2:][same]
    dt = tn - tp
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(dt > 0, (tc - tp) / dt, np.nan)
    pos = d["pos"].to_numpy()
    return pd.DataFrame({
        "ip": pos[:-2][same], "ic": pos[1:-1][same], "inx": pos[2:][same],
        "night": d["night"].to_numpy()[1:-1][same], "filt": d["filt"].to_numpy()[1:-1][same],
        "dt_min": dt / 60.0, "w": w,
    })


def _triplet_values(pwv, trip):
    p, c, n = pwv[trip["ip"].to_numpy()], pwv[trip["ic"].to_numpy()], pwv[trip["inx"].to_numpy()]
    w = trip["w"].to_numpy()
    return {"repdiff": n - p, "repinterp": c - ((1.0 - w) * p + w * n)}


class RepeatabilityEvaluator:
    """
    Repeatability of the PWV measured on a reference sample (no cuts), and for any selection of it.

    :param df: reference sample (e.g. df_spec_nobg), one row per spectrum
    :param pwv_cols: {"ram": column of the PWV from the spectrogram, "rum": ... from the spectrum}
    :param dtmax_min: only the triplets with t_next - t_prev <= dtmax_min minutes are used (None : all)
    """

    METRICS = ("repdiff", "repinterp")

    def __init__(self, df, pwv_cols=None, time_col="Time", night_col="nightObs",
                 filter_col="FILTER", target_col="TARGET", dtmax_min=None, filters=None):
        self.df = df.reset_index(drop=True)
        self.pwv_cols = pwv_cols or {"ram": "PWV [mm]_ram", "rum": "PWV [mm]_rum"}
        self.cols = dict(time_col=time_col, night_col=night_col, filter_col=filter_col, target_col=target_col)
        self.filter_col = filter_col
        self.dtmax = dtmax_min
        self.filt = self.df[filter_col].astype(object).to_numpy()
        self.filters = list(filters) if filters is not None else list(pd.unique(self.filt))
        self.pwv = {k: pd.to_numeric(self.df[c], errors="coerce").to_numpy(dtype=float)
                    for k, c in self.pwv_cols.items()}
        self.trip = build_triplets(self.df, **self.cols)
        self.dt_ok = self._dt_ok(self.trip)
        self.n_spec_base = {f: int((self.filt == f).sum()) for f in self.filters}
        self.n_spec_base["all"] = int(sum(self.n_spec_base.values()))
        self.n_trip_base = {f: int(((self.trip["filt"] == f).to_numpy() & self.dt_ok).sum()) for f in self.filters}
        self.n_trip_base["all"] = int(sum(self.n_trip_base.values()))

    def _dt_ok(self, trip):
        if self.dtmax is None:
            return np.ones(len(trip), dtype=bool)
        return (trip["dt_min"].to_numpy() <= self.dtmax)

    # -- values of the metrics for a selection ----------------------------------
    def _values(self, mask, protocol):
        """dict of arrays (metric_name -> values) + arrays 'filt', 'night' of the retained triplets."""
        if protocol == "B":
            ip, ic, inx = (self.trip[c].to_numpy() for c in ("ip", "ic", "inx"))
            keep = mask[ip] & mask[ic] & mask[inx] & self.dt_ok
            trip = self.trip[keep]
            pwv = self.pwv
        elif protocol == "A":
            sub = self.df[mask]
            trip = build_triplets(sub, **self.cols)
            trip = trip[self._dt_ok(trip)]
            pwv = {k: v[mask] for k, v in self.pwv.items()}
        else:
            raise ValueError("protocol must be 'A' or 'B'")
        out = {"filt": trip["filt"].to_numpy(), "night": trip["night"].to_numpy(), "dt_min": trip["dt_min"].to_numpy()}
        for tag in self.pwv_cols:
            vals = _triplet_values(pwv[tag], trip)
            for m in self.METRICS:
                out[f"{m}_{tag}"] = vals[m]
        return out

    def metrics(self, mask=None, protocol="B"):
        """
        DataFrame with one row per filter and one row 'all' : yields and dispersions
        (sigma_mad / sigma_iqr / sigma_std) of repdiff_<tag> and repinterp_<tag>.
        """
        mask = np.ones(len(self.df), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        vals = self._values(mask, protocol)
        rows = []
        for f in self.filters + ["all"]:
            sel = np.ones(len(vals["filt"]), bool) if f == "all" else (vals["filt"] == f)
            n_spec = int(mask.sum()) if f == "all" else int((mask & (self.filt == f)).sum())
            row = dict(filter=f, protocol=protocol, n_spec=n_spec,
                       frac_spec=n_spec / max(self.n_spec_base[f], 1),
                       n_trip=int(sel.sum()), frac_trip=int(sel.sum()) / max(self.n_trip_base[f], 1),
                       median_dt_min=float(np.median(vals["dt_min"][sel])) if sel.any() else np.nan)
            for name in [k for k in vals if k.startswith(("repdiff", "repinterp"))]:
                v = vals[name][sel]
                row[f"{name}_sigma_mad"] = robust_sigma(v, "mad")
                row[f"{name}_sigma_iqr"] = robust_sigma(v, "iqr")
                row[f"{name}_sigma_std"] = robust_sigma(v, "std")
            rows.append(row)
        return pd.DataFrame(rows)

    def bootstrap_ratio(self, mask, metric="repdiff_ram", kind="mad", n_boot=300, seed=0):
        """
        Ratio sigma(selection) / sigma(no cut) on the fixed triplets (protocol B), with the 95 % interval
        obtained by resampling the nights. The same resampled nights are used for both sigmas.
        """
        mask = np.asarray(mask, dtype=bool)
        vals_base = self._values(np.ones(len(self.df), bool), "B")
        vals_sel = self._values(mask, "B")
        # flag of the baseline triplets kept by the selection
        ip, ic, inx = (self.trip[c].to_numpy() for c in ("ip", "ic", "inx"))
        keep_all = (mask[ip] & mask[ic] & mask[inx])[self.dt_ok]
        v = vals_base[metric]
        filt, night = vals_base["filt"], vals_base["night"]
        rng = np.random.default_rng(seed)
        rows = []
        for f in self.filters + ["all"]:
            sel = np.ones(len(v), bool) if f == "all" else (filt == f)
            vv, kk, nn = v[sel], keep_all[sel], night[sel]
            if len(vv) < 10 or kk.sum() < 10:
                rows.append(dict(filter=f, metric=metric, ratio=np.nan, lo=np.nan, hi=np.nan, median=np.nan))
                continue
            ratio0 = robust_sigma(vv[kk], kind) / robust_sigma(vv, kind)
            codes = pd.factorize(nn)[0]
            n_nights = codes.max() + 1
            order = np.argsort(codes, kind="mergesort")
            starts = np.searchsorted(codes[order], np.arange(n_nights))
            ends = np.searchsorted(codes[order], np.arange(n_nights), side="right")
            boots = np.empty(n_boot)
            for b in range(n_boot):
                draw = rng.integers(0, n_nights, size=n_nights)
                idx = np.concatenate([order[starts[d]:ends[d]] for d in draw])
                boots[b] = robust_sigma(vv[idx][kk[idx]], kind) / robust_sigma(vv[idx], kind)
            lo, med, hi = np.nanpercentile(boots, [2.5, 50, 97.5])
            rows.append(dict(filter=f, metric=metric, ratio=ratio0, lo=lo, hi=hi, median=med))
        return pd.DataFrame(rows)
