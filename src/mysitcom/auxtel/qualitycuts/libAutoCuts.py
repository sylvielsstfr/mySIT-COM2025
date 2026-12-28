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


def build_pairs(
    df,
    time_col="Time",
    night_col="nightObs",
    filter_col="FILTER",
    target_col="TARGET",
    same_target=False
):
    """
    Build pairs of consecutive PWV observations.

    Observations must have:
        - The same filter (mandatory).
        - The same observing night (mandatory).
        - The same target only if same_target=True.

    Within each group, observations are sorted chronologically.
    Each observation is paired with the next observation.

    Parameters
    ----------
    df : pandas.DataFrame
        Reference sample, one row per spectrum.

    time_col : str
        Observation time column.

    night_col : str
        Observing night column.

    filter_col : str
        Filter column. Always used for grouping.

    target_col : str
        Target identifier column.

    same_target : bool
        If True, observations must have the same target.
        If False, observations of different targets can be paired.

    Returns
    -------
    pandas.DataFrame
        One row per pair, containing:

        ip      : index of the first observation
        inx     : index of the second observation
        filt    : common filter
        night   : common observing night
        dt_min  : time separation in minutes
    """

    # Reset the index: pair indices will refer to row positions.
    df = df.reset_index(drop=True)

    # Convert observation times to datetime.
    times = pd.to_datetime(df[time_col], errors="coerce")

    # Define the grouping criteria.
    # Filter and night are always required.
    group_cols = [night_col, filter_col]

    # Add target as a grouping criterion only when requested.
    if same_target:
        group_cols.append(target_col)

    pairs = []

    # Process each independent group.
    for group_key, group in df.groupby(
        group_cols,
        sort=False,
        dropna=False
    ):

        # Remove observations with invalid timestamps.
        valid = times.loc[group.index].notna()
        group = group.loc[valid]

        if len(group) < 2:
            continue

        # Sort observations by time.
        group = group.loc[
            times.loc[group.index].sort_values().index
        ]

        # Original row positions in the reference DataFrame.
        indices = group.index.to_numpy()

        # Construct consecutive pairs:
        #
        # First pair  : observation 0 and observation 1
        # Second pair : observation 1 and observation 2
        # Third pair  : observation 2 and observation 3
        #
        # Thus, each observation is paired with its closest
        # subsequent observation in the same group.
        for ip, inx in zip(indices[:-1], indices[1:]):

            # Calculate time separation in minutes.
            dt_min = (
                times.iloc[inx] - times.iloc[ip]
            ).total_seconds() / 60.0

            pairs.append({
                "ip": ip,
                "inx": inx,
                "filt": df.at[ip, filter_col],
                "night": df.at[ip, night_col],
                "dt_min": dt_min
            })

    return pd.DataFrame(
        pairs,
        columns=["ip", "inx", "filt", "night", "dt_min"]
    )


# ----------------------------------------------------------------------------
# Triplets (previous, current, next) and repeatability
# ----------------------------------------------------------------------------



def build_triplets(
    df,
    time_col="Time",
    night_col="nightObs",
    filter_col="FILTER",
    target_col="TARGET",
    same_target=False
):
    """
    Build triplets of consecutive observations for PWV repeatability.

    Each triplet contains three chronologically consecutive spectra:

        previous (p) --> current (c) --> next (n)

    GROUPING CRITERIA
    -----------------

    Mandatory:
        - Same observing night.
        - Same filter.

    Optional:
        - Same target, if same_target=True.

    By default, observations of different astronomical targets
    can therefore belong to the same triplet.

    The observations are sorted chronologically within each group.

    IMPORTANT:
        Triplets are overlapping. For example, four consecutive
        observations A, B, C, D generate:

            (A, B, C)
            (B, C, D)

    PARAMETERS
    ----------
    df : pandas.DataFrame
        Reference sample, one row per spectrum.

    time_col : str
        Column containing observation timestamps.

    night_col : str
        Column identifying the observing night.

    filter_col : str
        Column identifying the filter.
        All three observations MUST use the same filter.

    target_col : str
        Column identifying the observed target.

    same_target : bool
        If True:
            All three observations must correspond to the same target.

        If False:
            Different targets are allowed within a triplet.

    RETURNS
    -------
    pandas.DataFrame
        One row per triplet, containing:

        ip      : position of previous observation in original df
        ic      : position of current observation in original df
        inx     : position of next observation in original df

        night   : observing night
        filt    : common filter

        dt_min  : time separation between previous and next observations
                  in minutes.

        w       : relative temporal position of the current observation
                  between previous and next observations.

    MATHEMATICAL DEFINITIONS
    -----------------------

        dt_min = (t_next - t_previous) / 60

        w = (t_current - t_previous) /
            (t_next - t_previous)

    The weight w is used to interpolate PWV at the current observation
    from the previous and next PWV measurements.
    """

    # ---------------------------------------------------------------
    # 1. Convert observation times to Unix timestamps (seconds)
    # ---------------------------------------------------------------

    # utc=True ensures that all timestamps are expressed in UTC,
    # including timestamps that originally contain different time zones.
    #
    # errors="coerce" converts invalid timestamps into NaT.
    time = pd.to_datetime(
        df[time_col],
        utc=True,
        errors="coerce"
    )

    # Convert timestamps into seconds since the Unix epoch.
    # Invalid timestamps become NaN.
    t = (
        time - pd.Timestamp("1970-01-01", tz="UTC")
    ).dt.total_seconds()

    # ---------------------------------------------------------------
    # 2. Create an internal DataFrame
    # ---------------------------------------------------------------

    # pos stores the original row position in df.
    #
    # It is essential because the output triplet indices must refer
    # to the original PWV arrays, not to the sorted DataFrame.
    d = pd.DataFrame({
        "target": df[target_col].astype(object).to_numpy(),
        "night": df[night_col].to_numpy(),
        "filt": df[filter_col].astype(object).to_numpy(),
        "t": t.to_numpy(),
        "pos": np.arange(len(df))
    })

    # Remove observations with invalid timestamps.
    d = d.dropna(subset=["t"])

    # ---------------------------------------------------------------
    # 3. Define the grouping criteria
    # ---------------------------------------------------------------

    # Same observing night and same filter are always required.
    group_cols = ["night", "filt"]

    # Optionally require the same astronomical target.
    if same_target:
        group_cols.append("target")

    # ---------------------------------------------------------------
    # 4. Sort observations chronologically within each group
    # ---------------------------------------------------------------

    # This guarantees that observations are ordered in time
    # independently for each night/filter (and target if requested).
    d = d.sort_values(
        group_cols + ["t"],
        kind="mergesort"
    ).reset_index(drop=True)

    # ---------------------------------------------------------------
    # 5. Identify consecutive observations within each group
    # ---------------------------------------------------------------

    # Assign an integer group identifier to each observation.
    #
    # Observations belonging to the same group receive the same code.
    #
    # dropna=False ensures that missing grouping values do not
    # silently discard observations.
    g = (
        d.groupby(
            group_cols,
            sort=False,
            dropna=False
        )
        .ngroup()
        .to_numpy()
    )

    # If fewer than three valid observations exist, no triplet
    # can be constructed.
    if len(d) < 3:
        return pd.DataFrame(columns=[
            "ip", "ic", "inx", "night", "filt", "dt_min", "w"
        ])

    # Consider three consecutive rows in the sorted DataFrame:
    #
    #     row 0     row 1     row 2
    #       p         c         n
    #
    # A valid triplet requires all three observations to belong
    # to the same group.
    same = (
        (g[:-2] == g[1:-1])
        & (g[1:-1] == g[2:])
    )

    # ---------------------------------------------------------------
    # 6. Extract the three observation times
    # ---------------------------------------------------------------

    ts = d["t"].to_numpy()

    # Keep only valid triplets.
    tp = ts[:-2][same]       # Previous observation
    tc = ts[1:-1][same]      # Current observation
    tn = ts[2:][same]        # Next observation

    # ---------------------------------------------------------------
    # 7. Calculate time separation and interpolation weight
    # ---------------------------------------------------------------

    # Total time interval between previous and next observations.
    dt = tn - tp

    # Relative position of the current observation in time.
    #
    # w = 0   : current observation coincides with previous.
    # w = 0.5 : current observation is halfway in time.
    # w = 1   : current observation coincides with next.
    #
    # Normally 0 < w < 1.
    #
    # Protect against division by zero.
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(
            dt > 0,
            (tc - tp) / dt,
            np.nan
        )

    # ---------------------------------------------------------------
    # 8. Recover original DataFrame positions
    # ---------------------------------------------------------------

    pos = d["pos"].to_numpy()

    # These positions are used later to retrieve PWV measurements
    # from the original DataFrame.
    ip = pos[:-2][same]
    ic = pos[1:-1][same]
    inx = pos[2:][same]

    # ---------------------------------------------------------------
    # 9. Return the triplet table
    # ---------------------------------------------------------------

    return pd.DataFrame({

        # Original positions of the three spectra.
        "ip": ip,
        "ic": ic,
        "inx": inx,

        # Observing night and common filter.
        "night": d["night"].to_numpy()[1:-1][same],
        "filt": d["filt"].to_numpy()[1:-1][same],

        # Time separation in minutes.
        "dt_min": dt / 60.0,

        # Linear interpolation weight.
        "w": w
    })


def _triplet_values(pwv, trip):
    """
    Calculate the two PWV repeatability metrics for each triplet.

    Parameters
    ----------
    pwv : numpy.ndarray
        PWV measurements, ordered as in the original DataFrame.

    trip : pandas.DataFrame
        Triplet table returned by build_triplets().

    Returns
    -------
    dict
        repdiff   : PWV variation between next and previous observations.

        repinterp : Difference between measured central PWV and
                    linearly interpolated PWV.
    """

    # Retrieve PWV measurements at the three observation positions.
    p = pwv[trip["ip"].to_numpy()]
    c = pwv[trip["ic"].to_numpy()]
    n = pwv[trip["inx"].to_numpy()]

    # Relative temporal position of the central observation.
    w = trip["w"].to_numpy()

    # Difference between the two neighbouring measurements.
    #repdiff = n - p
    repdiff = c - p

    # Linear interpolation of PWV at the central observation time.
    pwv_interp = (1.0 - w) * p + w * n

    # Residual between measured and interpolated central PWV.
    repinterp = c - pwv_interp

    return {
        "repdiff": repdiff,
        "repinterp": repinterp
    }


class RepeatabilityEvaluator:
    """
    Evaluate the repeatability of PWV measurements using repeated
    spectroscopic observations of the same target.

    The class compares PWV measurements between triplets of observations
    and evaluates how the repeatability changes when applying selections
    (quality cuts, geometrical cuts, etc.) to the reference sample.

    -----------------------------------------------------------------------
    SCIENTIFIC PRINCIPLE
    -----------------------------------------------------------------------

    A triplet consists of three observations of the same target, obtained
    during the same observing night:

        previous observation  (p)
        central observation   (c)
        next observation      (n)

    The three observations allow us to compare the PWV measured at the
    central observation with the PWV values measured at its two neighbours.

    Two repeatability metrics are evaluated:

        repdiff:
            Difference between the two PWV measurements on either side
            of the central observation.

        repinterp:
            Difference between the central PWV measurement and the
            interpolated PWV expected from the two neighbouring
            observations.

    The exact mathematical definitions are implemented in
    _triplet_values().

    -----------------------------------------------------------------------
    SELECTION PROTOCOLS
    -----------------------------------------------------------------------

    Two protocols are available:

    Protocol A:
        Apply the selection FIRST, then reconstruct the triplets.

        Consequently, observations rejected by the selection are removed
        before identifying the neighbouring observations.

        This can change the composition of the triplets.

    Protocol B:
        Construct the triplets FIRST using the complete reference sample.

        Then retain only those triplets for which ALL THREE observations
        pass the selection.

        The original triplets are preserved. Only complete triplets
        surviving the selection are used.

        This protocol is particularly useful for comparing the effect
        of cuts without changing the original temporal sampling.

    -----------------------------------------------------------------------
    PARAMETERS
    -----------------------------------------------------------------------

    df : pandas.DataFrame
        Reference sample, with one row per spectrum.

    pwv_cols : dict, optional
        Dictionary associating a short identifier with a PWV column.

        Example:
            {
                "ram": "PWV [mm]_ram",
                "rum": "PWV [mm]_rum"
            }

    time_col : str
        Name of the observation time column.

    night_col : str
        Name of the observing-night column.

    filter_col : str
        Name of the filter column.

    target_col : str
        Name of the target identifier column.

    dtmax_min : float or None
        Maximum allowed time separation between the first and last
        observations of a triplet, in minutes.

        None means that no maximum time separation is imposed.

    filters : list, optional
        List of filters to analyse.

        If None, all filters present in the reference sample are used.
    """

    # Names of the two repeatability metrics computed for each triplet.
    METRICS = ("repdiff", "repinterp")

    def __init__(
        self,
        df,
        pwv_cols=None,
        time_col="Time",
        night_col="nightObs",
        filter_col="FILTER",
        target_col="TARGET",
        dtmax_min=None,
        filters=None,
        same_target=False
    ):

        # ---------------------------------------------------------------
        # 1. Store the reference sample
        # ---------------------------------------------------------------

        # Reset the index to obtain a simple consecutive integer index:
        # 0, 1, 2, ..., N-1.
        #
        # This is important because triplets refer to observations using
        # integer positions (ip, ic, inx), rather than DataFrame labels.
        self.df = df.reset_index(drop=True)

        # ---------------------------------------------------------------
        # 2. Define the PWV measurements to analyse
        # ---------------------------------------------------------------

        # Each dictionary key identifies a PWV estimator.
        #
        # The default configuration compares two PWV estimates:
        #   ram : PWV estimated from the spectrogram
        #   rum : PWV estimated from the spectrum
        #
        # The actual column names are supplied by the DataFrame.
        self.pwv_cols = pwv_cols or {
            "ram": "PWV [mm]_ram",
            "rum": "PWV [mm]_rum"
        }

        # Store the names of the columns needed to construct triplets.
        # This dictionary will be passed directly to build_triplets().
        self.cols = dict(
            time_col=time_col,
            night_col=night_col,
            filter_col=filter_col,
            target_col=target_col
        )

        self.filter_col = filter_col

        # Maximum allowed time separation within a triplet.
        self.dtmax = dtmax_min

        # ---------------------------------------------------------------
        # 3. Extract the filter associated with every spectrum
        # ---------------------------------------------------------------

        # Convert the filter column into a NumPy array.
        #
        # self.filt[i] gives the filter of spectrum i.
        #
        # Using a NumPy array makes subsequent Boolean selections
        # straightforward and efficient.
        self.filt = self.df[filter_col].astype(object).to_numpy()

        # Define the filters that will be analysed.
        #
        # If filters is provided, use this explicit list.
        # Otherwise, identify all distinct filters in the reference sample.
        self.filters = (
            list(filters)
            if filters is not None
            else list(pd.unique(self.filt))
        )

        # ---------------------------------------------------------------
        # 4. Extract PWV values into NumPy arrays
        # ---------------------------------------------------------------

        # self.pwv is a dictionary containing one NumPy array per PWV
        # estimator.
        #
        # For example:
        #
        # self.pwv["ram"] = array of PWV values from the spectrogram
        # self.pwv["rum"] = array of PWV values from the spectrum
        #
        # pd.to_numeric(..., errors="coerce") converts invalid values
        # into NaN rather than raising an exception.
        #
        # All arrays have the same length and correspond row by row
        # to self.df.
        self.pwv = {
            k: pd.to_numeric(
                self.df[c],
                errors="coerce"
            ).to_numpy(dtype=float)
            for k, c in self.pwv_cols.items()
        }

        # ---------------------------------------------------------------
        # 5. Construct the reference triplets
        # ---------------------------------------------------------------

        # build_triplets() identifies groups of three observations
        # corresponding to the same target, night and filter.
        #
        # It returns a DataFrame containing at least:
        #
        #   ip    : integer index of the previous observation
        #   ic    : integer index of the central observation
        #   inx   : integer index of the next observation
        #   filt  : filter associated with the triplet
        #   night : observing night
        #   dt_min: time difference between the first and last observations
        #
        # IMPORTANT:
        # These triplets are constructed once using the COMPLETE
        # reference sample, before applying any selection.
        self.same_target = same_target
        self.trip = build_triplets(self.df, **self.cols,same_target=self.same_target)

        # Identify triplets satisfying the maximum time separation.
        #
        # self.dt_ok is a Boolean array with one element per triplet.
        # True means that the triplet satisfies the time criterion.
        self.dt_ok = self._dt_ok(self.trip)

        # ---------------------------------------------------------------
        # 6. Record the reference sample statistics
        # ---------------------------------------------------------------

        # Number of spectra in the reference sample for each filter.
        #
        # These numbers will be used later to calculate the fraction
        # of spectra retained after applying a selection.
        self.n_spec_base = {
            f: int((self.filt == f).sum())
            for f in self.filters
        }

        # Add the total number of spectra over all selected filters.
        self.n_spec_base["all"] = int(
            sum(self.n_spec_base.values())
        )

        # Number of valid reference triplets for each filter.
        #
        # A triplet is counted only if it satisfies the time criterion.
        self.n_trip_base = {
            f: int(
                (
                    (self.trip["filt"] == f).to_numpy()
                    & self.dt_ok
                ).sum()
            )
            for f in self.filters
        }

        # Total number of valid triplets over all filters.
        self.n_trip_base["all"] = int(
            sum(self.n_trip_base.values())
        )

    # ===================================================================
    # TIME-SEPARATION SELECTION
    # ===================================================================

    def _dt_ok(self, trip):
        """
        Return a Boolean mask identifying triplets satisfying dtmax.

        Parameters
        ----------
        trip : pandas.DataFrame
            Table of triplets.

        Returns
        -------
        numpy.ndarray
            Boolean array, one element per triplet.

        If dtmax is None, every triplet is accepted.
        Otherwise, only triplets with dt_min <= dtmax are accepted.
        """

        if self.dtmax is None:

            # No temporal constraint: accept every triplet.
            return np.ones(len(trip), dtype=bool)

        # Keep triplets whose first-to-last time separation
        # does not exceed the specified maximum.
        return trip["dt_min"].to_numpy() <= self.dtmax

    # ===================================================================
    # COMPUTATION OF THE REPEATABILITY METRICS
    # ===================================================================

    def _values(self, mask, protocol):
        """
        Compute the repeatability metrics for a given selection.

        Parameters
        ----------
        mask : numpy.ndarray of bool
            Selection mask applied to the reference spectra.

            True  : spectrum is retained.
            False : spectrum is rejected.

            Its length must be equal to the number of rows in self.df.

        protocol : str
            "A" or "B".

            Protocol A:
                Rebuild the triplets after applying the selection.

            Protocol B:
                Keep the original reference triplets, but require all
                three spectra in each triplet to pass the selection.

        Returns
        -------
        dict
            Dictionary containing one array per quantity:

                filt         : filter of each retained triplet
                night        : observing night
                dt_min       : triplet time separation

                repdiff_ram  : repdiff for PWV estimator ram
                repinterp_ram: repinterp for PWV estimator ram

                repdiff_rum  : repdiff for PWV estimator rum
                repinterp_rum: repinterp for PWV estimator rum
        """


        mask = np.asarray(mask, dtype=bool)

        if mask.ndim != 1 or len(mask) != len(self.df):
            raise ValueError(
                "mask must be a 1D Boolean array with one element per spectrum")


        # ---------------------------------------------------------------
        # PROTOCOL B: FIXED REFERENCE TRIPLETS
        # ---------------------------------------------------------------

        if protocol == "B":

            # Recover the indices of the three spectra belonging
            # to each reference triplet.
            #
            # ip  : previous spectrum
            # ic  : central spectrum
            # inx : next spectrum
            ip, ic, inx = (
                self.trip[c].to_numpy()
                for c in ("ip", "ic", "inx")
            )

            # A triplet is retained only if:
            #
            #   1. The previous spectrum passes the selection.
            #   2. The central spectrum passes the selection.
            #   3. The next spectrum passes the selection.
            #   4. The triplet satisfies the time-separation criterion.
            #
            # This ensures that the triplets themselves do not change
            # when different selections are compared.
            keep = (
                mask[ip]
                & mask[ic]
                & mask[inx]
                & self.dt_ok
            )

            # Apply the Boolean mask to the reference triplet table.
            trip = self.trip[keep]

            # The PWV arrays are unchanged because the indices stored
            # in trip still refer to the original reference DataFrame.
            pwv = self.pwv

        # ---------------------------------------------------------------
        # PROTOCOL A: REBUILD TRIPLETS AFTER SELECTION
        # ---------------------------------------------------------------

        elif protocol == "A":

            # Construct a new DataFrame containing only selected spectra.
            sub = self.df[mask]

            # Reconstruct the triplets using this reduced sample.
            #
            # IMPORTANT:
            # The temporal neighbours can now be different from those
            # in the original reference triplets.
            #
            # For example, if the original sequence is:
            #
            #     A ---- B ---- C ---- D
            #
            # and B is rejected, the new triplets are reconstructed
            # from A, C and D.
            trip = build_triplets(sub, **self.cols,same_target=self.same_target)

            # Apply the same maximum time-separation requirement.
            trip = trip[self._dt_ok(trip)]

            # Apply the selection to the PWV arrays as well.
            #
            # These arrays now correspond to the rows of sub, not to
            # the rows of the original reference DataFrame.
            pwv = {
                k: v[mask]
                for k, v in self.pwv.items()
            }

        else:
            raise ValueError(
                "protocol must be 'A' or 'B'"
            )

        # ---------------------------------------------------------------
        # COMPUTE THE METRICS FOR THE RETAINED TRIPLETS
        # ---------------------------------------------------------------

        # Initialize the output dictionary with information describing
        # each retained triplet.
        out = {
            "filt": trip["filt"].to_numpy(),
            "night": trip["night"].to_numpy(),
            "dt_min": trip["dt_min"].to_numpy()
        }

        # Loop over the PWV estimators (ram, rum, etc.).
        for tag in self.pwv_cols:

            # Calculate the two repeatability metrics for every triplet.
            #
            # _triplet_values() uses the indices ip, ic and inx
            # to retrieve the three corresponding PWV measurements.
            #
            # It returns a dictionary:
            #
            #   {
            #       "repdiff":   array of differences,
            #       "repinterp": array of interpolation residuals
            #   }
            vals = _triplet_values(pwv[tag], trip)

            # Store each metric in the output dictionary.
            for m in self.METRICS:

                # Example:
                # out["repdiff_ram"] = ...
                # out["repinterp_ram"] = ...
                out[f"{m}_{tag}"] = vals[m]

        return out

    # ===================================================================
    # SUMMARY STATISTICS FOR A SELECTION
    # ===================================================================

    def metrics(self, mask=None, protocol="B"):
        """
        Calculate the number of retained spectra and triplets, together
        with the repeatability dispersions.

        Parameters
        ----------
        mask : numpy.ndarray of bool, optional
            Selection applied to the reference spectra.

            If None, no selection is applied.

        protocol : str
            "A" or "B", defining how triplets are constructed.

        Returns
        -------
        pandas.DataFrame
            One row per filter and one additional row called "all".

            Columns include:

                n_spec       : number of retained spectra
                frac_spec    : fraction of reference spectra retained

                n_trip       : number of retained triplets
                frac_trip    : fraction of reference triplets retained

                median_dt_min: median time separation of retained triplets

                *_sigma_mad  : robust dispersion based on MAD
                *_sigma_iqr  : robust dispersion based on IQR
                *_sigma_std  : standard deviation
        """

        # If no selection is provided, all spectra are retained.
        if mask is None:
            mask = np.ones(len(self.df), dtype=bool)
        else:
            mask = np.asarray(mask, dtype=bool)

        # Compute the triplet-level metrics using the selected protocol.
        vals = self._values(mask, protocol)

        rows = []

        # Process each filter separately, then calculate the global
        # statistics using all filters together.
        for f in self.filters + ["all"]:

            # Identify triplets belonging to the current filter.
            #
            # For f == "all", every triplet is included.
            if f == "all":
                #sel = np.ones(len(vals["filt"]), dtype=bool)
                sel = np.isin(vals["filt"], self.filters)
            else:
                sel = vals["filt"] == f

            # -----------------------------------------------------------
            # Number of retained spectra
            # -----------------------------------------------------------

            if f == "all":

                # Total number of selected spectra.
                n_spec = int(mask.sum())

            else:

                # Number of selected spectra belonging to this filter.
                n_spec = int(
                    (mask & (self.filt == f)).sum()
                )

            # -----------------------------------------------------------
            # Build the summary row
            # -----------------------------------------------------------

            row = dict(

                # Filter name, or "all".
                filter=f,

                # Selection protocol used.
                protocol=protocol,

                # Number of retained spectra.
                n_spec=n_spec,

                # Fraction of reference spectra retained.
                frac_spec=(
                    n_spec / max(self.n_spec_base[f], 1)
                ),

                # Number of retained triplets.
                n_trip=int(sel.sum()),

                # Fraction of reference triplets retained.
                frac_trip=(
                    int(sel.sum())
                    / max(self.n_trip_base[f], 1)
                ),

                # Median time separation of the retained triplets.
                #
                # If no triplet is retained, return NaN.
                median_dt_min=(
                    float(np.median(vals["dt_min"][sel]))
                    if sel.any()
                    else np.nan
                )
            )

            # -----------------------------------------------------------
            # Calculate the dispersion of each repeatability metric
            # -----------------------------------------------------------

            # Find all arrays corresponding to repeatability metrics.
            for name in [
                k for k in vals
                if k.startswith(("repdiff", "repinterp"))
            ]:

                # Extract the values for the current filter.
                v = vals[name][sel]

                # MAD-based robust dispersion.
                row[f"{name}_sigma_mad"] = robust_sigma(
                    v, "mad"
                )

                # IQR-based robust dispersion.
                row[f"{name}_sigma_iqr"] = robust_sigma(
                    v, "iqr"
                )

                # Classical standard deviation.
                row[f"{name}_sigma_std"] = robust_sigma(
                    v, "std"
                )

            rows.append(row)

        # Convert the list of dictionaries into a summary DataFrame.
        return pd.DataFrame(rows)

    # ===================================================================
    # BOOTSTRAP ESTIMATION OF THE REPEATABILITY RATIO
    # ===================================================================

    def bootstrap_ratio(
        self,
        mask,
        metric="repdiff_ram",
        kind="mad",
        n_boot=300,
        seed=0
    ):
        """
        Estimate how the repeatability changes after applying a selection.

        The repeatability is expressed as a ratio:

            ratio = sigma(selection) / sigma(reference)

        where sigma is the dispersion estimator specified by 'kind'.

        A ratio below 1 means that the selected sample has a smaller
        dispersion, hence better repeatability.

        A ratio above 1 means that the selected sample has a larger
        dispersion, hence worse repeatability.

        IMPORTANT:
        This calculation uses PROTOCOL B (fixed reference triplets).

        The uncertainty on the ratio is estimated using a bootstrap
        resampling of observing nights.

        WHY RESAMPLE NIGHTS?
        --------------------

        Triplets from the same night are not necessarily statistically
        independent.

        For example, atmospheric conditions can be correlated over
        several consecutive observations during a given night.

        Resampling individual triplets would ignore this correlation
        and could underestimate the uncertainty.

        Instead, the bootstrap resamples entire nights (clusters).
        All triplets belonging to a selected night are kept together.

        Parameters
        ----------
        mask : numpy.ndarray of bool
            Selection applied to the reference spectra.

        metric : str
            Name of the metric to analyse.

            Examples:
                "repdiff_ram"
                "repinterp_ram"
                "repdiff_rum"
                "repinterp_rum"

        kind : str
            Dispersion estimator used by robust_sigma():

                "mad" : MAD-based dispersion
                "iqr" : IQR-based dispersion
                "std" : standard deviation

        n_boot : int
            Number of bootstrap realizations.

        seed : int
            Random seed for reproducibility.

        Returns
        -------
        pandas.DataFrame
            One row per filter and one additional row "all".

            ratio  : ratio calculated from the original sample
            lo     : lower bound of the 95% bootstrap interval
            median : median of the bootstrap ratios
            hi     : upper bound of the 95% bootstrap interval
        """

        # Convert the selection into a Boolean NumPy array.
        mask = np.asarray(mask, dtype=bool)

        # ---------------------------------------------------------------
        # 1. Calculate metrics on the COMPLETE reference sample
        # ---------------------------------------------------------------

        # Protocol B guarantees that these are the original reference
        # triplets, subject only to the time-separation criterion.
        vals_base = self._values(
            np.ones(len(self.df), dtype=bool),
            "B"
        )

        # Calculate the same metrics for the selected sample.
        #
        # The triplets are still the original reference triplets,
        # but only those for which all three spectra pass the selection
        # are retained.
        #vals_sel = self._values(mask, "B")

        # ---------------------------------------------------------------
        # 2. Identify which reference triplets survive the selection
        # ---------------------------------------------------------------

        # Recover the three observation indices of every reference triplet.
        ip, ic, inx = (
            self.trip[c].to_numpy()
            for c in ("ip", "ic", "inx")
        )

        # A triplet survives if all three spectra pass the selection.
        #
        # The dt_ok mask is applied at the end so that keep_all has
        # exactly the same ordering and length as vals_base.
        keep_all = (
            mask[ip] & mask[ic] & mask[inx]
        )[self.dt_ok]

        # ---------------------------------------------------------------
        # 3. Extract the reference metric and associated information
        # ---------------------------------------------------------------

        # Repeatability values for the complete reference sample.
        v = vals_base[metric]

        # Filter and observing night associated with each triplet.
        filt = vals_base["filt"]
        night = vals_base["night"]

        # Random number generator.
        #
        # Using an explicit seed makes the bootstrap reproducible.
        rng = np.random.default_rng(seed)

        rows = []

        # ---------------------------------------------------------------
        # 4. Calculate the ratio separately for each filter
        # ---------------------------------------------------------------

        for f in self.filters + ["all"]:

            # Select the triplets belonging to the current filter.


            if f == "all":
                sel = np.isin(filt, self.filters)
            else:
                sel = filt == f

            # vv : reference metric values for the current filter.
            #
            # kk : Boolean flag indicating whether each triplet
            #      survives the selection.
            #
            # nn : observing night associated with each triplet.
            vv = v[sel]
            kk = keep_all[sel]
            nn = night[sel]

            # Remove any triplet with a non-finite metric value.
            finite = np.isfinite(vv)
            vv = vv[finite]
            kk = kk[finite]
            nn = nn[finite]

            # -----------------------------------------------------------
            # Check whether there are enough data
            # -----------------------------------------------------------

            # Require at least 10 reference triplets and 10 selected
            # triplets to attempt the calculation.
            #
            # If this condition is not satisfied, return NaN.
            if len(vv) < 10 or kk.sum() < 10:

                rows.append(dict(
                    filter=f,
                    metric=metric,
                    ratio=np.nan,
                    lo=np.nan,
                    hi=np.nan,
                    median=np.nan
                ))

                continue

            # -----------------------------------------------------------
            # 5. Calculate the ratio on the original sample
            # -----------------------------------------------------------

            # Dispersion of the selected triplets divided by the
            # dispersion of all reference triplets.
            #
            # Numerator   : selected sample
            # Denominator : complete reference sample



            ratio0 = (
                robust_sigma(vv[kk], kind)
                / robust_sigma(vv, kind)
            )

            # -----------------------------------------------------------
            # 6. Identify the observing-night clusters
            # -----------------------------------------------------------

            if pd.isna(nn).any():
                raise ValueError(
                    "Missing observing-night identifiers in bootstrap sample"
                )


            # Convert observing-night identifiers into integer codes.
            #
            # Example:
            #   night = [N1, N1, N2, N2, N3]
            #   codes = [ 0,  0,  1,  1,  2]
            #
            # All triplets belonging to the same night receive
            # the same integer code.
            codes = pd.factorize(nn)[0]

            # Number of distinct observing nights.
            n_nights = codes.max() + 1

            # Sort triplet indices according to their night code.
            #
            # This allows us to identify contiguous blocks of triplets
            # belonging to each night.
            order = np.argsort(
                codes,
                kind="mergesort"
            )

            # Starting and ending positions of each night in the
            # sorted index array.
            starts = np.searchsorted(
                codes[order],
                np.arange(n_nights)
            )

            ends = np.searchsorted(
                codes[order],
                np.arange(n_nights),
                side="right"
            )

            # Array storing one ratio for each bootstrap realization.
            boots = np.empty(n_boot)

            # -----------------------------------------------------------
            # 7. Perform the bootstrap resampling
            # -----------------------------------------------------------

            for b in range(n_boot):

                # Randomly draw n_nights nights WITH replacement.
                #
                # Some nights may appear several times.
                # Other nights may not appear in this realization.
                #
                # This is the standard non-parametric cluster bootstrap.
                draw = rng.integers(
                    0,
                    n_nights,
                    size=n_nights
                )

                # Concatenate all triplets belonging to the sampled nights.
                #
                # If a night is drawn twice, its triplets are included twice.
                idx = np.concatenate([
                    order[starts[d]:ends[d]]
                    for d in draw
                ])

                # Calculate the repeatability ratio for this bootstrap
                # realization.
                #
                # The same bootstrap sample of nights is used for:
                #
                #   - the numerator: selected triplets
                #   - the denominator: all reference triplets
                #
                # This preserves the paired nature of the comparison.
                boots[b] = (
                    robust_sigma(vv[idx][kk[idx]], kind)
                    / robust_sigma(vv[idx], kind)
                )

            # -----------------------------------------------------------
            # 8. Extract the bootstrap confidence interval
            # -----------------------------------------------------------

            # Calculate the 2.5th, 50th and 97.5th percentiles.
            #
            # The interval [lo, hi] is the central 95% bootstrap
            # percentile interval.
            #
            # median is the median of the bootstrap distribution.
            lo, med, hi = np.nanpercentile(
                boots,
                [2.5, 50, 97.5]
            )

            # Store the result for the current filter.
            rows.append(dict(
                filter=f,
                metric=metric,
                ratio=ratio0,
                lo=lo,
                hi=hi,
                median=med
            ))

        # Return the results as a DataFrame.
        return pd.DataFrame(rows)


class PairRepeatabilityEvaluator:
    """
    Independent PWV repeatability evaluator based on consecutive pairs.

    repdiff = PWV(current) - PWV(previous)

    Pairs are constructed within the same observing night and filter.
    The same TARGET is not required by default.
    """

    def __init__(
        self,
        df,
        pwv_cols,
        time_col="Time",
        night_col="nightObs",
        filter_col="FILTER",
        target_col="TARGET",
        dtmax_min=None,
        filters=None,
        same_target=False,
    ):

        self.df = df.reset_index(drop=True).copy()

        self.cols = pwv_cols
        self.time_col = time_col
        self.night_col = night_col
        self.filter_col = filter_col
        self.target_col = target_col
        self.dtmax_min = dtmax_min
        self.same_target = same_target

        self.filters = (
            list(filters)
            if filters is not None
            else list(pd.unique(self.df[filter_col].dropna()))
        )

        # Build reference pairs.
        self.pairs_base = build_pairs(
            self.df,
            time_col=self.time_col,
            night_col=self.night_col,
            filter_col=self.filter_col,
            target_col=self.target_col,
            same_target=self.same_target,
        )

        # Apply maximum time interval if requested.
        if self.dtmax_min is not None:
            self.pairs_base = self.pairs_base[
                self.pairs_base["dt_min"] <= self.dtmax_min
            ].copy()

        # Keep only requested filters.
        self.pairs_base = self.pairs_base[
            self.pairs_base["filt"].isin(self.filters)
        ].reset_index(drop=True)

    def differences(self, pwv_key="ram", mask=None, protocol="B"):
        """
        Return the PWV differences for consecutive pairs.

        Parameters
        ----------
        pwv_key : str
            Key in self.cols, e.g. "ram" or "rum".

        mask : array-like of bool
            Selection mask applied to the reference DataFrame.

        protocol : str
            "A" or "B".

        Returns
        -------
        DataFrame
            Pair information and PWV differences.
        """

        if pwv_key not in self.cols:
            raise ValueError(f"Unknown PWV key: {pwv_key}")

        if mask is None:
            mask = np.ones(len(self.df), dtype=bool)
        else:
            mask = np.asarray(mask)

            if mask.dtype != bool or mask.ndim != 1:
                raise ValueError("mask must be a one-dimensional Boolean array")

            if len(mask) != len(self.df):
                raise ValueError("mask length must match the reference DataFrame")

        protocol = protocol.upper()

        if protocol == "B":

            # Keep only pairs for which both observations are selected.
            pairs = self.pairs_base.copy()

            keep = (
                mask[pairs["ip"].to_numpy()]
                & mask[pairs["inx"].to_numpy()]
            )

            pairs = pairs.loc[keep].copy()

            # Indices refer to the original reference DataFrame.
            data = self.df

        elif protocol == "A":

            # Apply the selection before constructing the pairs.
            data = self.df.loc[mask].reset_index(drop=True)

            pairs = build_pairs(
                data,
                time_col=self.time_col,
                night_col=self.night_col,
                filter_col=self.filter_col,
                target_col=self.target_col,
                same_target=self.same_target,
            )

        else:
            raise ValueError("protocol must be 'A' or 'B'")

        # Extract PWV values.
        pwv = pd.to_numeric(
            data[self.cols[pwv_key]],
            errors="coerce"
        ).to_numpy(dtype=float)

        ip = pairs["ip"].to_numpy(dtype=int)
        inx = pairs["inx"].to_numpy(dtype=int)

        pairs["pwv_previous"] = pwv[ip]
        pairs["pwv_current"] = pwv[inx]

        # The quantity to compare with RepeatabilityEvaluator.
        pairs["repdiff"] = pairs["pwv_current"] - pairs["pwv_previous"]

        # Remove invalid PWV measurements.
        pairs = pairs.replace([np.inf, -np.inf], np.nan)
        pairs = pairs.dropna(subset=["repdiff"])

        return pairs.reset_index(drop=True)
