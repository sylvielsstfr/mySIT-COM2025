# Histograms of the time gaps and of the PWV differences, without and with cuts
#   repdiff   : PAIRS    of consecutive spectra,  dt = t_cur  - t_prev
#   repinterp : TRIPLETS of consecutive spectra,  dt = t_next - t_prev
#
# Run from QCUT16 with "%run -i QCUT16_histograms.py", after section 8 (needs `masks`)
# and after the cell creating `rep_pairs`.

# one series of figures per family ; the names are keys of `masks` (the missing ones are ignored)
CUT_FAMILIES = {
    "auto": ["no cut", "auto-loose", "auto-medium", "auto-strict"],
    "hand": ["no cut", "hand-loose", "hand-standard", "hand-tight"],
}
HIST_PROTOCOL = protocol_rep      # "B" : fixed pairs / triplets ; "A" : neighbours recomputed
DT_MAX_PLOT = 60.0                # x range of the dt histograms (min)
DPWV_MAX_PLOT = None              # x half range of the dPWV histograms (mm), None = automatic
# y scale of the histograms : "linear" or "log". Set HIST_YSCALE in the notebook before %run -i to change it
HIST_YSCALE = globals().get("HIST_YSCALE", "linear")
HIST_COLORS = {"no cut": "grey", **{f"auto-{n}": c for n, c in LEVEL_COLORS.items()},
               "hand-loose": "tab:green", "hand-standard": "tab:orange", "hand-tight": "tab:red"}
PANELS = PWV_FILTER_LIST + ["all"]
KINDS = {"repdiff": "pairs", "repinterp": "triplets"}


def get_values(metric, tag_, mask):
    """DataFrame (filt, dt_min, value) of one metric for one cut selection."""
    if metric == "repdiff":
        d = rep_pairs.differences(pwv_key=tag_, mask=mask, protocol=HIST_PROTOCOL)
        d = d.rename(columns={"repdiff": "value"})
        # protocol A of PairRepeatabilityEvaluator does not apply dtmax_min
        if DTMAX_MIN is not None:
            d = d[d["dt_min"] <= DTMAX_MIN]
    else:
        v = ev._values(mask, HIST_PROTOCOL)
        d = pd.DataFrame({"filt": v["filt"], "dt_min": v["dt_min"], "value": v[f"repinterp_{tag_}"]})
    d = d[d["filt"].isin(PWV_FILTER_LIST) & np.isfinite(d["value"])]
    return d[["filt", "dt_min", "value"]]


def widths(x):
    return {k: robust_sigma(x, k) for k in ("mad", "iqr", "std")}


def plot_grid(cut_names, metrics, column, tag_, bins, xlabel, unit, title, figname):
    """One row per metric, one column per filter : overlaid histograms, widths in the legend."""
    fig, axs = plt.subplots(len(metrics), len(PANELS), figsize=(5 * len(PANELS), 4.6 * len(metrics)),
                            layout="constrained", squeeze=False)
    rows = []
    for i, metric in enumerate(metrics):
        data = {name: get_values(metric, tag_, masks[name]) for name in cut_names}
        for j, f in enumerate(PANELS):
            ax = axs[i, j]
            for name, d in data.items():
                x = (d if f == "all" else d[d["filt"] == f])[column].to_numpy(dtype=float)
                if len(x) == 0:
                    continue
                s = widths(x)
                out = np.mean((x < bins[0]) | (x > bins[-1]))
                label = f"{name} : N={len(x)}, "
                if column == "dt_min":
                    label += f"median={np.median(x):.1f}\n"
                label += (f"$\\sigma$ MAD={s['mad']:.3f}, IQR={s['iqr']:.3f}, std={s['std']:.3f} {unit}"
                          f" (out {100 * out:.1f}%)")
                ax.hist(x, bins=bins, histtype="step", lw=1.5, color=HIST_COLORS.get(name), label=label)
                rows.append(dict(metric=metric, pwv=tag_, filter=f, cuts=name, n=len(x), median=np.median(x),
                                 sigma_mad=s["mad"], sigma_iqr=s["iqr"], sigma_std=s["std"], frac_outside=out))
            ax.set_yscale(HIST_YSCALE)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(KINDS[metric])
            ax.set_title(f"{metric} ({KINDS[metric]}) - filter {f}", fontsize=10)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), fontsize=8, frameon=False)
    fig.suptitle(title)
    save_fig(fig, f"{figname}_{HIST_YSCALE}")
    plt.show()
    return pd.DataFrame(rows)


all_stats = []
for family, names_ in CUT_FAMILIES.items():
    cut_names = [n for n in names_ if n in masks]
    missing_cuts = [n for n in names_ if n not in masks]
    if missing_cuts:
        print(f"family {family} : cut sets not found in `masks` (ignored) :", missing_cuts)
    if cut_names == ["no cut"]:
        continue

    # 1) time gaps (they do not depend on the PWV estimator, "ram" is only used to drop invalid values)
    stats_dt = plot_grid(cut_names, ["repdiff", "repinterp"], "dt_min", "ram", np.linspace(0, DT_MAX_PLOT, 61),
                         "dt (min)", "min",
                         f"{tag} - {TARGETTYPE} - {family} cuts - time gaps - protocol {HIST_PROTOCOL} - {DT_TXT}",
                         f"{TARGETTYPE}_hist_dt_{family}")
    all_stats.append(stats_dt.assign(quantity="dt_min"))

    # 2) PWV differences, for the spectrogram (ram) and spectrum (rum) fits
    for tag_ in PWV_COLS:
        if DPWV_MAX_PLOT is None:
            # same range for all the families and both metrics : 6 robust sigma of repdiff without cuts
            half = 6 * robust_sigma(get_values("repdiff", tag_, masks["no cut"])["value"], "mad")
        else:
            half = DPWV_MAX_PLOT
        stats_dpwv = plot_grid(cut_names, ["repdiff", "repinterp"], "value", tag_, np.linspace(-half, half, 81),
                               r"$\Delta$PWV (mm)", "mm",
                               f"{tag} - {TARGETTYPE} - {family} cuts - PWV {tag_} - protocol {HIST_PROTOCOL} - {DT_TXT}",
                               f"{TARGETTYPE}_hist_dpwv_{tag_}_{family}")
        all_stats.append(stats_dpwv.assign(quantity="dpwv"))

# "no cut" belongs to every family : keep it only once
stats_hist = pd.concat(all_stats, ignore_index=True).drop_duplicates(["quantity", "metric", "pwv", "filter", "cuts"])
stats_hist.to_csv(f"{pathdata}/{prefix}_{TARGETTYPE}_hist_widths.csv", index=False)

# 3) pairs without cuts : same target versus different targets
target_values = rep_pairs.df[TARGET_COL].astype(object).to_numpy()
rows = []
for tag_ in PWV_COLS:
    d = rep_pairs.differences(pwv_key=tag_, protocol="B")
    d["same_target"] = target_values[d["ip"]] == target_values[d["inx"]]
    for (f, same), g in d.groupby(["filt", "same_target"]):
        rows.append(dict(pwv=tag_, filter=f, same_target=same, n_pairs=len(g), median_dt_min=g["dt_min"].median(),
                         median_dpwv=g["repdiff"].median(), sigma_mad=robust_sigma(g["repdiff"], "mad")))
display(pd.DataFrame(rows).style.format({c: "{:.3f}" for c in ("median_dt_min", "median_dpwv", "sigma_mad")})
        .set_caption("Pairs without cuts : same target versus different targets"))

# 4) summary table : all the cut sets, without cuts, automatic and by hand
dpwv = stats_hist[stats_hist["quantity"] == "dpwv"]
cut_order = [n for n in dict.fromkeys(sum(CUT_FAMILIES.values(), [])) if n in set(dpwv["cuts"])]
index = pd.MultiIndex.from_product([PANELS, cut_order], names=["filter", "cuts"])


def column_of(metric, pwv_, col):
    d = dpwv[(dpwv["metric"] == metric) & (dpwv["pwv"] == pwv_)]
    return d.set_index(["filter", "cuts"])[col].reindex(index)


summary = pd.DataFrame(index=index)
summary["n_pairs"] = column_of("repdiff", "ram", "n")
summary["frac_pairs"] = summary["n_pairs"] / summary.xs("no cut", level="cuts")["n_pairs"].reindex(
    index.get_level_values("filter")).to_numpy()
summary["n_triplets"] = column_of("repinterp", "ram", "n")
dt_pairs = stats_hist[(stats_hist["quantity"] == "dt_min") & (stats_hist["metric"] == "repdiff")]
summary["median_dt_pairs"] = dt_pairs.set_index(["filter", "cuts"])["median"].reindex(index)
for metric in ("repdiff", "repinterp"):
    for pwv_ in PWV_COLS:
        for kind in ("mad", "iqr", "std"):
            summary[f"{metric}_{pwv_}_{kind}"] = column_of(metric, pwv_, f"sigma_{kind}")
summary.to_csv(f"{pathdata}/{prefix}_{TARGETTYPE}_hist_summary.csv")

formats = {c: "{:.3f}" for c in summary.columns}
formats.update({"n_pairs": "{:.0f}", "n_triplets": "{:.0f}", "frac_pairs": "{:.1%}", "median_dt_pairs": "{:.1f}"})
counts_cols = ["n_pairs", "frac_pairs", "n_triplets", "median_dt_pairs"]
for kind, label_ in (("mad", "sigma MAD"), ("iqr", "sigma IQR"), ("std", "standard deviation")):
    cols_ = counts_cols + [c for c in summary.columns if c.endswith(f"_{kind}")]
    display(summary[cols_].style.format({c: formats[c] for c in cols_}, na_rep="-")
            .set_caption(f"Summary, {label_} of dPWV (mm), protocol {HIST_PROTOCOL}, {DT_TXT}"))
