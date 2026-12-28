# Histograms of the time gaps and of the PWV differences, without and with cuts
#   repdiff   : PAIRS    of consecutive spectra,  dt = t_cur  - t_prev
#   repinterp : TRIPLETS of consecutive spectra,  dt = t_next - t_prev
#
# Run from QCUT16 with "%run -i QCUT16_histograms.py", after section 8 (needs `masks`)
# and after the cell creating `rep_pairs`.

CUTS_TO_PLOT = ["no cut", "auto-loose", "auto-medium", "auto-strict"]   # keys of `masks`
HIST_PROTOCOL = protocol_rep      # "B" : fixed pairs / triplets ; "A" : neighbours recomputed
DT_MAX_PLOT = 60.0                # x range of the dt histograms (min)
DPWV_MAX_PLOT = None              # x half range of the dPWV histograms (mm), None = automatic
# y scale of the histograms : "linear" or "log". Set HIST_YSCALE in the notebook before %run -i to change it
HIST_YSCALE = globals().get("HIST_YSCALE", "linear")
HIST_COLORS = {"no cut": "grey", **{f"auto-{n}": c for n, c in LEVEL_COLORS.items()}}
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


def plot_grid(metrics, column, tag_, bins, xlabel, unit, title, figname):
    """One row per metric, one column per filter : overlaid histograms, widths in the legend."""
    fig, axs = plt.subplots(len(metrics), len(PANELS), figsize=(5 * len(PANELS), 4.6 * len(metrics)),
                            layout="constrained", squeeze=False)
    rows = []
    for i, metric in enumerate(metrics):
        data = {name: get_values(metric, tag_, masks[name]) for name in CUTS_TO_PLOT}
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


# 1) time gaps (they do not depend on the PWV estimator, "ram" is only used to drop invalid values)
stats_dt = plot_grid(["repdiff", "repinterp"], "dt_min", "ram", np.linspace(0, DT_MAX_PLOT, 61),
                     "dt (min)", "min", f"{tag} - {TARGETTYPE} - time gaps - protocol {HIST_PROTOCOL} - {DT_TXT}",
                     f"{TARGETTYPE}_hist_dt")

# 2) PWV differences, for the spectrogram (ram) and spectrum (rum) fits
stats_dpwv = []
for tag_ in PWV_COLS:
    if DPWV_MAX_PLOT is None:
        # same range for both metrics : 6 robust sigma of repdiff without cuts
        half = 6 * robust_sigma(get_values("repdiff", tag_, masks["no cut"])["value"], "mad")
    else:
        half = DPWV_MAX_PLOT
    stats_dpwv.append(plot_grid(["repdiff", "repinterp"], "value", tag_, np.linspace(-half, half, 81),
                                r"$\Delta$PWV (mm)", "mm",
                                f"{tag} - {TARGETTYPE} - PWV {tag_} - protocol {HIST_PROTOCOL} - {DT_TXT}",
                                f"{TARGETTYPE}_hist_dpwv_{tag_}"))

stats_hist = pd.concat([stats_dt.assign(quantity="dt_min")] + [s.assign(quantity="dpwv") for s in stats_dpwv],
                       ignore_index=True)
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
