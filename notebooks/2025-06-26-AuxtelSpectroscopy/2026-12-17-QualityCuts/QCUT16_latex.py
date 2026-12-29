# LaTeX tables (booktabs) for a paper, used by QCUT16 and QCUT16b.
# Run with "%run -i QCUT16_latex.py" after section 8 (needs `res`, `boot`, `cuts_sets`).
# Options : set LATEX_SETS in the notebook before the run to choose the cut sets (and their order).
LATEX_SETS = [n for n in globals().get("LATEX_SETS", list(cuts_sets)) if n in cuts_sets]
UNIT = "pairs" if "n_pairs" in res.columns else "triplets"
N_COL = "n_pairs" if UNIT == "pairs" else "n_trip"
SAMPLE = "CALSPEC standard stars" if TARGETTYPE == "calspec" else "Gaia stars"
GAP_TEX = r"t_{\rm cur} - t_{\rm prev}" if UNIT == "pairs" else r"t_{\rm next} - t_{\rm prev}"
DT_TEX = "no limit on the time gap" if DTMAX_MIN is None else rf"${GAP_TEX} \leq {DTMAX_MIN:g}$~min"
ROOT = f"{prefix}_{TARGETTYPE}"

PARAM_TEX = {
    "alpha_0_1": r"$\alpha_{0,1}$", "alpha_1_1": r"$\alpha_{1,1}$", "alpha_0_2": r"$\alpha_{0,2}$",
    "gamma_0_1": r"$\gamma_{0,1}$", "gamma_1_1": r"$\gamma_{1,1}$", "gamma_2_1": r"$\gamma_{2,1}$",
    "angle [deg]": r"angle [deg]", "alpha_pix [pix]": r"$\alpha_{\rm pix}$ [pix]",
    "shift_x [pix]": r"$x$ shift [pix]", "shift_y [pix]": r"$y$ shift [pix]", "reso [nm]": r"resolution [nm]",
    "CHI2_FIT_norm": r"$\chi^2_{\rm norm}$", "P [hPa]": r"$P$ [hPa]", "D2CCD": r"$D_{\rm CCD}$ [mm]",
}
METRIC_TEX = {"repdiff": r"$\delta = {\rm PWV}_{\rm cur} - {\rm PWV}_{\rm prev}$",
              "repinterp": r"$\delta = {\rm PWV}_{\rm cur} - {\rm PWV}_{\rm interp}$"}


def tex(s):
    """Escape the LaTeX special characters of a label."""
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def num(v):
    """Number with 4 significant digits, in math mode."""
    s = f"{v:.4g}"
    if "e" in s:
        m, e = s.split("e")
        s = rf"{m} \times 10^{{{int(e)}}}"
    return f"${s}$"


def bound(b):
    """Cell of the bounds table."""
    lo, hi = (b or {}).get("min"), (b or {}).get("max")
    if lo is None and hi is None:
        return "--"
    if lo is None:
        return r"$\leq$ " + num(hi)
    if hi is None:
        return r"$\geq$ " + num(lo)
    return f"[{num(lo)}, {num(hi)}]"


def table(header, align, body, caption, label):
    return "\n".join([r"\begin{table*}", r"\centering", r"\renewcommand{\arraystretch}{1.25}",
                      rf"\caption{{{caption}}}", rf"\label{{{label}}}",
                      r"\resizebox{\ifdim\width>\textwidth\textwidth\else\width\fi}{!}{%",
                      rf"\begin{{tabular}}{{{align}}}", r"\toprule", header, r"\midrule", *body,
                      r"\bottomrule", r"\end{tabular}}", r"\end{table*}", ""])


def perf_table(metric):
    """Performances of the cut sets, per filter and for all filters, protocol B."""
    names_ = ["no cut"] + LATEX_SETS
    resB = res[res["protocol"] == "B"].set_index(["cuts", "filter"])
    bt = boot.set_index(["cuts", "metric", "filter"])
    header = (r"Cuts & $f_{\rm spec}$ [\%] & $N_{\rm " + UNIT + r"}$ & $\sigma_{\rm ram}$ [mm] & $R_{\rm ram}$"
              r" & $\sigma_{\rm rum}$ [mm] & $R_{\rm rum}$ \\")
    body = []
    for i, f in enumerate(PWV_FILTER_LIST + ["all"]):
        if i:
            body.append(r"\midrule")
        body.append(rf"\multicolumn{{7}}{{c}}{{{'All filters' if f == 'all' else 'Filter ' + tex(f)}}} \\")
        for name in names_:
            r = resB.loc[(name, f)]
            cells = [tex(name), f"{100 * r['frac_spec']:.1f}", f"{int(r[N_COL])}"]
            for tag_ in ("ram", "rum"):
                sig = r[f"{metric}_{tag_}_sigma_mad"]
                cells.append("--" if not np.isfinite(sig) else f"{sig:.3f}")
                if name == "no cut":
                    cells.append("1")
                    continue
                b = bt.loc[(name, f"{metric}_{tag_}", f)]
                if not np.isfinite(b["ratio"]):
                    cells.append("--")
                else:
                    cells.append(rf"${b['ratio']:.3f}^{{{b['hi'] - b['ratio']:+.3f}}}_{{{b['lo'] - b['ratio']:+.3f}}}$")
            body.append(" & ".join(cells) + r" \\")
    caption = (rf"PWV repeatability for the {SAMPLE}, from {UNIT} of consecutive spectra of the same filter and night "
               rf"(targets may differ), with {DT_TEX}. {METRIC_TEX[metric]}; $\sigma = 1.4826\,{{\rm MAD}}(\delta)$ for the "
               r"spectrogram (ram) and spectrum (rum) fits. $f_{\rm spec}$ is the fraction of spectra passing the cuts and "
               r"$R = \sigma_{\rm cuts} / \sigma_{\rm no\ cut}$, with its 95\% interval from a bootstrap on the nights. "
               rf"The {UNIT} are built before the cuts.")
    return table(header, "lrrcccc", body, caption, f"tab:{prefix}_{metric}")


def bounds_tables():
    """One table of the bounds per filter."""
    out = []
    used = [p for p in PARAMS if any(p in cuts_sets[n] for n in LATEX_SETS)]
    for f in PWV_FILTER_LIST:
        header = "Parameter & " + " & ".join(tex(n) for n in LATEX_SETS) + r" \\"
        body = [" & ".join([PARAM_TEX.get(p, tex(p))] + [bound(cuts_sets[n].get(p, {}).get(f)) for n in LATEX_SETS]) + r" \\"
                for p in used]
        caption = rf"Bounds of the quality cuts for filter {tex(f)} ({SAMPLE})."
        out.append(table(header, "l" + "c" * len(LATEX_SETS), body, caption, f"tab:{prefix}_bounds_{f}"))
    return "\n".join(out)


metrics_ = ["repdiff"] + (["repinterp"] if "repinterp_ram_sigma_mad" in res.columns else [])
files = {f"{ROOT}_table_{m}.tex": perf_table(m) for m in metrics_}
files[f"{ROOT}_table_bounds.tex"] = bounds_tables()
files[f"{ROOT}_tables_preview.tex"] = "\n".join(
    [r"\documentclass{article}", r"\usepackage[margin=1.5cm,landscape]{geometry}", r"\usepackage{booktabs,graphicx}",
     r"\begin{document}"] + [rf"\input{{{n}}}" + "\n" + r"\clearpage" for n in files] + [r"\end{document}", ""])
for fname, text in files.items():
    with open(f"{pathdata}/{fname}", "w") as fh:
        fh.write(text)
    print("written", f"{pathdata}/{fname}")
print(files[f"{ROOT}_table_repdiff.tex"])
