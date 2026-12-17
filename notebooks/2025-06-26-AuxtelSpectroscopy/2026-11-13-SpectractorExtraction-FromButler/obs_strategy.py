"""Paper figures describing the AuxTel spectro-photometric observation strategy.

Every ``plot_*`` function takes the exposure table returned by ``prepare``
(one row per exposure) and/or the target catalog returned by ``build_catalog``,
and returns a matplotlib Figure.

Requires: numpy, pandas, matplotlib, astropy, astroquery>=0.4.8, getCalspec.
"""
import os
import re

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.coordinates import AltAz, EarthLocation, SkyCoord
from astropy.time import Time
from matplotlib.colors import LogNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.patheffects import withStroke

FILTERS = ["empty", "BG40", "OG550"]
FCOLORS = {"empty": "green", "BG40": "blue", "OG550": "red"}
POLAR = "HD185975"  # CALSPEC standard close to the south celestial pole
# Known typos in the TARGET header; the recorded RA/DEC match the corrected name.
TARGET_ALIASES = {"HD160760": "HD167060"}

# Rubin LSST Deep Drilling Fields, (ra, dec) in degrees (ICRS), baseline survey strategy
# (survey-strategy.lsst.io); EDFS is split in two pointings sharing the DDF visits.
DDF_FIELDS = {
    "ELAIS-S1": (9.45, -44.00),
    "XMM-LSS": (35.71, -4.75),
    "ECDFS": (53.12, -28.10),
    "COSMOS": (150.10, 2.18),
    "EDFS-a": (58.90, -49.32),
    "EDFS-b": (63.60, -47.60),
}
DDF_STYLE = dict(marker="X", s=90, c="k", edgecolors="white", linewidths=0.8, zorder=12)


def ddf_positions():
    """Rubin DDF positions as a DataFrame (index = field name, columns ra, dec)."""
    return pd.DataFrame(DDF_FIELDS, index=["ra", "dec"]).T


def ddf_labels(ddf):
    """(name, ra, dec) to write on a map; EDFS-a and -b share one label."""
    for name, row in ddf.iterrows():
        if name == "EDFS-b":
            continue
        yield ("EDFS" if name == "EDFS-a" else name), row["ra"], row["dec"]
PACHON = EarthLocation(lat=-30.2446 * u.deg, lon=-70.7494 * u.deg, height=2663 * u.m)
BV_NORM = Normalize(-0.35, 1.0)
BV_CMAP = plt.cm.RdYlBu_r

# see https://matplotlib.org/3.1.0/gallery/lines_bars_and_markers/linestyles.html
linestyle_str = [
     ('solid', 'solid'),      # Same as (0, ()) or '-'
     ('dotted', 'dotted'),    # Same as (0, (1, 1)) or '.'
     ('dashed', 'dashed'),    # Same as '--'
     ('dashdot', 'dashdot')]  # Same as '-.'

linestyle_tuple = [
     ('loosely dotted',        (0, (1, 10))),
     ('dotted',                (0, (1, 1))),
     ('densely dotted',        (0, (1, 1))),

     ('loosely dashed',        (0, (5, 10))),
     ('dashed',                (0, (5, 5))),
     ('densely dashed',        (0, (5, 1))),

     ('loosely dashdotted',    (0, (3, 10, 1, 10))),
     ('dashdotted',            (0, (3, 5, 1, 5))),
     ('densely dashdotted',    (0, (3, 1, 1, 1))),

     ('dashdotdotted',         (0, (3, 5, 1, 5, 1, 5))),
     ('loosely dashdotdotted', (0, (3, 10, 1, 10, 1, 10))),
     ('densely dashdotdotted', (0, (3, 1, 1, 1, 1, 1)))]


# Hydrogen Balmer lines
balmer_lines = {
        r"H$\alpha$": 656.28,
        r"H$\beta$": 486.13,
        r"H$\gamma$": 434.05,
        r"H$\delta$": 410.17,
    }

def normalize_target(name):
    """Merge spelling variants, e.g. 'HD 38666' / 'HD038666' -> 'HD38666'."""
    s = str(name).strip().replace(" ", "")
    m = re.fullmatch(r"HD0*(\d+)", s, flags=re.IGNORECASE)
    s = f"HD{m.group(1)}" if m else s
    return TARGET_ALIASES.get(s, s)


def check_pointing(df, cat, max_sep_deg=0.2):
    """Compare recorded RA/DEC (median per target) with catalog positions.

    Returns the targets whose pointing is farther than max_sep_deg from the
    catalog position, which flags mislabelled TARGET names.
    """
    rec = df.groupby("target")[["RA", "DEC"]].median()
    rec = rec.join(cat[["ra", "dec"]]).dropna()
    sep = SkyCoord(rec["RA"].to_numpy() * u.deg, rec["DEC"].to_numpy() * u.deg).separation(
        SkyCoord(rec["ra"].to_numpy() * u.deg, rec["dec"].to_numpy() * u.deg))
    rec["sep_deg"] = sep.deg
    bad = rec[rec["sep_deg"] > max_sep_deg]
    print(f"Pointing check: {len(bad)} / {len(rec)} targets farther than {max_sep_deg} deg")
    return bad


def relabel_by_pointing(df, cat, max_sep_deg=0.2):
    """Fix mislabelled TARGET names row by row from the recorded RA/DEC.

    A row is relabelled when it points farther than max_sep_deg from the
    catalog position of its own target, but within max_sep_deg of another
    target of the catalog. The true target must therefore be in the catalog.
    """
    out = df.copy()
    known = cat.dropna(subset=["ra", "dec"])
    ok = np.isfinite(out["RA"]) & np.isfinite(out["DEC"]) & out["target"].isin(known.index)
    sub = out[ok]
    rows = SkyCoord(sub["RA"].to_numpy() * u.deg, sub["DEC"].to_numpy() * u.deg)
    ref = SkyCoord(known["ra"].to_numpy() * u.deg, known["dec"].to_numpy() * u.deg)
    idx, sep_near, _ = rows.match_to_catalog_sky(ref)
    nearest = known.index.to_numpy()[idx]
    own = known.loc[sub["target"], ["ra", "dec"]]
    sep_own = rows.separation(SkyCoord(own["ra"].to_numpy() * u.deg,
                                       own["dec"].to_numpy() * u.deg))
    wrong = (sep_own.deg > max_sep_deg) & (sep_near.deg < max_sep_deg)
    wrong &= nearest != sub["target"].to_numpy()
    changed = sub.index[wrong]
    if len(changed):
        summary = pd.DataFrame({"old": out.loc[changed, "target"].to_numpy(),
                                "new": nearest[wrong]}).value_counts()
        print("Relabelled exposures (old, new):")
        print(summary.to_string())
    else:
        print("No exposure relabelled")
    out.loc[changed, "target"] = nearest[wrong]
    return out


def simbad_name(target):
    """Identifier understood by SIMBAD."""
    if target.startswith("HD"):
        return f"HD {target[2:]}"
    if target.startswith("WD"):
        return "WD " + target[2:].lstrip("_")
    m = re.fullmatch(r"BD([+-]\d{2})(\d+)", target)
    return f"BD{m.group(1)} {m.group(2)}" if m else target


def prepare(df):
    """Keep empty/BG40/OG550 exposures; add target, filt, date, night."""
    out = df.copy()
    prefix = out["FILTER"].astype(str).str.split("~").str[0]
    out["filt"] = prefix.str.split("_").str[0]
    n_all = len(out)
    out = out[out["filt"].isin(FILTERS)].copy()
    print(f"{n_all - len(out)} / {n_all} exposures dropped (other filters)")
    out["target"] = out["TARGET"].map(normalize_target)
    out["date"] = pd.to_datetime(out["DATE-OBS"], format="ISO8601")
    out["night"] = out["id"] // 100_000
    return out


def build_catalog(targets, cache="data/target_catalog.csv"):
    """Query SIMBAD (position, type, parallax, magnitudes); cached to CSV."""
    if cache and os.path.exists(cache):
        cat = pd.read_csv(cache, index_col="target")
        if set(targets) <= set(cat.index):
            return cat.loc[list(targets)]

    for server in ("simbad.cds.unistra.fr", "simbad.harvard.edu"):
        try:
            rows = _query_simbad(targets, server)
            break
        except Exception as err:  # pyvo, requests or urllib3 errors
            print(f"{server} unavailable: {type(err).__name__}")
    else:
        print("SIMBAD down: using Hipparcos (CfA VizieR mirror), HD stars only")
        rows = _query_hipparcos(targets)
        cache = None  # do not cache this partial catalog
    return _finalize(rows, cache)


def _query_simbad(targets, server):
    from astroquery.simbad import SimbadClass

    Simbad = SimbadClass()
    Simbad.server = server
    rows = []
    for target in targets:
        row = {"target": target}
        obj = Simbad.query_object(simbad_name(target))
        if obj is None or len(obj) == 0:
            print(f"WARNING: {target} not resolved by SIMBAD")
            rows.append(row)
            continue
        main_id = str(obj["main_id"][0])
        escaped = main_id.replace("'", "''")
        res = Simbad.query_tap(
            'SELECT b.ra, b.dec, b.sp_type, b.otype, b.plx_value, f."filter", f.flux '
            "FROM basic AS b LEFT JOIN flux AS f ON f.oidref = b.oid "
            f"WHERE b.main_id = '{escaped}'"
        ).to_pandas()
        first = res.iloc[0]
        row.update(main_id=main_id, ra=first["ra"], dec=first["dec"],
                   sp_type=first["sp_type"], otype=first["otype"],
                   plx=first["plx_value"])
        for band, flux in zip(res["filter"], res["flux"]):
            if band in ("U", "B", "V", "R", "G", "J"):
                row[band] = flux
        rows.append(row)

    return rows


def _query_hipparcos(targets):
    """Fallback: position, V, B-V, parallax and type from Hipparcos (I/239)."""
    from astroquery.vizier import Vizier

    vizier = Vizier(vizier_server="vizier.cfa.harvard.edu",
                    columns=["HD", "RAICRS", "DEICRS", "Vmag", "B-V", "Plx", "SpType"])
    rows = []
    for target in targets:
        row = {"target": target}
        res = (vizier.query_constraints(catalog="I/239/hip_main", HD=target[2:])
               if target.startswith("HD") else [])
        if len(res) == 0:
            print(f"WARNING: {target} not found in Hipparcos")
        else:
            star = res[0].to_pandas().iloc[0]
            row.update(ra=star["RAICRS"], dec=star["DEICRS"], V=star["Vmag"],
                       B=star["Vmag"] + star["B-V"], plx=star["Plx"],
                       sp_type=star["SpType"])
        rows.append(row)
    return rows


def _finalize(rows, cache):
    """Assemble the catalog table, derive B-V and M_V, and cache it."""
    cat = pd.DataFrame(rows).set_index("target")
    cat = cat.reindex(columns=["main_id", "ra", "dec", "sp_type", "otype", "plx",
                               "U", "B", "V", "R", "G", "J"])
    cat["BV"] = cat["B"] - cat["V"]
    plx = cat["plx"].where(cat["plx"] > 0)  # mas
    cat["MV"] = cat["V"] + 5 * np.log10(plx) - 10  # no extinction correction
    if cache:
        os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
        cat.to_csv(cache)
    return cat


def add_airmass(df, cat):
    """Add 'airmass', computed from catalog position and DATE-OBS (UTC)."""
    out = df.copy()
    coords = SkyCoord(cat.loc[out["target"], "ra"].to_numpy() * u.deg,
                      cat.loc[out["target"], "dec"].to_numpy() * u.deg)
    frame = AltAz(obstime=Time(out["date"].to_numpy()), location=PACHON)
    altaz = coords.transform_to(frame)
    secz = np.asarray(altaz.secz)
    out["airmass"] = np.where(np.asarray(altaz.alt.deg) > 5, secz, np.nan)
    return out


def counts_table(df):
    """Exposures per target and filter, most observed target first."""
    tab = pd.crosstab(df["target"], df["filt"]).reindex(columns=FILTERS, fill_value=0)
    return tab.loc[tab.sum(axis=1).sort_values(ascending=False).index]


def plot_counts(df):
    tab = counts_table(df)
    fig, ax = plt.subplots(figsize=(14, 5))
    x = np.arange(len(tab))
    for i, f in enumerate(FILTERS):
        ax.bar(x + (i - 1) * 0.27, tab[f], 0.27, color=FCOLORS[f], label=f)
    ax.set_yscale("log")
    ax.set_ylim(0.8, None)
    ax.set_xticks(x, tab.index, rotation=90)
    ax.set_xlim(-0.6, len(tab) - 0.4)
    ax.set_ylabel("Number of exposures")
    ax.legend(title="Filter", ncol=3)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


def plot_monthly_heatmap(df):
    """Target x month map of exposure counts (replaces the strip plot)."""
    order = counts_table(df).index
    month = df["date"].dt.to_period("M")
    months = pd.period_range(month.min(), month.max(), freq="M")
    tab = pd.crosstab(df["target"], month).reindex(index=order, columns=months,
                                                   fill_value=0)
    fig, ax = plt.subplots(figsize=(14, 9))
    data = np.ma.masked_equal(tab.to_numpy(), 0)
    im = ax.imshow(data, aspect="auto", cmap="viridis",
                   norm=LogNorm(1, max(tab.to_numpy().max(), 2)),
                   interpolation="nearest")
    ax.set_yticks(range(len(order)), order, fontsize=12)
    ticks = [i for i, m in enumerate(months) if m.month in (1, 7)]
    ax.set_xticks(ticks, [str(months[i]) for i in ticks])
    ax.set_xlabel("Month")
    fig.colorbar(im, ax=ax, label="Exposures per month", pad=0.01)
    fig.tight_layout()
    return fig


def plot_color_magnitude(df, cat):
    """Left: apparent V vs B-V (exposure budget). Right: M_V vs B-V (HR)."""
    n = df["target"].value_counts().reindex(cat.index).fillna(0)
    size = 25 + 90 * np.log10(n.clip(lower=1))
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=True)
    for ax, col, label in zip(axes, ["V", "MV"], ["V (apparent)", "$M_V$ (absolute)"]):
        ax.scatter(cat["BV"], cat[col], s=size, c=cat["BV"], cmap=BV_CMAP,
                   norm=BV_NORM, edgecolor="k", linewidth=0.6)
        for name in n.nlargest(8).index:
            if np.isfinite(cat.loc[name, col]) and np.isfinite(cat.loc[name, "BV"]):
                ax.annotate(name, (cat.loc[name, "BV"], cat.loc[name, col]),
                            xytext=(5, 5), textcoords="offset points", fontsize=8)
        ax.set_xlabel("B - V")
        ax.set_ylabel(label)
        ax.invert_yaxis()
        ax.grid(alpha=0.3)
    missing = cat.index[cat[["BV", "V"]].isna().any(axis=1)]
    if len(missing):
        print("Not plotted (no B/V):", ", ".join(missing))
    fig.tight_layout()
    return fig


def plot_skymap(df, cat, nlabels=20, size_range=(1.0, 300.0), show_ddf=False):
    """South polar projection; dashed line = Galactic plane.

    Same target labelling and B-V colour map as plot_skymap_skyproj: the ``nlabels``
    most observed targets and the polar standard are named; grey = no B-V.
    Marker area grows linearly with log10(number of exposures), from size_range[0]
    (1 exposure) to size_range[1] (most observed target); a legend gives the scale.
    """
    cat = cat.dropna(subset=["ra", "dec"])
    n = df["target"].value_counts().reindex(cat.index).fillna(0)
    smin, smax = size_range
    nmax = max(float(n.max()), 10.0)

    def area(k):  # marker area in pt^2, linear in log10(exposures)
        return smin + (smax - smin) * np.log10(np.clip(k, 1, None)) / np.log10(nmax)

    rmax = 90 + max(10.0, np.nanmax(cat["dec"]) + 5)
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={"projection": "polar"})
    cmap = BV_CMAP.copy()
    cmap.set_bad("0.6")  # targets without B-V
    sc = ax.scatter(np.radians(cat["ra"]), 90 + cat["dec"],
                    s=area(n.to_numpy()),
                    c=cat["BV"].to_numpy(dtype=float),
                    cmap=cmap, norm=BV_NORM, edgecolor="k", linewidth=0.6,
                    plotnonfinite=True, zorder=3)
    gal = SkyCoord(l=np.linspace(0, 360, 721) * u.deg, b=np.zeros(721) * u.deg,
                   frame="galactic").icrs
    r = np.where(90 + gal.dec.deg <= rmax, 90 + gal.dec.deg, np.nan)
    ax.plot(gal.ra.rad, r, "k--", lw=0.8, alpha=0.5, label="Galactic plane")
    labelled = list(n.nlargest(nlabels).index)
    if POLAR in cat.index and POLAR not in labelled:
        labelled.append(POLAR)
    for name in labelled:
        ax.text(np.radians(cat.loc[name, "ra"] + 2), 90 + cat.loc[name, "dec"] + 4, name,
                fontsize=8, ha="center", va="bottom", zorder=11)
    # Rubin DDF fields (black crosses), optional
    if show_ddf:
        ddf = ddf_positions()
        ax.scatter(np.radians(ddf["ra"]), 90 + ddf["dec"], label="Rubin DDF", **DDF_STYLE)
        for name, ra, dec in ddf_labels(ddf):
            ax.text(np.radians(ra), 90 + dec - 4, name, fontsize=8, fontweight="bold",
                    ha="center", va="top", zorder=13)
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_thetagrids(range(0, 360, 45), [f"{h}h" for h in range(0, 24, 3)])
    decs = np.array([-60, -30, 0])
    ax.set_rgrids(90 + decs, [f"{d}°" for d in decs])
    ax.set_ylim(0, rmax)
    # Legends in the empty corners of the (square) axes box
    legend_milky_way = ax.legend(loc="upper left", fontsize=10)
    ax.add_artist(legend_milky_way)
    refs = [k for k in (10, 100, 1000, 10000) if k <= nmax]
    size_handles = [Line2D([], [], marker="o", ls="", mfc="0.85", mec="k", mew=0.6,
                           ms=np.sqrt(area(k)), label=f"{k}") for k in refs]
    ax.legend(handles=size_handles, title="Observations", loc="lower left", fontsize=10,
              title_fontsize=10, labelspacing=1.2, borderpad=0.08)
    ax.set_title("Targets skymap",fontsize=16,y = 1.05)
    fig.colorbar(sc, ax=ax, label="B - V", shrink=0.7, pad=0.06)
    fig.tight_layout()
    return fig


def plot_skymap_skyproj(df, cat, projection="mcbryde", nlabels=20, dec_max=20.0,
                        #size_range=(10.0, 150.0)):
                        size_range=(1.0, 300.0), show_ddf=False):
    """Southern sky (dec <= dec_max) with skyproj: 'mcbryde' or 'laea' (south pole).

    show_ddf=True adds the Rubin LSST Deep Drilling Fields as black crosses.

    Marker area grows linearly with log10(number of exposures), from size_range[0]
    (1 exposure) to size_range[1] (most observed target); a legend gives the scale.
    """
    import skyproj
    from matplotlib.transforms import IdentityTransform

    cat = cat.dropna(subset=["ra", "dec"])
    north = cat[cat["dec"] > dec_max]
    if len(north):
        print(f"Not shown (dec > {dec_max}):",
              ", ".join(f"{t} ({d:+.1f})" for t, d in north["dec"].items()))
    cat = cat[cat["dec"] <= dec_max]
    n = df["target"].value_counts().reindex(cat.index).fillna(0)
    smin, smax = size_range
    nmax = max(float(n.max()), 10.0)

    def area(k):  # marker area in pt^2, linear in log10(exposures)
        return smin + (smax - smin) * np.log10(np.clip(k, 1, None)) / np.log10(nmax)

    cmap = BV_CMAP.copy()
    cmap.set_bad("0.6")  # targets without B-V

    fig, ax = plt.subplots(figsize=(10, 8) if projection == "mcbryde" else (12,8))
    if projection == "mcbryde":
        sp = skyproj.McBrydeSkyproj(ax=ax, lon_0=0.0, extent=[0, 360, -90, dec_max])
    else:
        sp = skyproj.LaeaSkyproj(ax=ax, lat_0=-90.0)
        # Square window (projected coordinates) enclosing the dec <= dec_max disc.
        # set_extent() with lon/lat would crop it; this relies on skyproj internals.
        lon = np.linspace(0.0, 360.0, 361)
        ring = sp._ax.projection.transform_points(lon, np.full_like(lon, dec_max))
        r = 1.01 * np.abs(ring).max()
        #r = 1.3 * np.abs(ring).max()
        sp._ax.set_extent([-r, r, -r, r], lonlat=False)
        sp._extent_xy = sp._ax.get_extent(lonlat=False)
        sp._draw_bounds()
        # Replace the border tick labels by labels drawn inside the disc
        sp._ax._ticklabels_visibility = dict.fromkeys(("left", "right", "top", "bottom"), False)
        for h in range(0, 24, 2):
            sp._ax.text(15.0 * h, dec_max - 7.0, f"{h}h", ha="center", va="center",
                        fontsize=9, color="0.3")
        for dec in (-60, -30, 0):
            sp._ax.text(195.0, dec + 2.0, f"{dec}°", ha="center", va="bottom",
                        fontsize=9, color="0.3")
    sp.draw_milky_way(width=10, label="Galactic plane")
    sc = sp.ax.scatter(cat["ra"].to_numpy(), cat["dec"].to_numpy(),
                       s=area(n.to_numpy()),
                       c=cat["BV"].to_numpy(dtype=float), cmap=cmap, norm=BV_NORM,
                       edgecolors="k", linewidths=0.6, plotnonfinite=True,
                       zorder=10, clip_on=False)
    sc.set_transform(IdentityTransform())  # project positions, not marker shapes
    labelled = list(n.nlargest(nlabels).index)
    if POLAR in cat.index and POLAR not in labelled:
        labelled.append(POLAR)
    for name in labelled:
        sp.ax.text(cat.loc[name, "ra"]+2, cat.loc[name, "dec"] + 4, name,
                   fontsize=8, ha="center", va="bottom", zorder=11)
    # Rubin DDF fields (black crosses), optional
    if show_ddf:
        ddf = ddf_positions()
        ddf = ddf[ddf["dec"] <= dec_max]
        dsc = sp.ax.scatter(ddf["ra"].to_numpy(), ddf["dec"].to_numpy(),
                            label="Rubin DDF", clip_on=False, **DDF_STYLE)
        dsc.set_transform(IdentityTransform())
        for name, ra, dec in ddf_labels(ddf):
            sp.ax.text(ra, dec - 4, name, fontsize=8, fontweight="bold",
                       ha="center", va="top", zorder=13)
    #fig.colorbar(sc, ax=sp.ax, label="B - V", shrink=0.6, pad=0.08)
    fig.colorbar(sc, ax=sp.ax, label="B - V", shrink=0.8, pad=0.05)
    # Legends: inside the corners for the polar view, below the map for McBryde
    if projection == "mcbryde":
        # Anchor the legends just under the x label, whatever the font sizes
        fig.canvas.draw()
        label_box = sp.ax.xaxis.label.get_window_extent()
        y_leg = sp.ax.transAxes.inverted().transform((0.0, label_box.y0))[1] - 0.02
        kw1 = dict(loc="upper left", bbox_to_anchor=(0.0, y_leg))
        kw2 = dict(loc="upper right", bbox_to_anchor=(1.04, y_leg))
    else:
        kw1, kw2 = dict(loc="upper left"), dict(loc="lower left")
    legend_milky_way = sp.ax.legend(fontsize=10, **kw1)
    sp.ax.add_artist(legend_milky_way)
    refs = [k for k in (10, 100, 1000, 10000) if k <= nmax]
    size_handles = [Line2D([], [], marker="o", ls="", mfc="0.85", mec="k", mew=0.6,
                           ms=np.sqrt(area(k)), label=f"{k}") for k in refs]
    sp.ax.legend(handles=size_handles, title="Observations", fontsize=8, title_fontsize=8,
                 labelspacing=1.2, borderpad=0.5,
                 ncol=len(refs) if projection == "mcbryde" else 1, **kw2)
    if projection == "mcbryde":
        sp.ax.set_title("Targets skymap",fontsize=16,y = 1.3)
    else:
        sp.ax.set_title("Targets skymap",fontsize=16,y = 1.01)
    return fig


def plot_calspec_spectra(df, cat, wmin=350.0, wmax=1050.0, nobs_min=1000):
    """CALSPEC spectra normalized at 550 nm, stacked from blue to red.

    Only targets with more than ``nobs_min`` exposures (all filters) are shown.
    """
    import getCalspec

    counts = df["target"].value_counts()
    spectra, missing = {}, []
    # import spectra from getCalspec
    for target in counts[counts > nobs_min].index:
        try:
            tab = getCalspec.Calspec(target).get_spectrum_table()
        except (KeyError, RuntimeError, ValueError, OSError):
            missing.append(target)
            continue
        wl = np.asarray(tab["WAVELENGTH"], dtype=float) / 10.0  # Angstrom -> nm
        fl = np.asarray(tab["FLUX"], dtype=float)
        sel = (wl >= wmin) & (wl <= wmax)
        ref = np.nanmedian(fl[(wl > 545) & (wl < 555)])
        spectra[target] = (wl[sel], fl[sel] / ref)
    print(f"CALSPEC spectra: {len(spectra)} (targets with more than {nobs_min} exposures); "
          f"not found: {', '.join(missing) or 'none'}")

    color = cat["BV"].reindex(list(spectra)).sort_values()

    # create the figure; height grows with the number of stacked spectra
    #fig, ax = plt.subplots(figsize=(7, max(4.0, min(9.0, 1.5 + 0.45 * len(spectra)))))
    fig, ax = plt.subplots(figsize=(7, max(4.0, min(9.0, 1.2 + 0.4 * len(spectra)))))
    #step = 0.35  # vertical offset in dex
    step = 0.3  # vertical offset in dex
    for i, (target, bv) in enumerate(color.items()):
        wl, fl = spectra[target]
        offset = -i * step
        with np.errstate(invalid="ignore", divide="ignore"):
            y = np.log10(fl) + offset
        c = BV_CMAP(BV_NORM(bv)) if np.isfinite(bv) else "gray"
        ax.plot(wl, y, color=c, lw=2.0)
        #ax.plot(wl, y, color="black", linestyle=linestyle_tuple['loosely dotted'], linewidth=1.5)

        
        # Label in front of the red end of the curve, with the same colour
        #end = (wl > wl[-1] - 20) & np.isfinite(y)
        #ax.text(wl[-1] + 8, np.median(y[end]) if end.any() else offset,
        #        f"{target} ({counts.get(target, 0)})",
        #        #color=c, fontsize=8, fontweight="bold", va="center",
        #        color=c, fontsize=10, fontweight="bold", va="center",
                #path_effects=[withStroke(linewidth=1.2, foreground="0.35")])
        #       )

        end = (wl > wl[-1] - 250) & np.isfinite(y)
        ax.text(
            wmax - 10,
            np.median(y[end]) if end.any() else offset,
            f"{target} ({counts.get(target, 0)})",
            color=c,
            fontsize=10,
            fontweight="bold",
            va="center",
            ha="right",
            bbox=dict(
                facecolor="white",
                alpha=0.65,
                edgecolor="none",
                boxstyle="round,pad=0.25"
                ),
            zorder=10
            )
        
    ax.axvline(550, color="red", ls="--", lw=1)
    ax.text(555, 0.98, "OG550 cut", color="red", fontsize=16, va="top",
            transform=ax.get_xaxis_transform())
    ax.axvspan(wmin, 600, color="blue", alpha=0.05)
    ax.text(wmin + 5, 0.98, "BG40 (approx.)", color="blue", fontsize=16, va="top",
            transform=ax.get_xaxis_transform())
    ax.set_xlim(wmin, wmax)
    ax.set_xlabel("Wavelength [nm]",fontsize=18)
    ax.set_ylabel(r"$\log_{10}(F_\lambda / F_{550})$ + offset",fontsize=18)
    ax.set_yticks([])
    #ax.set_title("Label: target (number of exposures)" +
    #             (f", targets with more than {nobs_min} exposures" if nobs_min else ""),
    #             fontsize=14)
    ax.set_title((f"Spectra from targets with more than {nobs_min} exposures" if nobs_min else ""),
                 fontsize=14)

    for label, wavelength in balmer_lines.items():
        if wmin <= wavelength <= wmax:
            ax.axvline(wavelength, color="black", ls=":", lw=1.2, alpha=0.8)
            ax.text(
                wavelength, 0.02, label,
                transform=ax.get_xaxis_transform(),
                ha="center", va="bottom",
                fontsize=10, color="black",
                rotation=0
            )
    
    fig.tight_layout()
    return fig


def plot_calspec_normalized(df, cat, wmin=350.0, wmax=1050.0, nobs_min=0, nlabels=3):
    """CALSPEC spectra normalized to 1 at 550 nm: all curves cross at that point.

    Colour = B-V. Labelled: the bluest, the reddest and the ``nlabels`` most
    observed targets, as 'target (number of exposures)'.
    """
    import getCalspec
    from matplotlib.cm import ScalarMappable

    counts = df["target"].value_counts()
    spectra = {}
    for target in counts[counts > nobs_min].index:
        try:
            tab = getCalspec.Calspec(target).get_spectrum_table()
        except (KeyError, RuntimeError, ValueError, OSError):
            print(f"No CALSPEC spectrum for {target}")
            continue
        wl = np.asarray(tab["WAVELENGTH"], dtype=float) / 10.0  # Angstrom -> nm
        fl = np.asarray(tab["FLUX"], dtype=float)
        sel = (wl >= wmin) & (wl <= wmax)
        spectra[target] = (wl[sel], fl[sel] / np.nanmedian(fl[(wl > 545) & (wl < 555)]))
    print(f"CALSPEC spectra: {len(spectra)} (targets with more than {nobs_min} exposures)")
    bv = cat["BV"].reindex(list(spectra))

    fig, ax = plt.subplots(figsize=(8.3, 6))
    for target in counts.index[::-1]:  # most observed drawn last, on top
        if target not in spectra:
            continue
        wl, fl = spectra[target]
        c = BV_CMAP(BV_NORM(bv[target])) if np.isfinite(bv[target]) else "gray"
        ax.plot(wl, fl, color=c, lw=1.5)
    ax.plot([550], [1.0], "ko", ms=6, zorder=10)

    labelled = list(counts[counts.index.isin(spectra)].index[:nlabels])
    if bv.notna().any():
        labelled += [bv.idxmin(), bv.idxmax()]
    for target in dict.fromkeys(labelled):
        wl, fl = spectra[target]
        c = BV_CMAP(BV_NORM(bv[target])) if np.isfinite(bv[target]) else "gray"
        ax.annotate(f"{target}\n ({counts[target]})", (wl[-1], fl[-1]), xytext=(6, 0),
                    textcoords="offset points", color=c, fontsize=10,
                    fontweight="bold", va="center")
    ax.set_yscale("log")
    ax.axvline(550, color="red", ls="--", lw=1)
    ax.text(555, 0.98, "OG550 cut", color="red", fontsize=14, va="top",
            transform=ax.get_xaxis_transform())
    ax.axvspan(wmin, 600, color="blue", alpha=0.05)
    ax.text(wmin + 5, 0.98, "BG40 (approx.)", color="blue", fontsize=14, va="top",
            transform=ax.get_xaxis_transform())
    ax.set_xlim(wmin, wmax)
    ax.set_xlabel("Wavelength [nm]", fontsize=16)
    ax.set_ylabel(r"$F_\lambda / F_{550}$", fontsize=16)
    ax.grid(alpha=0.3)
    fig.colorbar(ScalarMappable(norm=BV_NORM, cmap=BV_CMAP), ax=ax, label="B - V", pad=0.12)
    ax.set_title((f"Spectra from targets with more than {nobs_min} exposures" if nobs_min else ""),
                 fontsize=14)

    for label, wavelength in balmer_lines.items():
        if wmin <= wavelength <= wmax:
            ax.axvline(wavelength, color="black", ls=":", lw=1.2, alpha=0.8)
            ax.text(
                wavelength, 0.02, label,
                transform=ax.get_xaxis_transform(),
                ha="center", va="bottom",
                fontsize=10, color="black",
                rotation=0
            )
    fig.tight_layout()
    return fig


def plot_airmass_strategy(df):
    """Airmass coverage: polar standard vs other targets, and per night."""
    d = df.dropna(subset=["airmass"])
    is_polar = d["target"] == POLAR
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5),
                                   gridspec_kw={"width_ratios": [1, 1.3]})
    bins = np.linspace(1.0, 2.5, 61)
    ax1.hist([d.loc[~is_polar, "airmass"], d.loc[is_polar, "airmass"]], bins=bins,
             stacked=True, color=["0.6", "darkorange"],
             label=["other targets", POLAR])
    ax1.set_yscale("log")
    ax1.set_xlabel("Airmass")
    ax1.set_ylabel("Number of exposures")
    ax1.legend()

    # Airmass lever arm (max - min) available within each night
    g = d.assign(polar=is_polar).groupby("night")
    lever = g["airmass"].max() - g["airmass"].min()
    has_polar = g["polar"].any()
    bins = np.linspace(0, max(1.5, lever.max()), 31)
    ax2.hist([lever[~has_polar], lever[has_polar]], bins=bins, stacked=True,
             color=["0.6", "darkorange"],
             label=[f"nights without {POLAR}", f"nights with {POLAR}"])
    ax2.set_xlabel("Airmass range covered in a night")
    ax2.set_ylabel("Number of nights")
    ax2.legend()
    fig.tight_layout()
    return fig

def plot_airmass_strategy_oneplot(df):
    """Airmass coverage: polar standard vs other targets, and per night."""
    d = df.dropna(subset=["airmass"])
    is_polar = d["target"] == POLAR
    fig, ax = plt.subplots(1, 1, figsize=(5, 4))
    bins = np.linspace(1.0, 2.5, 61)
    ax.hist([d.loc[~is_polar, "airmass"], d.loc[is_polar, "airmass"]], bins=bins,
             stacked=True, color=["0.6", "darkorange"],
             label=["other targets", POLAR])
    ax.set_yscale("log")
    ax.set_xlabel("Airmass")
    ax.set_ylabel("Number of exposures")
    ax.legend(fontsize=10)
    return fig



def nightly_summary(df):
    """Key numbers to quote in the paper."""
    g = df.groupby("night")
    polar_nights = g["target"].apply(lambda s: (s == POLAR).any())
    all_filters = g["filt"].nunique() == len(FILTERS)
    return pd.Series({
        "nights": g.ngroups,
        "exposures": len(df),
        "distinct targets": df["target"].nunique(),
        "median targets per night": g["target"].nunique().median(),
        "median exposures per night": g.size().median(),
        f"fraction of nights with {POLAR}": polar_nights.mean(),
        "fraction of nights with all 3 filters": all_filters.mean(),
    })


def build_target_table(df, cat):
    """One row per target: catalog information and observation statistics.

    ra, dec are in degrees (ICRS), plx in mas. Colours are observed values and
    MV has no extinction correction. n_total = n_empty + n_BG40 + n_OG550.
    Targets are sorted from the most to the least observed.
    """
    counts = counts_table(df)
    counts.columns = [f"n_{f}" for f in counts.columns]
    counts.insert(0, "n_total", counts.sum(axis=1))

    info = cat.reindex(counts.index)
    info["UB"] = info["U"] - info["B"]
    info["VR"] = info["V"] - info["R"]
    info["VJ"] = info["V"] - info["J"]
    info["GJ"] = info["G"] - info["J"]
    columns = ["main_id", "ra", "dec", "sp_type", "otype", "plx",
               "U", "B", "V", "R", "G", "J", "UB", "BV", "VR", "VJ", "GJ", "MV"]

    stats = df.groupby("target").agg(
        n_nights=("night", "nunique"),
        first_date=("date", "min"),
        last_date=("date", "max"),
        airmass_min=("airmass", "min"),
        airmass_median=("airmass", "median"),
        airmass_max=("airmass", "max"),
    )
    table = info[columns].join(counts).join(stats)
    table.index.name = "target"
    return table
