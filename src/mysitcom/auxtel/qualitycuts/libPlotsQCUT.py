"""Plot functions for QCUT functions."""

# install with "pip install --user -e . "


import math
from pprint import pprint

import matplotlib.colors as mcolors
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.dates import DateFormatter
from pandas.api.types import is_datetime64_any_dtype

FILTER_COLORS = {
    "empty": "gray",
    "BG40_65mm_1": "blue",
    "OG550_65mm_1": "red",
}

DEFAULT_FILTER_COLOR = "purple"
DEFAULT_TARGET_COLOR ="lightgrey"

def get_filter_color(filter_name):
    return FILTER_COLORS.get(filter_name, DEFAULT_FILTER_COLOR)

#------------------------------------------------------
# Functions called from QCUT01_ExploreHoloQuality.ipynb
#-------------------------------------------------------
def scatter_datetime(
    df,
    x,
    y,
    hue=None,
    palette=None,
    title=None,
    titrex=None,
    titrey=None,
    ax=None,
    figsize=(20, 8),

    # visibilité / esthétique
    s=80,
    alpha=0.5,
    edgecolor="black",
    linewidth=0.3,

    # gestion superposition
    jitter_y=0.0,
    jitter_x=0.0,
    dodge=False,

    # datetime
    date_format="%Y-%m-%d",
    major_locator="auto",

    # légende
    legend=True,
    legend_kwargs=None,
):
    """
    Scatterplot seaborn optimisé pour axes datetime et forte superposition.

    Parameters
    ----------
    jitter_x, jitter_y : float
        Amplitude du bruit ajouté aux coordonnées (en unités des axes).
        Très utile si y est discret (seq_num, index, etc.).
    dodge : bool
        Décalage horizontal par catégorie de hue (manuel).
    """

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    data = df.copy()

    #---------------------
    # Custom color palette
    #----------------------
    palette = {
        f: FILTER_COLORS.get(f, DEFAULT_FILTER_COLOR)
        for f in data["FILTER"].unique()
    }

    # ----------------------------
    # JITTER (anti-superposition)
    # ----------------------------
    if jitter_y > 0:
        data[y] = data[y] + np.random.uniform(-jitter_y, jitter_y, size=len(data))

    if jitter_x > 0:
        data[x] = data[x] + np.random.uniform(
            -jitter_x, jitter_x, size=len(data)
        )

    # ----------------------------
    # DODGE par hue (si discret)
    # ----------------------------
    if dodge and hue is not None:
        categories = data[hue].unique()
        offsets = np.linspace(-0.15, 0.15, len(categories))
        offset_map = dict(zip(categories, offsets))
        data["_x_dodge"] = data[x] + data[hue].map(offset_map)
        x_plot = "_x_dodge"
    else:
        x_plot = x





    # ----------------------------
    # SCATTER
    # ----------------------------
    sns.scatterplot(
        data=data,
        x=x_plot,
        y=y,
        hue=hue,
        palette=palette,
        s=s,
        alpha=alpha,
        edgecolor=edgecolor,
        linewidth=linewidth,
        ax=ax,
    )

    # ----------------------------
    # FORMAT DATETIME (robuste)
    # ----------------------------
    if is_datetime64_any_dtype(data[x]):
        # Matplotlib n'aime pas les tz-aware
        try:
            data[x] = data[x].dt.tz_convert(None)
        except TypeError:
            pass

        if major_locator == "auto":
            locator = mdates.AutoDateLocator()
        elif major_locator == "day":
            locator = mdates.DayLocator()
        elif major_locator == "month":
            locator = mdates.MonthLocator()
        else:
            locator = mdates.AutoDateLocator()

        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.DateFormatter(date_format))




    # ----------------------------
    # LABELS
    # ----------------------------
    if title:
        ax.set_title(title)
    if titrex:
        ax.set_xlabel(titrex)
    if titrey:
        ax.set_ylabel(titrey)

    ax.tick_params(axis="x", rotation=45)

    # ----------------------------
    # LEGEND
    # ----------------------------
    if legend:
        if legend_kwargs is None:
            legend_kwargs = dict(
                bbox_to_anchor=(1.02, 1),
                loc="upper left",
                borderaxespad=0,
                frameon=True,
            )
        ax.legend(**legend_kwargs)
    else:
        if ax.get_legend() is not None:
            ax.get_legend().remove()

    ax.grid(True, alpha=0.2)
    plt.tight_layout()

    return ax
#-------------------

#-------------------
def strip_datetime(
    df,
    x,
    y,
    hue=None,
    palette=None,
    title=None,
    titrex=None,
    titrey=None,
    ax=None,
    figsize=(20, 8),

    # esthétique points
    size=8,
    alpha=1.0,
    edgecolor="black",
    linewidth=0.1,

    # jitter
    jitter=True,

    # datetime
    date_format="%Y-%m-%d",
    major_locator="auto",

    # légende
    legend=True,
    legend_kwargs=None,
):
    """
    Stripplot seaborn avec abscisse datetime (robuste UTC) et jitter.
    """

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    data = df.copy()

    #---------------------
    # Custom color palette
    #----------------------
    palette = {
        f: FILTER_COLORS.get(f, DEFAULT_FILTER_COLOR)
        for f in data["FILTER"].unique()
    }

    # ----------------------------
    # Gestion datetime (robuste)
    # ----------------------------
    if is_datetime64_any_dtype(data[x]):
        try:
            data[x] = data[x].dt.tz_convert(None)
        except TypeError:
            pass

    # ----------------------------
    # STRIPPLOT
    # ----------------------------
    sns.stripplot(
        data=data,
        x=x,
        y=y,
        hue=hue,
        palette=palette,
        size=size,
        jitter=jitter,
        alpha=alpha,
        edgecolor=edgecolor,
        linewidth=linewidth,
        ax=ax,
    )

    # ----------------------------
    # FORMAT AXE TEMPS
    # ----------------------------
    if is_datetime64_any_dtype(data[x]):
        if major_locator == "auto":
            locator = mdates.AutoDateLocator()
        elif major_locator == "day":
            locator = mdates.DayLocator()
        elif major_locator == "month":
            locator = mdates.MonthLocator()
        else:
            locator = mdates.AutoDateLocator()

        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.DateFormatter(date_format))

    # ----------------------------
    # LABELS
    # ----------------------------
    if title:
        ax.set_title(title)
    if titrex:
        ax.set_xlabel(titrex)
    if titrey:
        ax.set_ylabel(titrey)

    ax.tick_params(axis="x", rotation=45)

    # ----------------------------
    # LÉGENDE
    # ----------------------------
    if legend:
        if legend_kwargs is None:
            legend_kwargs = dict(
                bbox_to_anchor=(1.02, 1),
                loc="upper left",
                frameon=True,
            )
        ax.legend(**legend_kwargs)
    else:
        if ax.get_legend() is not None:
            ax.get_legend().remove()

    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    return ax

#--------------



#-------------

def bar_counts_by_night(
    df,
    night_col,
    filter_col,
    ax=None,
    figsize=(18, 6),

    # mode barres
    stacked=False,
    normalize=False,

    # labels
    title=None,
    xlabel=None,
    ylabel="Nombre d'entrées",

    # esthétique
    colormap=None,
    bar_width=0.8,
    rotation=45,

    # ordre explicite
    night_order=None,
    filter_order=None,

    # légende
    legend=True,
    legend_kwargs=None,
):
    """
    Bar plot du nombre d'entrées par nuit et par catégorie (filter).

    Parameters
    ----------
    stacked : bool
        Barres empilées ou côte-à-côte.
    normalize : bool
        Normalise par nuit (fractions).
    """

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    data = df.copy()

    # ----------------------------
    # Ordre des catégories
    # ----------------------------
    if night_order is not None:
        data[night_col] = pd.Categorical(
            data[night_col], categories=night_order, ordered=True
        )

    if filter_order is not None:
        data[filter_col] = pd.Categorical(
            data[filter_col], categories=filter_order, ordered=True
        )

    # ----------------------------
    # Agrégation
    # ----------------------------
    counts = (
        data.groupby([night_col, filter_col])
        .size()
        .unstack(fill_value=0)
        .sort_index()
    )

    if normalize:
        counts = counts.div(counts.sum(axis=1), axis=0)


    colors = [get_filter_color(f) for f in counts.columns]

    # ----------------------------
    # PLOT
    # ----------------------------
    counts.plot(
        kind="bar",
        stacked=stacked,
        width=bar_width,
        #colormap=colormap,
        color=colors,
        ax=ax,
    )

    # ----------------------------
    # LABELS
    # ----------------------------
    if title:
        ax.set_title(title)
    ax.set_xlabel(xlabel if xlabel else night_col)
    ax.set_ylabel(ylabel)

    ax.tick_params(axis="x", rotation=rotation)

    # ----------------------------
    # LÉGENDE
    # ----------------------------
    if legend:
        if legend_kwargs is None:
            legend_kwargs = dict(
                title=filter_col,
                bbox_to_anchor=(1.02, 1),
                loc="upper left",
                frameon=True,
            )
        ax.legend(**legend_kwargs)
    else:
        ax.get_legend().remove()

    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    return ax


#----------------

#----------------
def plot_dccd_chi2_vs_time(
    df,
    time_col,
    filter_col,
    dccd_col,
    chi2_col,

    # seuils / bornes
    dccd_min_fig=None,
    dccd_max_fig=None,
    dccd_min_cut=None,
    dccd_max_cut=None,
    chi2_cut=None,

    # affichage
    cmap="Set1",
    marker="+",
    lw=5,
    alpha=0.5,

    # datetime
    date_format="%y-%m-%d",

    # titres
    title_dccd="DCCD vs time",
    title_chi2="CHI2_FIT vs time",
    suptitle=None,

    # axes externes
    axs=None,
    figsize=(18, 12),
):
    """
    Trace D_CCD et CHI2_FIT vs temps sur deux panneaux verticaux.

    Parameters
    ----------
    axs : tuple(matplotlib.axes.Axes), optional
        (ax1, ax2) créés à l'extérieur. Si None, la figure est créée ici.
    """

    data = df.copy()


    # ----------------------------
    # Gestion datetime (robuste)
    # ----------------------------
    if is_datetime64_any_dtype(data[time_col]):
        try:
            data[time_col] = data[time_col].dt.tz_convert(None)
        except TypeError:
            pass

    # Codage numérique des filtres (palette discrète stable)
    filter_cat = data[filter_col].astype("category")
    filter_codes = filter_cat.cat.codes
    filter_labels = filter_cat.cat.categories

    date_form = DateFormatter(date_format)

    # ----------------------------
    # Axes
    # ----------------------------
    if axs is None:
        fig, axs = plt.subplots(2, 1, figsize=figsize, sharex=True)
    else:
        fig = axs[0].figure

    ax1, ax2 = axs

    # ============================
    # Panneau 1 : DCCD
    # ============================
    #sc1 = ax1.scatter(
    #    data[time_col],
    #    data[dccd_col],
    #    c=filter_codes,
    #    cmap=cmap,
    #    marker=marker,
    #    lw=lw,
    #    alpha=alpha,
    #)

    for f in data[filter_col].unique():
        sub = data[data[filter_col] == f]
        sc1= ax1.scatter(
            sub[time_col],
            sub[dccd_col],
            color=get_filter_color(f),  # <- couleur fixe
            marker=marker,
            lw=lw,
            alpha=alpha,
            label=f  # pour la légende
        )
    ax1.legend(title=filter_col, ncol=len(data[filter_col].unique()))


    if dccd_min_fig is not None and dccd_max_fig is not None:
        ax1.set_ylim(dccd_min_fig, dccd_max_fig)

    if dccd_min_cut is not None:
        ax1.axhline(dccd_min_cut, ls="-.", c="k")
    if dccd_max_cut is not None:
        ax1.axhline(dccd_max_cut, ls="-.", c="k")

    #handles, _ = sc1.legend_elements(prop="colors", alpha=alpha)
    #ax1.legend(
    #    handles,
    #    filter_labels,
    #    title=filter_col,
    #    ncols=len(filter_labels),
    #)

    ax1.set_ylabel("D_CCD [mm]")
    ax1.set_title(title_dccd)
    ax1.grid(True, alpha=0.3)


    # ----------------------------
    # Ticks on all sides
    # ----------------------------
    ax1.minorticks_on()

    ax1.tick_params(
        axis="x",
        which="both",
        top=True,        # show ticks on top
        bottom=True,     # keep bottom ticks
    )
    ax1.tick_params(
        axis="y",
        which="both",
        left=True,       # show ticks on left
        right=True,     # optional: set True if you want right ticks too
    )

    # ============================
    # Panneau 2 : CHI2
    # ============================
    #sc2 = ax2.scatter(
    #    data[time_col],
    #    data[chi2_col],
    #    c=filter_codes,
    #    cmap=cmap,
    #    marker=marker,
    #    lw=lw,
    #    alpha=alpha,
    #)

    for f in data[filter_col].unique():
        sub = data[data[filter_col] == f]
        sc2= ax2.scatter(
            sub[time_col],
            sub[chi2_col],
            color=get_filter_color(f),
            marker=marker,
            lw=lw,
            alpha=alpha,
            label=f
        )

    ax2.legend(title=filter_col, ncol=len(data[filter_col].unique()))

    ax2.set_yscale("log")

    if chi2_cut is not None:
        ax2.axhline(chi2_cut, ls="-.", c="k")

    #handles, _ = sc2.legend_elements(prop="colors", alpha=alpha)
    #ax2.legend(
    #    handles,
    #    filter_labels,
    #    title=filter_col,
    #    ncols=len(filter_labels),
    #)

    ax2.set_ylabel("CHI2_FIT")
    ax2.set_xlabel("time")
    ax2.set_title(title_chi2)
    ax2.grid(True, alpha=0.3)


    # ----------------------------
    # Ticks on all sides
    # ----------------------------
    ax2.minorticks_on()

    ax2.tick_params(
        axis="x",
        which="both",
        top=True,        # show ticks on top
        bottom=True,     # keep bottom ticks
    )
    ax2.tick_params(
        axis="y",
        which="both",
        left=True,       # show ticks on left
        right=True,     # optional: set True if you want right ticks too
    )

    # ----------------------------
    # Axe temps commun
    # ----------------------------
    ax2.xaxis.set_major_formatter(date_form)
    plt.setp(ax2.get_xticklabels(), rotation=45, ha="right")

    # ----------------------------
    # Titre global
    # ----------------------------
    if suptitle:
        fig.suptitle(suptitle)

    if axs is None:
        fig.tight_layout()

    return fig, axs

#--------------------


#---------------------

def plot_dccd_chi2_vs_time_by_filter(
    df,
    time_col,
    filter_col,
    dccd_col,
    chi2_col,

    dccd_min_fig=None,
    dccd_max_fig=None,
    dccd_min_cut=None,
    dccd_max_cut=None,
    chi2_cut=None,

    marker="+",
    lw=5,
    alpha=0.3,

    date_format="%y-%m-%d",
    suptitle=None,
):
    """
    Génère une figure multi-lignes (une par FILTER),
    chaque ligne contenant :
      - DCCD vs time
      - CHI2 vs time
    """



    filters = df[filter_col].unique()
    n = len(filters)

    fig, axs = plt.subplots(n, 2, figsize=(18, 6 * n), sharex=False)

    if n == 1:
        axs = [axs]

    date_form = DateFormatter(date_format)

    for i, f in enumerate(filters):
        subdf = df[df[filter_col] == f]
        ax1, ax2 = axs[i]

        # --- DCCD ---
        ax1.scatter(
            subdf[time_col],
            subdf[dccd_col],
            color=get_filter_color(f),
            marker=marker,
            lw=lw,
            alpha=alpha,
        )

        if dccd_min_fig is not None and dccd_max_fig is not None:
            ax1.set_ylim(dccd_min_fig, dccd_max_fig)
        if dccd_min_cut is not None:
            ax1.axhline(dccd_min_cut, ls="-.", c="k")
        if dccd_max_cut is not None:
            ax1.axhline(dccd_max_cut, ls="-.", c="k")

        ax1.set_title(f"{f} – DCCD vs time")
        ax1.set_ylabel("D_CCD [mm]")
        ax1.set_xlabel("time")
        ax1.xaxis.set_major_formatter(date_form)
        ax1.grid(True, alpha=0.3)
        plt.setp(ax1.get_xticklabels(), rotation=45, ha="right")

        # ----------------------------
        # Ticks on all sides
        # ----------------------------
        ax1.minorticks_on()

        ax1.tick_params(
            axis="x",
            which="both",
            top=True,        # show ticks on top
            bottom=True,     # keep bottom ticks
        )
        ax1.tick_params(
            axis="y",
            which="both",
            left=True,       # show ticks on left
            right=True,     # optional: set True if you want right ticks too
        )
        # --- CHI2 ---
        ax2.scatter(
            subdf[time_col],
            subdf[chi2_col],
            color=get_filter_color(f),
            marker=marker,
            lw=lw,
            alpha=alpha,
        )

        ax2.set_yscale("log")
        if chi2_cut is not None:
            ax2.axhline(chi2_cut, ls="-.", c="k")

        ax2.set_title(f"{f} – CHI2_FIT")
        ax2.set_ylabel("CHI2_FIT")
        ax2.set_xlabel("time")
        ax2.xaxis.set_major_formatter(date_form)
        ax2.grid(True, alpha=0.3)
        plt.setp(ax2.get_xticklabels(), rotation=45, ha="right")

        # ----------------------------
        # Ticks on all sides
        # ----------------------------
        ax2.minorticks_on()

        ax2.tick_params(
            axis="x",
            which="both",
            top=True,        # show ticks on top
            bottom=True,     # keep bottom ticks
        )
        ax2.tick_params(
            axis="y",
            which="both",
            left=True,       # show ticks on left
            right=True,     # optional: set True if you want right ticks too
        )

    if suptitle:
        fig.suptitle(suptitle)

    fig.tight_layout()
    return fig, axs


#----------------------

#----------------------

def stripplot_target_vs_time(
    df,
    time_col="Time",
    target_col="TARGET",
    seq_col="seq_num",
    ax=None,
    tag="",
    size=10,
    alpha=1.0,
    edgecolor="black",
    linewidth=0.1,
    jitter=True,
    palette=None
):
    """
    Stripplot de TARGET vs Time avec couleurs distinctes par TARGET.
    Peut recevoir un axe externe ax.
    """

    data = df.copy()
    data["TARGET_seq"] = data[target_col].astype(str) + "_" + data[seq_col].astype(str)

    # Création dynamique de la palette si non fournie
    targets = data[target_col].unique()
    n_targets = len(targets)

    if palette is None:
        # Générer n couleurs distinctes
        cmap = plt.get_cmap("tab20")  # tab20 contient 20 couleurs
        if n_targets > 20:
            cmap = plt.get_cmap("hsv")  # HSV permet de générer n couleurs très distinctes
        palette = {t: mcolors.to_hex(cmap(i / n_targets)) for i, t in enumerate(targets)}

    # Création de la figure si ax non fourni
    if ax is None:
        fig, ax = plt.subplots(figsize=(20, 12))
    else:
        fig = ax.figure

    sns.stripplot(
        data=data,
        x=time_col,
        y=target_col,
        hue=target_col,
        palette=palette,
        size=size,
        jitter=jitter,
        alpha=alpha,
        edgecolor=edgecolor,
        linewidth=linewidth,
        ax=ax
    )

    ax.set_title(f"Auxtel Holo observations wrt date and target {tag}")
    ax.set_xlabel("Time")
    ax.set_ylabel("Target")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    ax.grid(True)
    ax.legend(title="Target", bbox_to_anchor=(1.01, 1), loc="upper left", ncol=1)


    # ----------------------------
    # Ticks on all sides
    # ----------------------------
    ax.minorticks_on()

    ax.tick_params(
        axis="x",
        which="both",
        top=True,        # show ticks on top
        bottom=True,     # keep bottom ticks
    )
    ax.tick_params(
        axis="y",
        which="both",
        left=True,       # show ticks on left
        right=True,     # optional: set True if you want right ticks too
    )

    fig.tight_layout()
    return fig, ax


#------------------------------------------

#-------------------------------------------

def plot_dccd_chi2_vs_time_by_target_filter(
    df,
    filter_col="FILTER",
    filter_select=None,
    time_col="Time",
    target_col="TARGET",
    dccd_col="D_CCD [mm]",
    chi2_col="CHI2_FIT",

    # bornes / seuils
    dccd_min_fig=None,
    dccd_max_fig=None,
    dccd_min_cut=None,
    dccd_max_cut=None,
    chi2_min_fig=None,
    chi2_max_fig=None,
    chi2_cut=None,


    # style
    marker="+",
    lw=5,
    alpha=0.5,
    date_format="%y-%m-%d",
    suptitle=None,

    # affichage
    per_target=False,  # si True, une paire de plot par TARGET
    force_global_time_xlim=True,
    axs=None,
    figsize=(18, 8),
    tag=None,
):
    """
    Plot DCCD vs time et CHI2 vs time pour un filtre donné, avec couleur par TARGET.
    - per_target=False: toutes les TARGET sur une seule paire de plots
    - per_target=True: une paire de plots par TARGET (axes empilés verticalement)
    """

    data = df.copy()

    # ----------------------------
    # Filtrer le dataframe si filter_select fourni
    # ----------------------------
    if filter_select is not None:
        data = data[data[filter_col] == filter_select]


    # ----------------------------
    # Range temporel global (pour xlim)
    # ----------------------------
    time_min = data[time_col].min()
    time_max = data[time_col].max()

    targets = data[target_col].unique()
    n_targets = len(targets)

    # ----------------------------
    # Palette dynamique TARGET
    # ----------------------------
    if n_targets <= 20:
        cmap = plt.get_cmap("tab20")
    else:
        cmap = plt.get_cmap("hsv")
    target_palette = {t: mcolors.to_hex(cmap(i / n_targets)) for i, t in enumerate(targets)}

    date_form = DateFormatter(date_format)

    # ----------------------------
    # Cas per_target = False (tout sur une paire de plots)
    # ----------------------------
    if not per_target:
        if axs is None:
            fig, axs = plt.subplots(1, 2, figsize=(figsize[0], figsize[1]),constrained_layout=True)
        else:
            fig = axs[0].figure
        ax_dccd, ax_chi2 = axs

        # DCCD vs Time
        for t in targets:
            sub = data[data[target_col] == t]
            ax_dccd.scatter(
                sub[time_col],
                sub[dccd_col],
                color=target_palette[t],
                marker=marker,
                lw=lw,
                alpha=alpha,
                label=t
            )

        if dccd_min_cut is not None:
            ax_dccd.axhline(dccd_min_cut, ls="-.", c="k")
        if dccd_max_cut is not None:
            ax_dccd.axhline(dccd_max_cut, ls="-.", c="k")


        ylim_min = dccd_min_fig if dccd_min_fig is not None else dccd_min_cut
        ylim_max = dccd_max_fig if dccd_max_fig is not None else dccd_max_cut
        if ylim_min is not None and ylim_max is not None:
            ax_dccd.set_ylim(ylim_min, ylim_max)


        ax_dccd.set_ylabel("D_CCD [mm]")
        ax_dccd.set_xlabel("Time")
        ax_dccd.set_title(f"DCCD vs Time – Filter: {filter_select}")
        ax_dccd.xaxis.set_major_formatter(date_form)
        ax_dccd.grid(True, alpha=0.3)
        plt.setp(ax_dccd.get_xticklabels(), rotation=45, ha="right")

        # ----------------------------
        # Ticks on all sides
        # ----------------------------
        ax_dccd.minorticks_on()

        ax_dccd.tick_params(
            axis="x",
            which="both",
            top=True,        # show ticks on top
            bottom=True,     # keep bottom ticks
        )
        ax_dccd.tick_params(
            axis="y",
            which="both",
            left=True,       # show ticks on left
            right=True,     # optional: set True if you want right ticks too
        )

        # CHI2 vs Time
        for t in targets:
            sub = data[data[target_col] == t]
            ax_chi2.scatter(
                sub[time_col],
                sub[chi2_col],
                color=target_palette[t],
                marker=marker,
                lw=lw,
                alpha=alpha,
                label=t
            )
        ax_chi2.set_yscale("log")
        if chi2_cut is not None:
            ax_chi2.axhline(chi2_cut, ls="-.", c="k")


        ylim_min = chi2_min_fig if chi2_min_fig is not None else 1.
        ylim_max = chi2_max_fig if chi2_max_fig is not None else chi2_cut
        if ylim_min is not None and ylim_max is not None:
            ax_chi2.set_ylim(ylim_min, ylim_max)


        ax_chi2.set_ylabel("CHI2_FIT")
        ax_chi2.set_xlabel("Time")
        ax_chi2.set_title(f"CHI2 vs Time – Filter: {filter_select}")
        ax_chi2.xaxis.set_major_formatter(date_form)
        ax_chi2.grid(True, alpha=0.3)
        plt.setp(ax_chi2.get_xticklabels(), rotation=45, ha="right")

        # ----------------------------
        # Ticks on all sides
        # ----------------------------
        ax_chi2.minorticks_on()

        ax_chi2.tick_params(
            axis="x",
            which="both",
            top=True,        # show ticks on top
            bottom=True,     # keep bottom ticks
        )
        ax_chi2.tick_params(
            axis="y",
            which="both",
            left=True,       # show ticks on left
            right=True,     # optional: set True if you want right ticks too
        )
        # légende unique à gauche
        handles = [plt.Line2D([0], [0], marker=marker, color=target_palette[t], linestyle="", markersize=8) for t in targets]
        fig.legend(handles, targets, title="TARGET", loc="center left", bbox_to_anchor=(1.01, 0.55), ncol=2)

        if suptitle:
            if tag is not None:
                suptitle += " "
                suptitle += tag
            fig.suptitle(suptitle,fontsize=16)
        #fig.tight_layout(rect=[0.05, 0, 1, 1])  # espace pour légende

    # ----------------------------
    # Cas per_target = True (une paire de plot par TARGET)
    # ----------------------------
    else:
        n_panels = n_targets
        if axs is None:
            fig, axs = plt.subplots(n_panels, 2, figsize=(figsize[0], figsize[1]*n_panels),constrained_layout=True)
            if n_panels == 1:
                axs = [axs]
        else:
            fig = axs[0].figure

        for i, t in enumerate(targets):
            ax_dccd, ax_chi2 = axs[i]

            sub = data[data[target_col] == t]

            # DCCD
            ax_dccd.scatter(
                sub[time_col],
                sub[dccd_col],
                color=target_palette[t],
                marker=marker,
                lw=lw,
                alpha=alpha,
                label=t
            )
            if force_global_time_xlim:
                ax_dccd.set_xlim(time_min, time_max)
            if dccd_min_fig is not None and dccd_max_fig is not None:
                ax_dccd.set_ylim(dccd_min_fig, dccd_max_fig)
            if dccd_min_cut is not None:
                ax_dccd.axhline(dccd_min_cut, ls="-.", c="k")
            if dccd_max_cut is not None:
                ax_dccd.axhline(dccd_max_cut, ls="-.", c="k")



            ax_dccd.set_ylabel("D_CCD [mm]")
            ax_dccd.set_xlabel("Time")
            ax_dccd.set_title(f"{t} – DCCD vs Time – Filter: {filter_select}")
            ax_dccd.xaxis.set_major_formatter(date_form)
            ax_dccd.grid(True, alpha=0.3)
            plt.setp(ax_dccd.get_xticklabels(), rotation=45, ha="right")

            # ----------------------------
            # Ticks on all sides
            # ----------------------------
            ax_dccd.minorticks_on()

            ax_dccd.tick_params(
                axis="x",
                which="both",
                top=True,        # show ticks on top
                bottom=True,     # keep bottom ticks
            )
            ax_dccd.tick_params(
                axis="y",
                which="both",
                left=True,       # show ticks on left
                right=True,     # optional: set True if you want right ticks too
            )

            # CHI2
            ax_chi2.scatter(
                sub[time_col],
                sub[chi2_col],
                color=target_palette[t],
                marker=marker,
                lw=lw,
                alpha=alpha,
                label=t
            )



            ax_chi2.set_yscale("log")
            if chi2_cut is not None:
                ax_chi2.axhline(chi2_cut, ls="-.", c="k")

            if chi2_min_fig is not None and chi2_max_fig is not None:
                ax_chi2.set_ylim(chi2_min_fig, chi2_max_fig)


            if force_global_time_xlim:
                ax_chi2.set_xlim(time_min, time_max)

            ax_chi2.set_ylabel("CHI2_FIT")
            ax_chi2.set_xlabel("Time")
            ax_chi2.set_title(f"{t} – CHI2 vs Time – Filter: {filter_select}")
            ax_chi2.xaxis.set_major_formatter(date_form)
            ax_chi2.grid(True, alpha=0.3)
            plt.setp(ax_chi2.get_xticklabels(), rotation=45, ha="right")

            # ----------------------------
            # Ticks on all sides
            # ----------------------------
            ax_chi2.minorticks_on()

            ax_chi2.tick_params(
                axis="x",
                which="both",
                top=True,        # show ticks on top
                bottom=True,     # keep bottom ticks
            )
            ax_chi2.tick_params(
                axis="y",
                which="both",
                left=True,       # show ticks on left
                right=True,     # optional: set True if you want right ticks too
            )
    if suptitle:
            fig.suptitle(suptitle,fontsize=16)
        #fig.tight_layout()


    # pour avoir les legendes
    # supprimer les légendes locales
    #for ax in axs.flat():
    #    leg = ax.get_legend()
    #    if leg is not None:
    #        leg.remove()

    # légende globale
    #handles, labels = axs[0].get_legend_handles_labels()

    #fig.legend(
    #    handles,
    #    labels,
    #    loc="center left",
    #    bbox_to_anchor=(1.01, 0.55),
    #    title="Target"
    #)

    return fig, axs


#------------------------------------------
#
#------------------------------------------
def plot_dccd_chi2_histo_by_target_filter(
    df,
    filter_col="FILTER",
    filter_select=None,
    target_col="TARGET",
    dccd_col="D_CCD [mm]",
    chi2_col="CHI2_FIT",

    # bornes / seuils
    dccd_min_fig=None,
    dccd_max_fig=None,
    dccd_min_cut=None,
    dccd_max_cut=None,
    chi2_min_fig=None,
    chi2_max_fig=None,
    chi2_cut=None,

    # histogramme
    bins_dccd=100,
    bins_chi2=100,
    density=False,

    # style
    lw=4,

    suptitle=None,

    # affichage
    per_target=False,
    axs=None,
    figsize=(18, 8),
    tag=None,


):
    """
    Histogrammes DCCD et CHI2 pour un filtre donné.
    - per_target=False : tous les TARGET superposés sur une paire de plots
    - per_target=True  : une paire de plots par TARGET
    """

    data = df.copy()

    # ----------------------------
    # Filtrage par filtre
    # ----------------------------
    if filter_select is not None:
        data = data[data[filter_col] == filter_select]

    targets = np.sort(data[target_col].unique())
    n_targets = len(targets)



    # ----------------------------
    # Palette dynamique TARGET
    # ----------------------------
    if n_targets <= 20:
        cmap = plt.get_cmap("tab20")
    else:
        cmap = plt.get_cmap("hsv")
    target_palette = {t: mcolors.to_hex(cmap(i / n_targets)) for i, t in enumerate(targets)}


    # ----------------------------
    # Définition des bins communs
    # ----------------------------
    dccd_vals = data[dccd_col].dropna()
    chi2_vals = data[chi2_col].dropna()

    dccd_bins = np.linspace(
        dccd_vals.min() if dccd_min_fig is None else dccd_min_fig,
        dccd_vals.max() if dccd_max_fig is None else dccd_max_fig,
        bins_dccd,
    )

    chi2_bins = np.logspace(
        np.log10(chi2_vals[chi2_vals > 0].min()),
        np.log10(chi2_vals.max()),
        bins_chi2,
    )

    # ============================================================
    # Cas per_target = False
    # ============================================================
    if not per_target:
        if axs is None:
            fig, axs = plt.subplots(1, 2, figsize=figsize, constrained_layout=True)
        else:
            fig = axs[0].figure

        ax_dccd, ax_chi2 = axs

        # --- DCCD histogrammes
        for t in targets:
            sub = data[data[target_col] == t]
            ax_dccd.hist(
                sub[dccd_col].dropna(),
                bins=dccd_bins,
                histtype="step",
                lw=lw,
                density=density,
                color=target_palette[t],
                label=t,
            )

        if dccd_min_cut is not None:
            ax_dccd.axvline(dccd_min_cut, ls="-.", c="k")
        if dccd_max_cut is not None:
            ax_dccd.axvline(dccd_max_cut, ls="-.", c="k")

        if dccd_min_fig is not None and dccd_max_fig is not None:
            ax_dccd.set_xlim(dccd_min_fig, dccd_max_fig)

        ax_dccd.set_xlabel("D_CCD [mm]")
        ax_dccd.set_ylabel("Density" if density else "Counts")
        ax_dccd.set_title(f"DCCD histogram – Filter: {filter_select}")
        ax_dccd.grid(True, alpha=0.3)

        # ----------------------------
        # Ticks on all sides
        # ----------------------------
        ax_chi2.minorticks_on()

        ax_chi2.tick_params(
            axis="x",
            which="both",
            top=True,        # show ticks on top
            bottom=True,     # keep bottom ticks
        )
        ax_chi2.tick_params(
            axis="y",
            which="both",
            left=True,       # show ticks on left
            right=True,     # optional: set True if you want right ticks too
        )
        # --- CHI2 histogrammes
        for t in targets:
            sub = data[data[target_col] == t]
            ax_chi2.hist(
                sub[chi2_col].dropna(),
                bins=chi2_bins,
                histtype="step",
                lw=lw,
                density=density,
                color=target_palette[t],
                label=t,
            )

        ax_chi2.set_xscale("log")

        if chi2_cut is not None:
            ax_chi2.axvline(chi2_cut, ls="-.", c="k")

        if chi2_min_fig is not None and chi2_max_fig is not None:
            ax_chi2.set_xlim(chi2_min_fig, chi2_max_fig)

        ax_chi2.set_xlabel("CHI2_FIT")
        ax_chi2.set_ylabel("Density" if density else "Counts")
        ax_chi2.set_title(f"CHI2 histogram – Filter: {filter_select}")
        ax_chi2.grid(True, alpha=0.3)


        # ----------------------------
        # Ticks on all sides
        # ----------------------------
        ax_chi2.minorticks_on()

        ax_chi2.tick_params(
            axis="x",
            which="both",
            top=True,        # show ticks on top
            bottom=True,     # keep bottom ticks
        )
        ax_chi2.tick_params(
            axis="y",
            which="both",
            left=True,       # show ticks on left
            right=True,     # optional: set True if you want right ticks too
        )
        # --- légende globale
        handles = [
            plt.Line2D([0], [0], color=target_palette[t], lw=lw)
            for t in targets
        ]

        fig.legend(
            handles,
            targets,
            title="TARGET",
            loc="center left",
            bbox_to_anchor=(1.01, 0.55),
            ncol=2,
        )

        if suptitle:
            if tag is not None:
                suptitle = f"{suptitle} {tag}"
            fig.suptitle(suptitle, fontsize=16)

    # ============================================================
    # Cas per_target = True
    # ============================================================
    else:
        n_panels = n_targets

        if axs is None:
            fig, axs = plt.subplots(
                n_panels, 2,
                figsize=(figsize[0], figsize[1] * n_panels),
                constrained_layout=True,
            )
            if n_panels == 1:
                axs = [axs]
        else:
            fig = axs[0].figure

        for i, t in enumerate(targets):
            ax_dccd, ax_chi2 = axs[i]
            sub = data[data[target_col] == t]

            # --- DCCD
            ax_dccd.hist(
                sub[dccd_col].dropna(),
                bins=dccd_bins,
                histtype="step",
                lw=lw,
                density=density,
                color=target_palette[t],
            )

            if dccd_min_cut is not None:
                ax_dccd.axvline(dccd_min_cut, ls="-.", c="k")
            if dccd_max_cut is not None:
                ax_dccd.axvline(dccd_max_cut, ls="-.", c="k")

            if dccd_min_fig is not None and dccd_max_fig is not None:
                ax_dccd.set_xlim(dccd_min_fig, dccd_max_fig)

            ax_dccd.set_title(f"{t} – DCCD – Filter: {filter_select}")
            ax_dccd.set_xlabel("D_CCD [mm]")
            ax_dccd.set_ylabel("Density" if density else "Counts")
            ax_dccd.grid(True, alpha=0.3)

            # ----------------------------
            # Ticks on all sides
            # ----------------------------
            ax_dccd.minorticks_on()

            ax_dccd.tick_params(
                axis="x",
                which="both",
                top=True,        # show ticks on top
                bottom=True,     # keep bottom ticks
            )
            ax_dccd.tick_params(
                axis="y",
                which="both",
                left=True,       # show ticks on left
                right=True,     # optional: set True if you want right ticks too
             )
            ax_dccd.tick_params(
                axis="y",
                which="both",
                left=True,       # show ticks on left
                right=True,     # optional: set True if you want right ticks too
            )
            # --- CHI2
            ax_chi2.hist(
                sub[chi2_col].dropna(),
                bins=chi2_bins,
                histtype="step",
                lw=lw,
                density=density,
                color=target_palette[t],
            )

            ax_chi2.set_xscale("log")

            if chi2_cut is not None:
                ax_chi2.axvline(chi2_cut, ls="-.", c="k")

            if chi2_min_fig is not None and chi2_max_fig is not None:
                ax_chi2.set_xlim(chi2_min_fig, chi2_max_fig)

            ax_chi2.set_title(f"{t} – CHI2 – Filter: {filter_select}")
            ax_chi2.set_xlabel("CHI2_FIT")
            ax_chi2.set_ylabel("Density" if density else "Counts")
            ax_chi2.grid(True, alpha=0.3)

            # ----------------------------
            # Ticks on all sides
            # ----------------------------
            ax_chi2.minorticks_on()

            ax_chi2.tick_params(
                axis="x",
                which="both",
                top=True,        # show ticks on top
                bottom=True,     # keep bottom ticks
            )
            ax_chi2.tick_params(
                axis="y",
                which="both",
                left=True,       # show ticks on left
                right=True,     # optional: set True if you want right ticks too
            )

    if suptitle:
        fig.suptitle(suptitle, fontsize=16)

    return fig, axs


#------------------------------------------
#
#--------------------------------------------------
def plot_dccd_chi2_vs_time_by_target_filter_colorsedtype(
    df,
    filter_col="FILTER",
    filter_select=None,
    time_col="Time",
    target_col="TARGET",
    dccd_col="D_CCD [mm]",
    chi2_col="CHI2_FIT",

    # bornes / seuils
    dccd_min_fig=None,
    dccd_max_fig=None,
    dccd_min_cut=None,
    dccd_max_cut=None,
    chi2_min_fig=None,
    chi2_max_fig=None,
    chi2_cut=None,


    # style
    marker="+",
    lw=5,
    alpha=0.5,
    date_format="%y-%m-%d",
    suptitle=None,

    # affichage
    per_target=False,  # si True, une paire de plot par TARGET
    force_global_time_xlim=True,
    axs=None,
    figsize=(18, 8),
    tag=None,

    # NEW
    target_palette=None,   # dict: TARGET -> color
):
    """
    Plot DCCD vs time et CHI2 vs time pour un filtre donné, avec couleur par TARGET.
    - per_target=False: toutes les TARGET sur une seule paire de plots
    - per_target=True: une paire de plots par TARGET (axes empilés verticalement)
    """


    data = df.copy()



    # ----------------------------
    # Palette TARGET (external)
    # ----------------------------
    targets = data[target_col].unique()

    #if target_palette is None:
    #    raise ValueError(
    #    "target_palette must be provided as a dict: {target: color}"
    #    )
    if target_palette is None:
        target_palette = {}

    missing = set(targets) - set(target_palette.keys())
    if missing:
        #raise ValueError(
        pprint(
            f"Missing colors for targets: {missing}"
        )

    # Ensure every target has a color
    effective_palette = {
        t: target_palette.get(t, DEFAULT_TARGET_COLOR) for t in targets}

    # ----------------------------
    # Filtrer le dataframe si filter_select fourni
    # ----------------------------
    if filter_select is not None:
        data = data[data[filter_col] == filter_select]



    # ----------------------------
    # Range temporel global (pour xlim)
    # ----------------------------
    time_min = data[time_col].min()
    time_max = data[time_col].max()

    targets = data[target_col].unique()
    n_targets = len(targets)

    # ----------------------------
    # Palette dynamique TARGET
    # ----------------------------

    if target_palette is None:
        if n_targets <= 20:
            cmap = plt.get_cmap("tab20")
        else:
            cmap = plt.get_cmap("hsv")

        target_palette = {t: mcolors.to_hex(cmap(i / n_targets)) for i, t in enumerate(targets)}

    date_form = DateFormatter(date_format)

    # ----------------------------
    # Cas per_target = False (tout sur une paire de plots)
    # ----------------------------
    if not per_target:
        if axs is None:
            fig, axs = plt.subplots(1, 2, figsize=(figsize[0], figsize[1]),constrained_layout=True)
        else:
            fig = axs[0].figure
        ax_dccd, ax_chi2 = axs

        # DCCD vs Time
        for t in targets:
            sub = data[data[target_col] == t]
            ax_dccd.scatter(
                sub[time_col],
                sub[dccd_col],
                color=effective_palette[t],
                marker=marker,
                lw=lw,
                alpha=alpha,
                label=t
            )

        if dccd_min_cut is not None:
            ax_dccd.axhline(dccd_min_cut, ls="-.", c="k")
        if dccd_max_cut is not None:
            ax_dccd.axhline(dccd_max_cut, ls="-.", c="k")


        ylim_min = dccd_min_fig if dccd_min_fig is not None else dccd_min_cut
        ylim_max = dccd_max_fig if dccd_max_fig is not None else dccd_max_cut
        if ylim_min is not None and ylim_max is not None:
            ax_dccd.set_ylim(ylim_min, ylim_max)


        ax_dccd.set_ylabel("D_CCD [mm]")
        ax_dccd.set_xlabel("Time")
        ax_dccd.set_title(f"DCCD vs Time – Filter: {filter_select}")
        ax_dccd.xaxis.set_major_formatter(date_form)
        ax_dccd.grid(True, alpha=0.3)
        plt.setp(ax_dccd.get_xticklabels(), rotation=45, ha="right")

        # ----------------------------
        # Ticks on all sides
        # ----------------------------
        ax_dccd.minorticks_on()

        ax_dccd.tick_params(
            axis="x",
            which="both",
            top=True,        # show ticks on top
            bottom=True,     # keep bottom ticks
        )
        ax_dccd.tick_params(
            axis="y",
            which="both",
            left=True,       # show ticks on left
            right=True,     # optional: set True if you want right ticks too
        )
        # CHI2 vs Time
        for t in targets:
            sub = data[data[target_col] == t]
            ax_chi2.scatter(
                sub[time_col],
                sub[chi2_col],
                color=effective_palette[t],
                marker=marker,
                lw=lw,
                alpha=alpha,
                label=t
            )
        ax_chi2.set_yscale("log")
        if chi2_cut is not None:
            ax_chi2.axhline(chi2_cut, ls="-.", c="k")


        ylim_min = chi2_min_fig if chi2_min_fig is not None else 1.
        ylim_max = chi2_max_fig if chi2_max_fig is not None else chi2_cut
        if ylim_min is not None and ylim_max is not None:
            ax_chi2.set_ylim(ylim_min, ylim_max)


        ax_chi2.set_ylabel("CHI2_FIT")
        ax_chi2.set_xlabel("Time")
        ax_chi2.set_title(f"CHI2 vs Time – Filter: {filter_select}")
        ax_chi2.xaxis.set_major_formatter(date_form)
        ax_chi2.grid(True, alpha=0.3)
        plt.setp(ax_chi2.get_xticklabels(), rotation=45, ha="right")

        # ----------------------------
        # Ticks on all sides
        # ----------------------------
        ax_chi2.minorticks_on()

        ax_chi2.tick_params(
            axis="x",
            which="both",
            top=True,        # show ticks on top
            bottom=True,     # keep bottom ticks
        )
        ax_chi2.tick_params(
            axis="y",
            which="both",
            left=True,       # show ticks on left
            right=True,     # optional: set True if you want right ticks too
        )
        # légende unique à gauche
        handles = [plt.Line2D([0], [0], marker=marker, color=effective_palette[t], linestyle="", markersize=8) for t in targets]
        fig.legend(handles, targets, title="TARGET", loc="center left", bbox_to_anchor=(1.01, 0.55), ncol=2)

        if suptitle:
            if tag is not None:
                suptitle += " "
                suptitle += tag
            fig.suptitle(suptitle,fontsize=16)
        #fig.tight_layout(rect=[0.05, 0, 1, 1])  # espace pour légende

    # ----------------------------
    # Cas per_target = True (une paire de plot par TARGET)
    # ----------------------------
    else:
        n_panels = n_targets
        if axs is None:
            fig, axs = plt.subplots(n_panels, 2, figsize=(figsize[0], figsize[1]*n_panels),constrained_layout=True)
            if n_panels == 1:
                axs = [axs]
        else:
            fig = axs[0].figure

        for i, t in enumerate(targets):
            ax_dccd, ax_chi2 = axs[i]

            sub = data[data[target_col] == t]

            # DCCD
            ax_dccd.scatter(
                sub[time_col],
                sub[dccd_col],
                color=effective_palette[t],
                marker=marker,
                lw=lw,
                alpha=alpha,
                label=t
            )

            if force_global_time_xlim:
                ax_dccd.set_xlim(time_min, time_max)

            if dccd_min_fig is not None and dccd_max_fig is not None:
                ax_dccd.set_ylim(dccd_min_fig, dccd_max_fig)
            if dccd_min_cut is not None:
                ax_dccd.axhline(dccd_min_cut, ls="-.", c="k")
            if dccd_max_cut is not None:
                ax_dccd.axhline(dccd_max_cut, ls="-.", c="k")



            ax_dccd.set_ylabel("D_CCD [mm]")
            ax_dccd.set_xlabel("Time")
            ax_dccd.set_title(f"{t} – DCCD vs Time – Filter: {filter_select}")
            ax_dccd.xaxis.set_major_formatter(date_form)
            ax_dccd.grid(True, alpha=0.3)
            plt.setp(ax_dccd.get_xticklabels(), rotation=45, ha="right")


            # ----------------------------
            # Ticks on all sides
            # ----------------------------
            ax_dccd.minorticks_on()

            ax_dccd.tick_params(
                axis="x",
                which="both",
                top=True,        # show ticks on top
                bottom=True,     # keep bottom ticks
            )
            ax_dccd.tick_params(
                axis="y",
                which="both",
                left=True,       # show ticks on left
                right=True,     # optional: set True if you want right ticks too
            )
            # CHI2
            ax_chi2.scatter(
                sub[time_col],
                sub[chi2_col],
                color=effective_palette[t],
                marker=marker,
                lw=lw,
                alpha=alpha,
                label=t
            )

            if force_global_time_xlim:
                ax_chi2.set_xlim(time_min, time_max)

            ax_chi2.set_yscale("log")
            if chi2_cut is not None:
                ax_chi2.axhline(chi2_cut, ls="-.", c="k")

            if chi2_min_fig is not None and chi2_max_fig is not None:
                ax_chi2.set_ylim(chi2_min_fig, chi2_max_fig)

            ax_chi2.set_ylabel("CHI2_FIT")
            ax_chi2.set_xlabel("Time")
            ax_chi2.set_title(f"{t} – CHI2 vs Time – Filter: {filter_select}")
            ax_chi2.xaxis.set_major_formatter(date_form)
            ax_chi2.grid(True, alpha=0.3)
            plt.setp(ax_chi2.get_xticklabels(), rotation=45, ha="right")
            # ----------------------------
            # Ticks on all sides
            # ----------------------------
            ax_chi2.minorticks_on()

            ax_chi2.tick_params(
                axis="x",
                which="both",
                top=True,        # show ticks on top
                bottom=True,     # keep bottom ticks
            )
            ax_chi2.tick_params(
                axis="y",
                which="both",
                left=True,       # show ticks on left
                right=True,     # optional: set True if you want right ticks too
            )
        if suptitle:
            fig.suptitle(suptitle,fontsize=16)
        #fig.tight_layout()


    # pour avoir les legendes
    # supprimer les légendes locales
    #for ax in axs.flat():
    #    leg = ax.get_legend()
    #    if leg is not None:
    #        leg.remove()

    # légende globale
    #handles, labels = axs[0].get_legend_handles_labels()

    #fig.legend(
    #    handles,
    #    labels,
    #    loc="center left",
    #    bbox_to_anchor=(1.01, 0.55),
    #    title="Target"
    #)

    return fig, axs
#------------------------

#------------------------
def plot_dccd_chi2_histo_by_target_filter_colorsedtype(
    df,
    filter_col="FILTER",
    filter_select=None,
    target_col="TARGET",
    dccd_col="D_CCD [mm]",
    chi2_col="CHI2_FIT",

    # bornes / seuils
    dccd_min_fig=None,
    dccd_max_fig=None,
    dccd_min_cut=None,
    dccd_max_cut=None,
    chi2_min_fig=None,
    chi2_max_fig=None,
    chi2_cut=None,

    # histogramme
    bins_dccd=100,
    bins_chi2=100,
    density=False,

    # style
    lw=4,

    suptitle=None,

    # affichage
    per_target=False,
    axs=None,
    figsize=(18, 8),
    tag=None,

# colors
    target_palette=None,   # dict: TARGET -> color

):
    """
    Histogrammes DCCD et CHI2 pour un filtre donné.
    - per_target=False : tous les TARGET superposés sur une paire de plots
    - per_target=True  : une paire de plots par TARGET
    """

    data = df.copy()

    # ----------------------------
    # Filter data ccorording the requested filter
    # ----------------------------
    if filter_select is not None:
        data = data[data[filter_col] == filter_select]

    targets = np.sort(data[target_col].unique())
    n_targets = len(targets)


    # ----------------------------
    # If no palette is provided a color palette is generated otherwise
    # use  the one provided but check for missing targets
    # ----------------------------
    if target_palette is None:
        if n_targets <= 20:
            cmap = plt.get_cmap("tab20")
        else:
            cmap = plt.get_cmap("hsv")
        target_palette = {t: mcolors.to_hex(cmap(i / n_targets)) for i, t in enumerate(targets)}
    else:
        # so here the target palette exist but de fefault color is attributed for missing targets
        missing = set(targets) - set(target_palette.keys())
        if missing:
            print(f"Missing colors for targets → defaulting to black: {missing}")

        effective_palette = {t: target_palette.get(t, DEFAULT_TARGET_COLOR) for t in targets}
        target_palette = effective_palette
    # ----------------------------
    # Définition des bins communs
    # ----------------------------
    dccd_vals = data[dccd_col].dropna()
    chi2_vals = data[chi2_col].dropna()

    dccd_bins = np.linspace(
        dccd_vals.min() if dccd_min_fig is None else dccd_min_fig,
        dccd_vals.max() if dccd_max_fig is None else dccd_max_fig,
        bins_dccd,
    )

    chi2_bins = np.logspace(
        np.log10(chi2_vals[chi2_vals > 0].min()),
        np.log10(chi2_vals.max()),
        bins_chi2,
    )

    # ============================================================
    # Cas per_target = False
    # ============================================================
    if not per_target:
        if axs is None:
            fig, axs = plt.subplots(1, 2, figsize=figsize, constrained_layout=True)
        else:
            fig = axs[0].figure

        ax_dccd, ax_chi2 = axs

        # --- DCCD histogrammes
        for t in targets:
            sub = data[data[target_col] == t]
            ax_dccd.hist(
                sub[dccd_col].dropna(),
                bins=dccd_bins,
                histtype="step",
                lw=lw,
                density=density,
                color=target_palette[t],
                label=t,
            )

        if dccd_min_cut is not None:
            ax_dccd.axvline(dccd_min_cut, ls="-.", c="k")
        if dccd_max_cut is not None:
            ax_dccd.axvline(dccd_max_cut, ls="-.", c="k")

        if dccd_min_fig is not None and dccd_max_fig is not None:
            ax_dccd.set_xlim(dccd_min_fig, dccd_max_fig)

        ax_dccd.set_xlabel("D_CCD [mm]")
        ax_dccd.set_ylabel("Density" if density else "Counts")
        ax_dccd.set_title(f"DCCD histogram – Filter: {filter_select}")
        ax_dccd.grid(True, alpha=0.3)


        # ----------------------------
        # Ticks on all sides
        # ----------------------------
        ax_dccd.minorticks_on()

        ax_dccd.tick_params(
            axis="x",
            which="both",
            top=True,        # show ticks on top
            bottom=True,     # keep bottom ticks
        )
        ax_chi2.tick_params(
            axis="y",
            which="both",
            left=True,       # show ticks on left
            right=True,     # optional: set True if you want right ticks too
        )

        # --- CHI2 histogrammes
        for t in targets:
            sub = data[data[target_col] == t]
            ax_chi2.hist(
                sub[chi2_col].dropna(),
                bins=chi2_bins,
                histtype="step",
                lw=lw,
                density=density,
                color=target_palette[t],
                label=t,
            )

        ax_chi2.set_xscale("log")

        if chi2_cut is not None:
            ax_chi2.axvline(chi2_cut, ls="-.", c="k")

        if chi2_min_fig is not None and chi2_max_fig is not None:
            ax_chi2.set_xlim(chi2_min_fig, chi2_max_fig)

        ax_chi2.set_xlabel("CHI2_FIT")
        ax_chi2.set_ylabel("Density" if density else "Counts")
        ax_chi2.set_title(f"CHI2 histogram – Filter: {filter_select}")
        ax_chi2.grid(True, alpha=0.3)

        # ----------------------------
        # Ticks on all sides
        # ----------------------------
        ax_chi2.minorticks_on()

        ax_chi2.tick_params(
            axis="x",
            which="both",
            top=True,        # show ticks on top
            bottom=True,     # keep bottom ticks
        )
        ax_chi2.tick_params(
            axis="y",
            which="both",
            left=True,       # show ticks on left
            right=True,     # optional: set True if you want right ticks too
        )
        # --- légende globale
        handles = [
            plt.Line2D([0], [0], color=target_palette[t], lw=lw)
            for t in targets
        ]

        fig.legend(
            handles,
            targets,
            title="TARGET",
            loc="center left",
            bbox_to_anchor=(1.01, 0.55),
            ncol=2,
        )

        if suptitle:
            if tag is not None:
                suptitle = f"{suptitle} {tag}"
            fig.suptitle(suptitle, fontsize=16)

    # ============================================================
    # Cas per_target = True
    # ============================================================
    else:
        n_panels = n_targets

        if axs is None:
            fig, axs = plt.subplots(
                n_panels, 2,
                figsize=(figsize[0], figsize[1] * n_panels),
                constrained_layout=True,
            )
            if n_panels == 1:
                axs = [axs]
        else:
            fig = axs[0].figure

        for i, t in enumerate(targets):
            ax_dccd, ax_chi2 = axs[i]
            sub = data[data[target_col] == t]

            # --- DCCD
            ax_dccd.hist(
                sub[dccd_col].dropna(),
                bins=dccd_bins,
                histtype="step",
                lw=lw,
                density=density,
                color=target_palette[t],
            )

            if dccd_min_cut is not None:
                ax_dccd.axvline(dccd_min_cut, ls="-.", c="k")
            if dccd_max_cut is not None:
                ax_dccd.axvline(dccd_max_cut, ls="-.", c="k")

            if dccd_min_fig is not None and dccd_max_fig is not None:
                ax_dccd.set_xlim(dccd_min_fig, dccd_max_fig)

            ax_dccd.set_title(f"{t} – DCCD – Filter: {filter_select}")
            ax_dccd.set_xlabel("D_CCD [mm]")
            ax_dccd.set_ylabel("Density" if density else "Counts")
            ax_dccd.grid(True, alpha=0.3)



            # ----------------------------
            # Ticks on all sides
            # ----------------------------
            ax_dccd.minorticks_on()

            ax_dccd.tick_params(
                axis="x",
                which="both",
                top=True,        # show ticks on top
                bottom=True,     # keep bottom ticks
            )
            ax_dccd.tick_params(
                axis="y",
                which="both",
                left=True,       # show ticks on left
                right=True,     # optional: set True if you want right ticks too
            )


            # --- CHI2
            ax_chi2.hist(
                sub[chi2_col].dropna(),
                bins=chi2_bins,
                histtype="step",
                lw=lw,
                density=density,
                color=target_palette[t],
            )

            ax_chi2.set_xscale("log")

            if chi2_cut is not None:
                ax_chi2.axvline(chi2_cut, ls="-.", c="k")

            if chi2_min_fig is not None and chi2_max_fig is not None:
                ax_chi2.set_xlim(chi2_min_fig, chi2_max_fig)

            ax_chi2.set_title(f"{t} – CHI2 – Filter: {filter_select}")
            ax_chi2.set_xlabel("CHI2_FIT")
            ax_chi2.set_ylabel("Density" if density else "Counts")
            ax_chi2.grid(True, alpha=0.3)


            # ----------------------------
            # Ticks on all sides
            # ----------------------------
            ax_chi2.minorticks_on()

            ax_chi2.tick_params(
                axis="x",
                which="both",
                top=True,        # show ticks on top
                bottom=True,     # keep bottom ticks
            )
            ax_chi2.tick_params(
                axis="y",
                which="both",
                left=True,       # show ticks on left
                right=True,     # optional: set True if you want right ticks too
            )

        if suptitle:
            fig.suptitle(suptitle, fontsize=16)

    return fig, axs


#------------------------

#------------------------
def plot_dccd_chi2_histo_by_target_filter_colorsedtype_bad(
    df,
    filter_col="FILTER",
    filter_select=None,
    target_col="TARGET",
    dccd_col="D_CCD [mm]",
    chi2_col="CHI2_FIT",

    # histogram control
    bins_dccd=100,
    bins_chi2=100,
    density=False,

    # bornes / seuils (FIG = axes limits, CUT = vertical lines)
    dccd_min_fig=None,
    dccd_max_fig=None,
    dccd_min_cut=None,
    dccd_max_cut=None,
    chi2_min_fig=None,
    chi2_max_fig=None,
    chi2_cut=None,

    # style
    lw=4,
    alpha=0.9,
    suptitle=None,

    # affichage
    per_target=False,
    axs=None,
    figsize=(18, 8),
    tag=None,

    # colors
    target_palette=None,   # dict: TARGET -> color
):
    """
    Histogrammes DCCD et CHI2 pour un filtre donné.
    - 1 couleur par TARGET
    - per_target=False : tous les TARGET superposés
    - per_target=True  : une paire de plots par TARGET
    """

    data = df.copy()



    dccd_range = (
    dccd_min_fig if dccd_min_fig is not None else None,
    dccd_max_fig if dccd_max_fig is not None else None,
)

    chi2_range = (
    chi2_min_fig if chi2_min_fig is not None else None,
    chi2_max_fig if chi2_max_fig is not None else None,
)


    # ----------------------------
    # Filtre
    # ----------------------------
    if filter_select is not None:
        data = data[data[filter_col] == filter_select]

    targets = data[target_col].unique()
    n_targets = len(targets)

    # ----------------------------
    # Palette TARGET
    # ----------------------------
    if target_palette is None:
        target_palette = {}

    missing = set(targets) - set(target_palette.keys())
    if missing:
        pprint(f"Missing colors for targets → defaulting to black: {missing}")

    effective_palette = {
        t: target_palette.get(t, DEFAULT_TARGET_COLOR)
        for t in targets
    }

    # ============================================================
    # CASE per_target = False
    # ============================================================
    if not per_target:
        if axs is None:
            fig, axs = plt.subplots(1, 2, figsize=figsize, constrained_layout=True)
        else:
            fig = axs[0].figure

        ax_dccd, ax_chi2 = axs

        # ---------- DCCD histogram ----------
        for t in targets:
            sub = data[data[target_col] == t]
            ax_dccd.hist(
                sub[dccd_col],
                bins=bins_dccd,
                range=dccd_range,
                histtype="step",
                lw=lw,
                alpha=alpha,
                color=effective_palette[t],
                label=t,
                density=density,
            )

        if dccd_min_cut is not None:
            ax_dccd.axvline(dccd_min_cut, ls="-.", c="k")
        if dccd_max_cut is not None:
            ax_dccd.axvline(dccd_max_cut, ls="-.", c="k")

        if dccd_min_fig is not None or dccd_max_fig is not None:
            ax_dccd.set_xlim(dccd_min_fig, dccd_max_fig)

        ax_dccd.set_xlabel("D_CCD [mm]")
        ax_dccd.set_ylabel("Counts" if not density else "Density")
        ax_dccd.set_title(f"DCCD histogram – Filter: {filter_select}")
        ax_dccd.grid(True, alpha=0.3)

        # ----------------------------
        # Ticks on all sides
        # ----------------------------
        ax_dccd.minorticks_on()

        ax_dccd.tick_params(
                axis="x",
                which="both",
                top=True,        # show ticks on top
                bottom=True,     # keep bottom ticks
        )
        ax_dccd.tick_params(
                axis="y",
                which="both",
                left=True,       # show ticks on left
                right=True,     # optional: set True if you want right ticks too
        )

        # ---------- CHI2 histogram ----------
        for t in targets:
            sub = data[data[target_col] == t]
            ax_chi2.hist(
                sub[chi2_col],
                bins=bins_chi2,
                range=chi2_range,
                histtype="step",
                lw=lw,
                alpha=alpha,
                color=effective_palette[t],
                label=t,
                density=density,
            )

        ax_chi2.set_xscale("log")

        if chi2_cut is not None:
            ax_chi2.axvline(chi2_cut, ls="-.", c="k")

        if chi2_min_fig is not None or chi2_max_fig is not None:
            ax_chi2.set_xlim(chi2_min_fig, chi2_max_fig)

        ax_chi2.set_xlabel("CHI2_FIT")
        ax_chi2.set_ylabel("Counts" if not density else "Density")
        ax_chi2.set_title(f"CHI2 histogram – Filter: {filter_select}")
        ax_chi2.grid(True, alpha=0.3)


        # ----------------------------
        # Ticks on all sides
        # ----------------------------
        ax_chi2.minorticks_on()

        ax_chi2.tick_params(
            axis="x",
            which="both",
            top=True,        # show ticks on top
            bottom=True,     # keep bottom ticks
        )
        ax_chi2.tick_params(
            axis="y",
            which="both",
            left=True,       # show ticks on left
            right=True,     # optional: set True if you want right ticks too
        )

        # ---------- Global legend ----------
        handles = [
            plt.Line2D([0], [0], color=effective_palette[t], lw=lw)
            for t in targets
        ]
        fig.legend(
            handles,
            targets,
            title="TARGET",
            loc="center left",
            bbox_to_anchor=(1.01, 0.55),
            ncol=2,
        )

        if suptitle:
            if tag is not None:
                suptitle = f"{suptitle} {tag}"
            fig.suptitle(suptitle, fontsize=16)

    # ============================================================
    # CASE per_target = True
    # ============================================================
    else:
        if axs is None:
            fig, axs = plt.subplots(
                n_targets, 2,
                figsize=(figsize[0], figsize[1] * n_targets),
                constrained_layout=True,
            )
            if n_targets == 1:
                axs = [axs]
        else:
            fig = axs[0].figure

        for i, t in enumerate(targets):
            ax_dccd, ax_chi2 = axs[i]
            sub = data[data[target_col] == t]

            # DCCD
            ax_dccd.hist(
                sub[dccd_col],
                bins=bins_dccd,
                histtype="step",
                lw=lw,
                alpha=alpha,
                color=effective_palette[t],
                density=density,
            )
            if dccd_min_cut is not None:
                ax_dccd.axvline(dccd_min_cut, ls="-.", c="k")
            if dccd_max_cut is not None:
                ax_dccd.axvline(dccd_max_cut, ls="-.", c="k")
            if dccd_min_fig is not None or dccd_max_fig is not None:
                ax_dccd.set_xlim(dccd_min_fig, dccd_max_fig)

            ax_dccd.set_title(f"{t} – DCCD")
            ax_dccd.set_xlabel("D_CCD [mm]")
            ax_dccd.set_ylabel("Counts" if not density else "Density")
            ax_dccd.grid(True, alpha=0.3)

            # ----------------------------
            # Ticks on all sides
            # ----------------------------
            ax_dccd.minorticks_on()

            ax_dccd.tick_params(
                axis="x",
                which="both",
                top=True,        # show ticks on top
                bottom=True,     # keep bottom ticks
            )
            ax_dccd.tick_params(
                axis="y",
                which="both",
                left=True,       # show ticks on left
                right=True,     # optional: set True if you want right ticks too
            )

            # CHI2
            ax_chi2.hist(
                sub[chi2_col],
                bins=bins_chi2,
                histtype="step",
                lw=lw,
                alpha=alpha,
                color=effective_palette[t],
                density=density,
            )
            ax_chi2.set_xscale("log")
            if chi2_cut is not None:
                ax_chi2.axvline(chi2_cut, ls="-.", c="k")
            if chi2_min_fig is not None or chi2_max_fig is not None:
                ax_chi2.set_xlim(chi2_min_fig, chi2_max_fig)

            ax_chi2.set_title(f"{t} – CHI2")
            ax_chi2.set_xlabel("CHI2_FIT")
            ax_chi2.set_ylabel("Counts" if not density else "Density")
            ax_chi2.grid(True, alpha=0.3)

            # ----------------------------
            # Ticks on all sides
            # ----------------------------
            ax_chi2.minorticks_on()

            ax_chi2.tick_params(
                axis="x",
                which="both",
                top=True,        # show ticks on top
                bottom=True,     # keep bottom ticks
            )
            ax_chi2.tick_params(
                axis="y",
                which="both",
                left=True,       # show ticks on left
                right=True,     # optional: set True if you want right ticks too
            )

        if suptitle:
            fig.suptitle(suptitle, fontsize=16)

    return fig, axs


#------------------------
def summarize_dccd_chi2(df, target_col="TARGET", filter_col="FILTER",
                        dccd_col="D_CCD [mm]", chi2_col="CHI2_FIT"):
    """
    Summarize DCCD and CHI2 for each TARGET and FILTER.

    Returns a pandas DataFrame with:
        TARGET | FILTER | mean_DCCD | sigma_DCCD | mean_CHI2 | sigma_CHI2
    """
    summary = (
        df
        .groupby([target_col, filter_col])
        .agg(
            N=("CHI2_FIT", "size"),
            mean_DCCD = (dccd_col, "mean"),
            sigma_DCCD = (dccd_col, "std"),
            mean_CHI2 = (chi2_col, "mean"),
            sigma_CHI2 = (chi2_col, "std")
        )
        .reset_index()
    )
    return summary

#------------------------------------------------------------------
# What induces bad chi2
#-------------------------------------------------------------------

def plot_param_histogram_grid(
    df,
    params,
    filter_col,
    filter_order=None,          # list of filters in desired column order
    param_ranges=None,          # dict: {param: (xmin, xmax)}
    bins=50,                    # int or dict {param: bins}
    stacked=True,
    density=False,
    logy=False,
    alpha=0.7,
    figsize=(4, 2.5),
):
    """
    Plot a grid of histograms:
      rows    -> parameters
      columns -> filters
    """


    # ----------------------------
    # Filter ordering
    # ----------------------------
    if filter_order is None:
        filters = list(df[filter_col].unique())
    else:
        filters = filter_order

    n_params = len(params)
    n_filters = len(filters)

    fig, axs = plt.subplots(
        n_params,
        n_filters,
        figsize=(figsize[0] * n_filters, figsize[1] * n_params),
        squeeze=False,
        sharey=False,
    )

    # ----------------------------
    # Loop
    # ----------------------------
    for i, param in enumerate(params):

        # --- bin handling per parameter
        nbins = bins[param] if isinstance(bins, dict) else bins

        if param_ranges and param in param_ranges:
            xmin, xmax = param_ranges[param]
        else:
            xmin, xmax = df[param].min(), df[param].max()

        bin_edges = np.linspace(xmin, xmax, nbins + 1)

        for j, f in enumerate(filters):

            ax = axs[i, j]

            sub = df[df[filter_col] == f][param].dropna()

            ax.hist(
                sub,
                bins=bin_edges,
                stacked=stacked,
                density=density,
                alpha=alpha,
                color=get_filter_color(f),
            )

            ax.set_xlim(xmin, xmax)

            # ----------------------------
            # Ticks on all sides
            # ----------------------------
            ax.minorticks_on()

            ax.tick_params(
                axis="x",
                which="both",
                top=True,        # show ticks on top
                bottom=True,     # keep bottom ticks
            )
            ax.tick_params(
                axis="y",
                which="both",
                left=True,       # show ticks on left
                right=True,     # optional: set True if you want right ticks too
            )

            if logy:
                ax.set_yscale("log")

            ax.grid(True, alpha=0.3)

            # ----------------------------
            # Labels
            # ----------------------------
            ax.set_xlabel(param)

            if j == 0:
                ax.set_ylabel("Count" if not density else "Density")

            # ----------------------------
            # Column titles
            # ----------------------------
            if i == 0:
                ax.set_title(str(f))

    fig.tight_layout()
    return fig, axs

#------------------------------------------------------------------


def plot_param_histogram_bytarget_grid(
    df,
    params,
    filter_col,
    target_col,
    target_color_map,
    filter_order=None,          # list of filters in desired column order
    param_ranges=None,          # dict: {param: (xmin, xmax)}
    bins=50,                    # int or dict {param: bins}
    stacked=True,
    density=False,
    logy=False,
    alpha=0.7,
    figsize=(4, 2.5),
):
    """
    Plot a grid of histograms:
      rows    -> parameters
      columns -> filters
    """

    ordered_list_of_targets = list(target_color_map.keys())

    # ----------------------------
    # Filter ordering
    # ----------------------------

    filters = list(df[filter_col].unique()) if filter_order is None else filter_order

    n_params = len(params)
    n_filters = len(filters)

    fig, axs = plt.subplots(
        n_params,
        n_filters,
        figsize=(figsize[0] * n_filters, figsize[1] * n_params),
        squeeze=False,
        sharey=False,
    )

    # ----------------------------
    # Loop
    # ----------------------------
    for i, param in enumerate(params):

        # --- bin handling per parameter
        nbins = bins[param] if isinstance(bins, dict) else bins

        if param_ranges and param in param_ranges:
            xmin, xmax = param_ranges[param]
        else:
            xmin, xmax = df[param].min(), df[param].max()

        bin_edges = np.linspace(xmin, xmax, nbins + 1)

        for j, f in enumerate(filters):

            ax = axs[i, j]

            sub = df[df[filter_col] == f][param].dropna()

            # ----------------------------
            # Histogrammes empilés par TARGET
            # ----------------------------
            hist_data = []
            hist_colors = []
            for t in ordered_list_of_targets:
                sub_t = df[(df[filter_col] == f) & (df[target_col] == t)][param].dropna()
                if len(sub_t) == 0:
                    continue
                hist_data.append(sub_t.values)
                hist_colors.append(target_color_map[t])
            ax.hist(
                hist_data,
                bins=bin_edges,
                stacked=True,
                density=density,
                alpha=alpha,
                color=hist_colors,
            )


            ax.set_xlim(xmin, xmax)

            # ----------------------------
            # Ticks on all sides
            # ----------------------------
            ax.minorticks_on()

            ax.tick_params(
                axis="x",
                which="both",
                top=True,        # show ticks on top
                bottom=True,     # keep bottom ticks
            )
            ax.tick_params(
                axis="y",
                which="both",
                left=True,       # show ticks on left
                right=True,     # optional: set True if you want right ticks too
            )

            if logy:
                ax.set_yscale("log")

            ax.grid(True, alpha=0.3)

            # ----------------------------
            # Labels
            # ----------------------------
            ax.set_xlabel(param)

            if j == 0:
                ax.set_ylabel("Count" if not density else "Density")

            # ----------------------------
            # Column titles
            # ----------------------------
            if i == 0:
                ax.set_title(str(f))

    fig.tight_layout()
    return fig, axs

#------------------------------------------------------------------
def save_param_histogram_bytarget_pdf(
    filename,
    df,
    params,
    rows_per_page,
    **plot_kwargs,
):
    """
    Save histogram grids to a multi-page PDF.

    Parameters
    ----------
    filename : str
        Output PDF file.
    params : list
        List of parameters to plot.
    rows_per_page : int
        Number of parameter rows per page.
    plot_kwargs :
        Passed to plot_param_histogram_bytarget_grid
    """

    n_pages = math.ceil(len(params) / rows_per_page)

    with PdfPages(filename) as pdf:
        for page in range(n_pages):

            p0 = page * rows_per_page
            p1 = min((page + 1) * rows_per_page, len(params))
            params_page = params[p0:p1]

            fig, axs = plot_param_histogram_bytarget_grid(
                df=df,
                params=params_page,
                **plot_kwargs,
            )

            fig.suptitle(
                f"Parameters {p0+1}–{p1}",
                fontsize=14,
                y=1.02,
            )

            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)


#
def plot_param_scatterandhistogram_grid(
    df,
    params,
    y_col,
    filter_col,
    filter_order=None,          # list of filters in desired column order
    params_ranges=None,          # dict: {param: (xmin, xmax)}
    bins=50,
    marker="+",
    mcolor = "b",                    # int or dict {param: bins}
    stacked=True,
    density=False,
    yminmax = (-2.0,2.0),
    quantiles=(0.05, 0.10, 0.50, 0.90, 0.95),
    quantile_linestyles=("--", ":", "-", ":", "--"),
    quantile_color="k",
    quantile_alpha=0.8,
    show_quantile_legend=True,
    logy=False,
    alpha=0.7,
    figsize=(14, 2.5),
):
    """
    Plot a grid of histograms:
      rows    -> parameters
      columns -> filters
    """



    # ----------------------------
    # Filter ordering
    # ----------------------------
    if filter_order is None:
        filters = list(df[filter_col].unique())
    else:
        filters = filter_order

    n_params = len(params)
    n_filters = len(filters)

    fig, axs = plt.subplots(
        n_params,
        n_filters,
        figsize=(figsize[0] * n_filters, figsize[1] * n_params),
        squeeze=False,
        sharey=False,
    )

    # ----------------------------
    # Loop
    # ----------------------------
    for i, param in enumerate(params):

        # --- bin handling per parameter
        nbins = bins[param] if isinstance(bins, dict) else bins

        if params_ranges and param in params_ranges:
            xmin, xmax = params_ranges[param]
        else:
            xmin, xmax = df[param].min(), df[param].max()

        bin_edges = np.linspace(xmin, xmax, nbins + 1)

        for j, f in enumerate(filters):

            ax = axs[i, j]
            ax2 =ax.twinx()

            sub = df[df[filter_col] == f][param]
            yy = df[df[filter_col] == f][y_col]

            maskq = np.isfinite(sub) & np.isfinite(yy)
            xq = sub[maskq]
            yq = yy[maskq]

            ax.scatter(sub,yy,marker=marker,color=mcolor,alpha=alpha)

            ax2.hist(
                sub,
                bins=bin_edges,
                stacked=stacked,
                density=density,
                alpha=alpha,
                color=get_filter_color(f),
            )

            ax2.set_xlim(xmin, xmax)
            ax.set_xlim(xmin, xmax)
            ax.set_ylim(yminmax)

            # quantile
            qx = np.quantile(xq, quantiles)
            qy = np.quantile(yq, quantiles)

            for q, xv, yv, ls in zip(quantiles, qx, qy, quantile_linestyles):

                # vertical lines (x quantiles)
                ax.axvline(
                    xv,
                    linestyle=ls,
                    color=quantile_color,
                    alpha=quantile_alpha,
                    linewidth=2.0,
                    label=f"{int(q*100)}%" if (i == 0 and j == 0) else None,
                )

                # horizontal lines (y quantiles)
                ax.axhline(
                    yv,
                    linestyle=ls,
                    color=quantile_color,
                    alpha=quantile_alpha,
                    linewidth=1.2,
                )


            # ----------------------------
            # Ticks on all sides
            # ----------------------------
            ax.minorticks_on()

            ax.tick_params(
                axis="x",
                which="both",
                top=True,        # show ticks on top
                bottom=True,     # keep bottom ticks
            )
            ax.tick_params(
                axis="y",
                which="both",
                left=True,       # show ticks on left
                right=False,     # optional: set True if you want right ticks too
            )

            ax2.tick_params(
            axis="y",
            which="both",
            left=False,
            right=True,
            labelleft=False,
            labelright=True,
)

            if logy:
                ax2.set_yscale("log")

            ax.grid(True, alpha=0.5)

            # ----------------------------
            # Labels
            # ----------------------------
            ax.set_xlabel(param)

            if j == n_filters-1:
                ax2.set_ylabel("Count" if not density else "Density")
            if j == 0:
                ax.set_ylabel(y_col)

            # ----------------------------
            # Column titles
            # ----------------------------
            if i == 0:
                ax.set_title(str(f))

    if show_quantile_legend:
        handles, labels = axs[0, 0].get_legend_handles_labels()
        if handles:
            fig.legend(
                handles,
                labels,
                title="Quantiles",
                loc="upper center",
                ncol=len(quantiles),
                frameon=False,
                #fontsize=12,
            )

    fig.tight_layout()
    return fig, axs

#----------------------------------------------------------------

def plot_param_scatterandhistogram_page(
    df,
    params,
    y_col,
    filter_col,
    filter_order = None,
    params_ranges = None,
    bins=50,
    marker="+",
    mcolor="b",
    stacked=True,
    density=False,
    yminmax=(-2.0, 2.0),
    quantiles=(0.05, 0.10, 0.50, 0.90, 0.95),
    quantile_linestyles=("--", ":", "-", ":", "--"),
    quantile_color="k",
    quantile_alpha=0.8,
    show_quantile_legend=True,
    logy=False,
    alpha=0.7,
    figsize=(14, 2.5),
):
    """
    Plot a grid of histograms:
      rows    -> parameters
      columns -> filters
    """


    # ----------------------------
    # Filter ordering
    # ----------------------------

    filters = list(df[filter_col].unique()) if filter_order is None \
        else filter_order

    n_params = len(params)
    n_filters = len(filters)

    fig, axs = plt.subplots(
        n_params,
        n_filters,
        figsize=(figsize[0] * n_filters, figsize[1] * n_params),
        squeeze=False,
        sharey=False,
    )

    # ----------------------------
    # Loop
    # ----------------------------
    for i, param in enumerate(params):

        # --- bin handling per parameter
        nbins = bins[param] if isinstance(bins, dict) else bins

        if params_ranges and param in params_ranges:
            xmin, xmax = params_ranges[param]
        else:
            xmin, xmax = df[param].min(), df[param].max()

        bin_edges = np.linspace(xmin, xmax, nbins + 1)

        for j, f in enumerate(filters):

            ax = axs[i, j]
            ax2 =ax.twinx()

            sub = df[df[filter_col] == f][param]
            yy = df[df[filter_col] == f][y_col]

            maskq = np.isfinite(sub) & np.isfinite(yy)
            xq = sub[maskq]
            yq = yy[maskq]

            ax.scatter(sub,yy,marker=marker,color=mcolor,alpha=alpha)

            ax2.hist(
                sub,
                bins=bin_edges,
                stacked=stacked,
                density=density,
                alpha=alpha,
                color=get_filter_color(f),
            )

            ax2.set_xlim(xmin, xmax)
            ax.set_xlim(xmin, xmax)
            ax.set_ylim(yminmax)

            # quantile
            qx = np.quantile(xq, quantiles)
            qy = np.quantile(yq, quantiles)

            for q, xv, yv, ls in zip(quantiles, qx, qy, quantile_linestyles):

                # vertical lines (x quantiles)
                ax.axvline(
                    xv,
                    linestyle=ls,
                    color=quantile_color,
                    alpha=quantile_alpha,
                    linewidth=2.0,
                    label=f"{int(q*100)}%" if (i == 0 and j == 0) else None,
                )

                # horizontal lines (y quantiles)
                ax.axhline(
                    yv,
                    linestyle=ls,
                    color=quantile_color,
                    alpha=quantile_alpha,
                    linewidth=1.2,
                )


            # ----------------------------
            # Ticks on all sides
            # ----------------------------
            ax.minorticks_on()

            ax.tick_params(
                axis="x",
                which="both",
                top=True,        # show ticks on top
                bottom=True,     # keep bottom ticks
            )
            ax.tick_params(
                axis="y",
                which="both",
                left=True,       # show ticks on left
                right=False,     # optional: set True if you want right ticks too
            )

            ax2.tick_params(
            axis="y",
            which="both",
            left=False,
            right=True,
            labelleft=False,
            labelright=True,
)

            if logy:
                ax2.set_yscale("log")

            ax.grid(True, alpha=0.5)

            # ----------------------------
            # Labels
            # ----------------------------
            ax.set_xlabel(param)

            if j == n_filters-1:
                ax2.set_ylabel("Count" if not density else "Density")
            if j == 0:
                ax.set_ylabel(y_col)

            # ----------------------------
            # Column titles
            # ----------------------------
            if i == 0:
                ax.set_title(str(f))

    if show_quantile_legend:
        handles, labels = axs[0, 0].get_legend_handles_labels()
        if handles:
            fig.legend(
                handles,
                labels,
                title="Quantiles",
                loc="upper center",
                ncol=len(quantiles),
                frameon=False,
                #fontsize=12,
            )

    fig.tight_layout()
    return fig
#----------------------------------------------------------------------------


def plot_param_scatterandhistogram_pdf(
    pdf_filename,
    df,
    params,
    params_ranges,
    params_per_page = 5,
    **plot_kwargs,
):
    """
    Generate a multi-page PDF with scatter+histogram plots.

    Each page contains params_per_page parameters.
    """

    n_pages = math.ceil(len(params) / params_per_page)

    with PdfPages(pdf_filename) as pdf:

        for i in range(n_pages):

            params_page = params[
                i * params_per_page : (i + 1) * params_per_page
            ]

            fig = plot_param_scatterandhistogram_page(
                df,
                params=params_page,
                params_ranges = params_ranges,
                **plot_kwargs,
            )

            pdf.savefig(fig)
            plt.close(fig)

    print(f"PDF written to: {pdf_filename}")




#----------------------------------------------------------------
#
#------------------------------------------------------------
def plot_params_and_chi2_vs_time(
    df,
    time_col,
    filter_col,
    chi2_col,
    params,                      # list of parameter column names

    # display
    marker="+",
    lw=5,
    alpha=0.5,

    # datetime
    date_format="%y-%m-%d",

    # scaling
    chi2_log=True,

    # optional bounds
    param_ylim=None,              # dict: {param: (ymin, ymax)}
    chi2_cut=None,

    #colors of params
    param_colors=None,             # dict: {param: color}

    # titles
    panel_titles=None,            # dict: {param: title}
    suptitle=None,

    # axes handling
    axs=None,
    figsize=(18, 4),
):
    """
    Plot an arbitrary list of parameters vs time, each compared with CHI2_FIT
    using a twin y-axis.

    Parameters
    ----------
    params : list of str
        List of dataframe column names to plot vs time.
    param_ylim : dict, optional
        {param: (ymin, ymax)} for left axes.
    panel_titles : dict, optional
        {param: title} for panel titles.
    axs : list of matplotlib.axes.Axes, optional
        External axes (length must match len(params)).
    """


    data = df.copy()

    # ----------------------------
    # Datetime handling
    # ----------------------------
    if is_datetime64_any_dtype(data[time_col]):
        try:
            data[time_col] = data[time_col].dt.tz_convert(None)
        except TypeError:
            pass

    n_panels = len(params)

    # ----------------------------
    # Axes creation
    # ----------------------------
    if axs is None:
        fig, axs = plt.subplots(
            n_panels, 1,
            figsize=(figsize[0], figsize[1] * n_panels),
            sharex=False,
            constrained_layout=True,
        )
        if n_panels == 1:
            axs = [axs]
    else:
        fig = axs[0].figure

    date_form = DateFormatter(date_format)

    # ----------------------------
    # Loop over parameters
    # ----------------------------
    for ax, param in zip(axs, params):


        param_color = (
            param_colors.get(param, "tab:purple")
                if param_colors else "tab:purple"
            )

        ax_r = ax.twinx()

        # No loop on external parameter
        h_param = ax.plot(
            data[time_col],
            data[param],
            linestyle="None",
            marker=marker,
            color=param_color,
            alpha=alpha,
            label=param,
            )

        # Right axis: CHI2
        # loop on filters
        for f in data[filter_col].unique():
            sub = data[data[filter_col] == f]
            h_chi2 = ax_r.plot(
            sub[time_col],
            sub[chi2_col],
            ".",
            alpha=0.25,
            color=get_filter_color(f)
            )

        ax_r.set_yscale("log")

        handles = h_param
        labels = [h.get_label() for h in handles]

        ax.legend(
                handles,
                labels,
                loc="upper right",
                frameon=True,
        )


        # ----------------------------
        # Axis formatting
        # ----------------------------
        ax.set_ylabel(param)

        if param_ylim and param in param_ylim:
            ax.set_ylim(*param_ylim[param])

        if chi2_log:
            ax_r.set_yscale("log")

        if chi2_cut is not None:
            ax_r.axhline(chi2_cut, ls="-.", c="k", alpha=0.5)

        ax_r.set_ylabel(chi2_col)

        title = panel_titles.get(param, param) if panel_titles else param
        ax.set_title(title)

        ax.grid(True, alpha=0.3)

        # Legend only once per panel (filters)
        ax.legend(
            title=filter_col,
            ncol=len(data[filter_col].unique()),
            loc="upper left"
        )

        ax.set_xlabel("time")
        ax.xaxis.set_major_formatter(date_form)
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")


        # ----------------------------
        # Ticks on all sides
        # ----------------------------
        ax.minorticks_on()

        ax.tick_params(
                axis="x",
                which="both",
                top=True,        # show ticks on top
                bottom=True,     # keep bottom ticks
        )
        ax.tick_params(
                axis="y",
                which="both",
                left=True,       # show ticks on left
                right=True,     # optional: set True if you want right ticks too
        )

    # ----------------------------
    # Shared x-axis
    # ----------------------------
    #axs[-1].set_xlabel("time")
    #axs[-1].xaxis.set_major_formatter(date_form)
    #plt.setp(axs[-1].get_xticklabels(), rotation=45, ha="right")

    # ----------------------------
    # Global title
    # ----------------------------
    if suptitle:
        fig.suptitle(suptitle)

    #if axs is None:
    #    fig.tight_layout()

    return fig, axs



#----------------------------
# param vs chi2
#----------------------------

def plot_param_chi2_correlation_grid(
    df,
    params,
    chi2_col,
    filter_col,
    filter_order=None,        # list of filters in desired column order
    param_ranges=None,        # dict: {param: (xmin, xmax)}
    chi2_range=None,          # (ymin, ymax)
    marker=".",
    alpha=0.2,
    figsize=(4, 4),
):
    """
    Plot correlation between parameters and CHI2_FIT.

    Rows: parameters
    Columns: filters
    """

    import matplotlib.pyplot as plt

    # ----------------------------
    # Filter ordering
    # ----------------------------
    if filter_order is None:
        filters = list(df[filter_col].unique())
    else:
        filters = filter_order

    n_params = len(params)
    n_filters = len(filters)

    fig, axs = plt.subplots(
        n_params,
        n_filters,
        figsize=(figsize[0] * n_filters, figsize[1] * n_params),
        sharex=False,
        sharey=False,
        squeeze=False,
    )

    # ----------------------------
    # Loop
    # ----------------------------
    for i, param in enumerate(params):
        for j, f in enumerate(filters):

            ax = axs[i, j]

            sub = df[df[filter_col] == f]

            ax.plot(
                sub[param],
                sub[chi2_col],
                linestyle="None",
                marker=marker,
                alpha=alpha,
                color=get_filter_color(f),
            )

            # ----------------------------
            # Axis limits
            # ----------------------------
            if param_ranges and param in param_ranges:
                ax.set_xlim(*param_ranges[param])

            if chi2_range is not None:
                ax.set_ylim(*chi2_range)

            ax.grid(True, alpha=0.3)
            ax.set_yscale("log")

            # ----------------------------
            # Labels
            # ----------------------------
            ax.set_xlabel(param)
            #if i == n_params - 1:
            #    ax.set_xlabel(param)
            #else:
            #    ax.set_xticklabels([])

            # ----------------------------
            # Ticks on all sides
            # ----------------------------
            ax.minorticks_on()

            ax.tick_params(
                axis="x",
                which="both",
                top=True,        # show ticks on top
                bottom=True,     # keep bottom ticks
            )
            ax.tick_params(
                axis="y",
                which="both",
                left=True,       # show ticks on left
                right=True,     # optional: set True if you want right ticks too
            )

            if j == 0:
                ax.set_ylabel(chi2_col)
            else:
                ax.set_yticklabels([])


            # ----------------------------
            # Column titles
            # ----------------------------
            if i == 0:
                ax.set_title(str(f))

    fig.tight_layout()
    return fig, axs


#----------------------------------------------------------
#
#-------------------------------------------------------------
def plot_param2_vs_param1_colored_by_time(
    df,
    time_col,
    param1,
    param2,
    cmap="viridis",
    marker=".",
    alpha=0.6,
    figsize=(8, 6),
    aspect = "auto"
):
    """
    Plot param2 vs param1, colored by relative time since the first observation.

    Color scale: (time - t0) in days.
    """


    data = df[[time_col, param1, param2]].dropna()

    # ----------------------------
    # Datetime handling (robust)
    # ----------------------------
    if not is_datetime64_any_dtype(data[time_col]):
        raise ValueError(f"{time_col} must be datetime64")

    t0 = data[time_col].min()
    time_days = (data[time_col] - t0).dt.total_seconds() / 86400.0

    # ----------------------------
    # Plot
    # ----------------------------
    fig, ax = plt.subplots(figsize=figsize)

    sc = ax.scatter(
        data[param1],
        data[param2],
        c=time_days,
        cmap=cmap,
        marker=marker,
        alpha=alpha,

    )

    ax.set_aspect(aspect, adjustable="box")

    ax.set_xlabel(param1)
    ax.set_ylabel(param2)
    ax.grid(True, alpha=0.3)
    title = f"{param2} vs {param1}"
    ax.set_title(title)


    # ----------------------------
    # Ticks on all sides
    # ----------------------------
    ax.minorticks_on()

    ax.tick_params(
        axis="x",
        which="both",
        top=True,        # show ticks on top
        bottom=True,     # keep bottom ticks
    )
    ax.tick_params(
        axis="y",
        which="both",
        left=True,       # show ticks on left
        right=True,     # optional: set True if you want right ticks too
    )

    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("Time since start [days]")

    fig.tight_layout()
    return fig, ax




#----------------------------------------------------------
#
#-------------------------------------------------------------
def plot_param_difference_vs_time(
    df,
    time_col,
    param1,
    param2,
    marker=".",
    alpha=0.6,
    figsize=(18, 6),
    zoomdiff = None
):
    """
    Plot (param2 - param1) vs time.
    """

    data = df[[time_col, param1, param2]].dropna()

    if not is_datetime64_any_dtype(data[time_col]):
        raise ValueError(f"{time_col} must be datetime64")

    diff = data[param2] - data[param1]

    fig, ax = plt.subplots(figsize=figsize)

    ax.plot(
        data[time_col],
        diff,
        linestyle="None",
        marker=marker,
        alpha=alpha,
    )

    ax.set_xlabel("Time")
    ax.set_ylabel(f"{param2} − {param1}")
    ax.grid(True, alpha=0.3)

    # ----------------------------
    # Ticks on all sides
    # ----------------------------
    ax.minorticks_on()

    ax.tick_params(
        axis="x",
        which="both",
        top=True,        # show ticks on top
        bottom=True,     # keep bottom ticks
    )
    ax.tick_params(
        axis="y",
        which="both",
        left=True,       # show ticks on left
        right=True,     # optional: set True if you want right ticks too
    )


    if zoomdiff is not None:
        ax.set_ylim(zoomdiff[0],zoomdiff[1])
    fig.autofmt_xdate()
    fig.tight_layout()

    return fig, ax

#-----------------------------------------------
#
#------------------------------------------------
def plot_param_difference_vs_time_colored_by_chi2(
    df,
    time_col,
    param1,
    param2,
    chi2_col,
    chi2_range,
    cmap="viridis",
    marker=".",
    alpha=0.6,
    figsize=(18, 8),
    zoomdiff = None,
):
    """
    Plot (param2 - param1) vs time, colored by log10(chi2).

    Parameters
    ----------
    chi2_range : tuple(float, float)
        (chi2_min, chi2_max) used for color normalization (in linear chi2).
    """

    # ----------------------------
    # Select & clean data
    # ----------------------------
    data = df[[time_col, param1, param2, chi2_col]].dropna()

    if not is_datetime64_any_dtype(data[time_col]):
        raise ValueError(f"{time_col} must be datetime64")

    # Keep strictly positive chi2 only (log scale)
    data = data[data[chi2_col] > 0]

    if data.empty:
        raise ValueError("No valid data after chi2 > 0 selection")

    # ----------------------------
    # Quantities to plot
    # ----------------------------
    diff = data[param2] - data[param1]

    log_chi2 = np.log10(data[chi2_col])

    chi2_min, chi2_max = chi2_range
    log_chi2_min = np.log10(chi2_min)
    log_chi2_max = np.log10(chi2_max)

    # ----------------------------
    # Plot
    # ----------------------------
    fig, ax = plt.subplots(figsize=figsize)

    sc = ax.scatter(
        data[time_col],
        diff,
        c=log_chi2,
        cmap=cmap,
        vmin=log_chi2_min,
        vmax=log_chi2_max,
        marker=marker,
        alpha=alpha,
    )

    xlabel = "Time"
    ylabel = f"{param2} − {param1}"
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    title = f"{ylabel} vs {xlabel}"
    ax.set_title(title)

    # ----------------------------
    # Ticks on all sides
    # ----------------------------
    ax.minorticks_on()

    ax.tick_params(
        axis="x",
        which="both",
        top=True,        # show ticks on top
        bottom=True,     # keep bottom ticks
    )
    ax.tick_params(
        axis="y",
        which="both",
        left=True,       # show ticks on left
        right=True,     # optional: set True if you want right ticks too
    )


    if zoomdiff is not None:
        ax.set_ylim(zoomdiff[0],zoomdiff[1])
    fig.autofmt_xdate()

    # ----------------------------
    # Colorbar
    # ----------------------------
    #cbar = fig.colorbar(sc, ax=ax)

    cbar = fig.colorbar(
        sc,
        ax=ax,
        orientation="horizontal",
        pad=0.2,          # distance from the axes
        fraction=0.08,     # thickness relative to axes
    )
    cbar.set_label(r"$\log_{10}(\chi^2)$")

    fig.tight_layout()
    return fig, ax

#--------------------------------------------------
#
#
#------------------------------------------------
def plot_single_param_vs_time_colored_by_chi2(
    df,
    time_col,
    param,
    chi2_col,
    chi2_range,
    cmap="viridis",
    marker=".",
    alpha=0.6,
    figsize=(18, 8),
    zoomrange = None,
):
    """
    Plot param  vs time, colored by log10(chi2).

    Parameters
    ----------
    chi2_range : tuple(float, float)
        (chi2_min, chi2_max) used for color normalization (in linear chi2).
    """
    # ----------------------------
    # Select & clean data
    # ----------------------------
    data = df[[time_col, param, chi2_col]].dropna()

    if not is_datetime64_any_dtype(data[time_col]):
        raise ValueError(f"{time_col} must be datetime64")

    # Keep strictly positive chi2 only (log scale)
    data = data[data[chi2_col] > 0]

    if data.empty:
        raise ValueError("No valid data after chi2 > 0 selection")

    # ----------------------------
    # Quantities to plot
    # ----------------------------
    values = data[param]

    log_chi2 = np.log10(data[chi2_col])

    chi2_min, chi2_max = chi2_range
    log_chi2_min = np.log10(chi2_min)
    log_chi2_max = np.log10(chi2_max)

    # ----------------------------
    # Plot
    # ----------------------------
    fig, ax = plt.subplots(figsize=figsize)

    sc = ax.scatter(
        data[time_col],
        values,
        c=log_chi2,
        cmap=cmap,
        vmin=log_chi2_min,
        vmax=log_chi2_max,
        marker=marker,
        alpha=alpha,
    )

    xlabel = "Time"
    ylabel = f"{param}"
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    title = f"{ylabel} vs {xlabel}"
    ax.set_title(title)

    # ----------------------------
    # Ticks on all sides
    # ----------------------------
    ax.minorticks_on()

    ax.tick_params(
        axis="x",
        which="both",
        top=True,        # show ticks on top
        bottom=True,     # keep bottom ticks
    )
    ax.tick_params(
        axis="y",
        which="both",
        left=True,       # show ticks on left
        right=True,     # optional: set True if you want right ticks too
    )


    if zoomrange is not None:
        ax.set_ylim(zoomrange[0],zoomrange[1])

    fig.autofmt_xdate()



    # ----------------------------
    # Colorbar
    # ----------------------------
    #cbar = fig.colorbar(sc, ax=ax)

    cbar = fig.colorbar(
        sc,
        ax=ax,
        orientation="horizontal",
        pad=0.2,          # distance from the axes
        fraction=0.08,     # thickness relative to axes
    )


    cbar.set_label(r"$\log_{10}(\chi^2)$")

    fig.tight_layout()
    return fig, ax

#------------------------------------------------------------------------
#
#------------------------------------------------------------------------
def plot_single_param_vs_time(
    df,
    time_col,
    param,
    color="red",
    marker=".",
    alpha=0.6,
    figsize=(18, 4),
    zoomrange=None,
):
    """
    Plot a single parameter as a function of time.

    Parameters
    ----------
    df : pandas.DataFrame
        Input dataframe
    time_col : str
        Name of the datetime column
    param : str
        Parameter to plot on y-axis
    color : str, optional
        Color of the points (default: 'red')
    marker : str, optional
        Marker style (default: '.')
    alpha : float, optional
        Marker transparency
    figsize : tuple, optional
        Figure size
    zoomrange : tuple(float, float), optional
        (ymin, ymax) to zoom on y-axis
    """

    # ----------------------------
    # Select & clean data
    # ----------------------------
    data = df[[time_col, param]].dropna()

    if not is_datetime64_any_dtype(data[time_col]):
        raise ValueError(f"{time_col} must be datetime64")

    if data.empty:
        raise ValueError("No valid data to plot")

    # ----------------------------
    # Plot
    # ----------------------------
    fig, ax = plt.subplots(figsize=figsize)

    ax.scatter(
        data[time_col],
        data[param],
        color=color,
        marker=marker,
        alpha=alpha,
    )

    ax.set_xlabel("Time")
    ax.set_ylabel(param)
    ax.set_title(f"{param} vs Time")
    ax.grid(True, alpha=0.3)

    # ----------------------------
    # Ticks on all sides
    # ----------------------------
    ax.minorticks_on()

    ax.tick_params(
        axis="x",
        which="both",
        top=True,        # show ticks on top
        bottom=True,     # keep bottom ticks
    )
    ax.tick_params(
        axis="y",
        which="both",
        left=True,       # show ticks on left
        right=True,     # optional: set True if you want right ticks too
    )

    if zoomrange is not None:
        ax.set_ylim(zoomrange)

    fig.autofmt_xdate()
    fig.tight_layout()

    return fig, ax


#------------------------------------------------------------------------------
#-----------------------------------------
def plot_chi2_norm_histo_by_target(
    df,
    filter_col="FILTER",
    filter_select=None,
    target_col="TARGET",
    chi2_col="CHI2_FIT",

    # bornes / seuils (sur chi2 normalisé)
    chi2_min_fig=None,
    chi2_max_fig=None,
    chi2_cut=None,

    # histogramme
    bins_chi2=100,
    density=False,

    # style
    lw=4,

    suptitle=None,

    # affichage
    per_target=False,
    axs=None,
    figsize=(16, 10),
    tag=None,

    # colors
    target_palette=None,   # dict: TARGET -> color
):
    """
    Histogrammes de CHI2_FIT normalisé par la moyenne par TARGET :
        chi2_norm = chi2 / <chi2>_TARGET

    - per_target=False : tous les TARGET superposés
    - per_target=True  : un histogramme par TARGET
    """

    data = df.copy()

    # ----------------------------
    # Filtrage par filtre
    # ----------------------------
    if filter_select is not None:
        data = data[data[filter_col] == filter_select]

    targets = np.sort(data[target_col].unique())
    n_targets = len(targets)

    # ----------------------------
    # Palette de couleurs
    # ----------------------------
    if target_palette is None:
        cmap = plt.get_cmap("tab20" if n_targets <= 20 else "hsv")
        target_palette = {
            t: mcolors.to_hex(cmap(i / n_targets))
            for i, t in enumerate(targets)
        }
    else:
        missing = set(targets) - set(target_palette.keys())
        if missing:
            print(f"Missing colors for targets → defaulting to black: {missing}")
        target_palette = {
            t: target_palette.get(t, "grey") for t in targets
        }

    # ----------------------------
    # Normalisation par target
    # ----------------------------
    chi2_norm_all = []

    data = data.copy()
    data["_chi2_norm"] = np.nan

    for t in targets:
        mask = data[target_col] == t
        chi2_vals = data.loc[mask, chi2_col].dropna()

        if len(chi2_vals) == 0:
            continue

        mean_chi2 = chi2_vals.mean()
        data.loc[mask, "_chi2_norm"] = data.loc[mask, chi2_col] / mean_chi2
        chi2_norm_all.append(data.loc[mask, "_chi2_norm"].dropna())

    chi2_norm_all = pd.concat(chi2_norm_all)

    # ----------------------------
    # Bins logarithmiques communs
    # ----------------------------
    chi2_bins = np.logspace(
        np.log10(chi2_norm_all.min() if chi2_min_fig is None else chi2_min_fig),
        np.log10(chi2_norm_all.max() if chi2_max_fig is None else chi2_max_fig),
        bins_chi2,
    )

    # ============================================================
    # Cas per_target = False
    # ============================================================
    if not per_target:
        if axs is None:
            fig, ax = plt.subplots(1, 1, figsize=figsize, constrained_layout=True)
        else:
            ax = axs
            fig = ax.figure

        for t in targets:
            sub = data[data[target_col] == t]
            ax.hist(
                sub["_chi2_norm"].dropna(),
                bins=chi2_bins,
                histtype="step",
                lw=lw,
                density=density,
                color=target_palette[t],
                label=t,
            )

        ax.set_xscale("log")

        if chi2_cut is not None:
            ax.axvline(chi2_cut, ls="-.", c="k")

        ax.set_xlabel(r"$\chi^2 / \langle \chi^2 \rangle_{\mathrm{TARGET}}$")
        ax.set_ylabel("Density" if density else "Counts")
        ax.set_title(f"Normalized CHI2 histogram – Filter: {filter_select}")
        ax.grid(True, alpha=0.3)

        # ticks partout
        ax.minorticks_on()
        ax.tick_params(axis="both", which="both", top=True, right=True)

        # légende
        handles = [
            plt.Line2D([0], [0], color=target_palette[t], lw=lw)
            for t in targets
        ]
        fig.legend(
            handles,
            targets,
            title="TARGET",
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            ncol=2,
        )

        if suptitle:
            if tag is not None:
                suptitle = f"{suptitle} {tag}"
            fig.suptitle(suptitle, fontsize=16)

    # ============================================================
    # Cas per_target = True
    # ============================================================
    else:
        n_panels = n_targets

        if axs is None:
            fig, axs = plt.subplots(
                n_panels, 1,
                figsize=(figsize[0], figsize[1] * n_panels),
                constrained_layout=True,
            )
            if n_panels == 1:
                axs = [axs]
        else:
            fig = axs[0].figure

        for i, t in enumerate(targets):
            ax = axs[i]
            sub = data[data[target_col] == t]

            ax.hist(
                sub["_chi2_norm"].dropna(),
                bins=chi2_bins,
                histtype="step",
                lw=lw,
                density=density,
                color=target_palette[t],
            )

            ax.set_xscale("log")

            if chi2_cut is not None:
                ax.axvline(chi2_cut, ls="-.", c="k")

            ax.set_title(f"{t} – normalized CHI2 – Filter: {filter_select}")
            ax.set_xlabel(r"$\chi^2 / \langle \chi^2 \rangle$")
            ax.set_ylabel("Density" if density else "Counts")
            ax.grid(True, alpha=0.3)

            ax.minorticks_on()
            ax.tick_params(axis="both", which="both", top=True, right=True)

        if suptitle:
            fig.suptitle(suptitle, fontsize=16)

    return fig, axs


#-----------------------------------------
def plot_chi2_norm_histo_onetarget(
    df,
    target_name,
    filter_col="FILTER",
    filter_select=None,
    target_col="TARGET",
    chi2_col="CHI2_FIT",

    # bornes / seuils (sur chi2 normalisé)
    chi2_min_fig=None,
    chi2_max_fig=None,
    chi2_cut=None,

    # histogramme
    bins_chi2=100,
    density=False,

    # style
    lw=4,

    suptitle=None,

    # affichage
    axs=None,
    figsize=(16, 10),

    # colors
    target_palette=None,   # dict: TARGET -> color
):
    """
    Histogrammes de CHI2_FIT normalisé par la moyenne par TARGET :
        chi2_norm = chi2 / <chi2>_TARGET

    - per_target=False : tous les TARGET superposés
    - per_target=True  : un histogramme par TARGET
    """

    data = df.copy()

    # ----------------------------
    # Filtrage par filtre
    # ----------------------------
    if filter_select is not None:
        data = data[data[filter_col] == filter_select]


    #---------------------------
    # target color
    #--------------------------
    target_color="grey" if target_palette is None else target_palette.get(target_name, "grey")

    # ----------------------------
    # Normalisation par target
    # ----------------------------
    chi2_norm_all = []

    data = data.copy()
    data["_chi2_norm"] = np.nan

    mask = data[target_col] == target_name
    chi2_vals = data.loc[mask, chi2_col].dropna()


    mean_chi2 = chi2_vals.mean()
    data.loc[mask, "_chi2_norm"] = data.loc[mask, chi2_col] / mean_chi2
    chi2_norm_all=data.loc[mask, "_chi2_norm"].dropna()

    # ----------------------------
    # Bins logarithmiques communs
    # ----------------------------
    chi2_bins = np.logspace(
        np.log10(chi2_norm_all.min() if chi2_min_fig is None else chi2_min_fig),
        np.log10(chi2_norm_all.max() if chi2_max_fig is None else chi2_max_fig),
        bins_chi2,
    )

    # ============================================================
    # Cas per_target = True
    # ============================================================
    n_panels = 1


    if axs is None:
        fig, axs = plt.subplots(
            n_panels, 1,
            figsize=(figsize[0], figsize[1] * n_panels),
            constrained_layout=True,
        )
    if n_panels == 1:
        axs = [axs]
    else:
        fig = axs[0].figure
    ax = axs[0]
    sub = data[data[target_col] == target_name]

    ax.hist(
        sub["_chi2_norm"].dropna(),
        bins=chi2_bins,
        histtype="step",
        lw=lw,
        density=density,
        color=target_color
    )

    ax.set_xscale("log")

    if chi2_cut is not None:
        ax.axvline(chi2_cut, ls="-.", c="k")

    ax.set_title(f"{target_name} – normalized CHI2 – Filter: {filter_select}")
    ax.set_xlabel(r"$\chi^2 / \langle \chi^2 \rangle$")
    ax.set_ylabel("Density" if density else "Counts")
    ax.grid(True, alpha=0.3)

    ax.minorticks_on()
    ax.tick_params(axis="both", which="both", top=True, right=True)

    if suptitle:
        fig.suptitle(suptitle, fontsize=16)

    return fig, axs


#-------------------------------------------------------------
def normalize_column_data_bytarget_byfilter(df,target_col,filter_col,feature_col,ext="norm"):
    """
    Docstring pour normalize_data
    :param df: Pandas dataframe
    :param target_col: name of columns target in dataframe
    :param filter_col: name of columns filter in dataframe
    :param feature_col: name of columns feature in dataframe
    :param ext: extension to add to new column name
    :return: dataframe with new normalized feature column
    """

    the_filters = df[filter_col].unique()
    the_targets = df[target_col].unique()
    feature_col_out =f"{feature_col}_{ext}"
    feature_col_mean =f"{feature_col}_mean"

    all_df = []
    df_out =  pd.DataFrame(columns=[target_col ,filter_col,feature_col_mean])

    for f in the_filters:
        for t in the_targets:
            mask = (df[filter_col] == f) & (df[target_col] == t)
            df_data = df[mask]
            mean_data = df_data[feature_col].mean()
            df_data[feature_col_out] = df_data[feature_col]/mean_data
            all_df.append(df_data)
            df_out.loc[len(df_out)] = {target_col: t, filter_col: f, feature_col_mean: mean_data}

    df_merge = pd.concat(all_df)
    df_merge = df_merge.sort_values(by="id", ascending=True)

    return df_merge,df_out
#-----------------------------------------
def plot_chi2_nonorm_histo_by_target(
    df,
    filter_col="FILTER",
    filter_select=None,
    target_col="TARGET",
    chi2_col="CHI2_FIT",

    # bornes / seuils (sur chi2 normalisé)
    chi2_min_fig=None,
    chi2_max_fig=None,
    chi2_cut=None,

    # histogramme
    bins_chi2=100,
    density=False,

    # style
    lw=4,

    suptitle=None,

    # affichage
    per_target=False,
    axs=None,
    figsize=(16, 10),
    tag=None,

    # colors
    target_palette=None,   # dict: TARGET -> color
):
    """
    Histogrammes de CHI2_FIT normalisé par la moyenne par TARGET :
        chi2_norm = chi2 / <chi2>_TARGET

    - per_target=False : tous les TARGET superposés
    - per_target=True  : un histogramme par TARGET
    """

    data = df.copy()
    chi2_col_out = chi2_col + "_nonorm"

    # ----------------------------
    # Filtrage par filtre
    # ----------------------------
    if filter_select is not None:
        data = data[data[filter_col] == filter_select]

    targets = np.sort(data[target_col].unique())
    n_targets = len(targets)

    # ----------------------------
    # Palette de couleurs
    # ----------------------------
    if target_palette is None:
        cmap = plt.get_cmap("tab20" if n_targets <= 20 else "hsv")
        target_palette = {
            t: mcolors.to_hex(cmap(i / n_targets))
            for i, t in enumerate(targets)
        }
    else:
        missing = set(targets) - set(target_palette.keys())
        if missing:
            print(f"Missing colors for targets → defaulting to black: {missing}")
        target_palette = {
            t: target_palette.get(t, "grey") for t in targets
        }

    # ----------------------------
    # Normalisation par target
    # ----------------------------
    chi2_norm_all = []

    data = data.copy()
    data[chi2_col_out] = np.nan

    for t in targets:
        mask = data[target_col] == t
        chi2_vals = data.loc[mask, chi2_col].dropna()

        if len(chi2_vals) == 0:
            continue

        data.loc[mask, chi2_col_out] = data.loc[mask, chi2_col]
        chi2_norm_all.append(data.loc[mask, chi2_col_out].dropna())

    chi2_norm_all = pd.concat(chi2_norm_all)

    # ----------------------------
    # Bins logarithmiques communs
    # ----------------------------
    chi2_bins = np.logspace(
        np.log10(chi2_norm_all.min() if chi2_min_fig is None else chi2_min_fig),
        np.log10(chi2_norm_all.max() if chi2_max_fig is None else chi2_max_fig),
        bins_chi2,
    )

    # ============================================================
    # Cas per_target = False
    # ============================================================
    if not per_target:
        if axs is None:
            fig, ax = plt.subplots(1, 1, figsize=figsize, constrained_layout=True)
        else:
            ax = axs
            fig = ax.figure

        for t in targets:
            sub = data[data[target_col] == t]
            ax.hist(
                sub[chi2_col_out].dropna(),
                bins=chi2_bins,
                histtype="step",
                lw=lw,
                density=density,
                color=target_palette[t],
                label=t,
            )

        ax.set_xscale("log")

        if chi2_cut is not None:
            ax.axvline(chi2_cut, ls="-.", c="k")

        ax.set_xlabel(r"$\chi^2 / \langle \chi^2 \rangle_{\mathrm{TARGET}}$")
        ax.set_ylabel("Density" if density else "Counts")
        ax.set_title(f"Normalized CHI2 histogram – Filter: {filter_select}")
        ax.grid(True, alpha=0.3)

        # ticks partout
        ax.minorticks_on()
        ax.tick_params(axis="both", which="both", top=True, right=True)

        # légende
        handles = [
            plt.Line2D([0], [0], color=target_palette[t], lw=lw)
            for t in targets
        ]
        fig.legend(
            handles,
            targets,
            title="TARGET",
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            ncol=2,
        )

        if suptitle:
            if tag is not None:
                suptitle = f"{suptitle} {tag}"
            fig.suptitle(suptitle, fontsize=16)

    # ============================================================
    # Cas per_target = True
    # ============================================================
    else:
        n_panels = n_targets

        if axs is None:
            fig, axs = plt.subplots(
                n_panels, 1,
                figsize=(figsize[0], figsize[1] * n_panels),
                constrained_layout=True,
            )
            if n_panels == 1:
                axs = [axs]
        else:
            fig = axs[0].figure

        for i, t in enumerate(targets):
            ax = axs[i]
            sub = data[data[target_col] == t]

            ax.hist(
                sub[chi2_col_out].dropna(),
                bins=chi2_bins,
                histtype="step",
                lw=lw,
                density=density,
                color=target_palette[t],
            )

            ax.set_xscale("log")

            if chi2_cut is not None:
                ax.axvline(chi2_cut, ls="-.", c="k")

            ax.set_title(f"{t} – normalized CHI2 – Filter: {filter_select}")
            ax.set_xlabel(r"$\chi^2 / \langle \chi^2 \rangle$")
            ax.set_ylabel("Density" if density else "Counts")
            ax.grid(True, alpha=0.3)

            ax.minorticks_on()
            ax.tick_params(axis="both", which="both", top=True, right=True)

        if suptitle:
            fig.suptitle(suptitle, fontsize=16)

    return fig, axs


#-----------------------------------------
def plot_chi2_nonorm_histo_onetarget(
    df,
    target_name,
    filter_col="FILTER",
    filter_select=None,
    target_col="TARGET",
    chi2_col="CHI2_FIT",

    # bornes / seuils (sur chi2 normalisé)
    chi2_min_fig=None,
    chi2_max_fig=None,
    chi2_cut=None,

    # histogramme
    bins_chi2=100,
    density=False,

    # style
    lw=4,

    suptitle=None,

    # affichage
    axs=None,
    figsize=(16, 10),

    # colors
    target_palette=None,   # dict: TARGET -> color
):
    """
    Histogrammes de CHI2_FIT normalisé par la moyenne par TARGET :
        chi2_norm = chi2 / <chi2>_TARGET

    - per_target=False : tous les TARGET superposés
    - per_target=True  : un histogramme par TARGET
    """

    data = df.copy()
    chi2_col_out = chi2_col + "_nonorm"

    # ----------------------------
    # Filtrage par filtre
    # ----------------------------
    if filter_select is not None:
        data = data[data[filter_col] == filter_select]


    #---------------------------
    # target color
    #--------------------------
    if target_palette is None:
        target_color="grey"
    else:
        target_color = target_palette.get(target_name, "grey")


    # ----------------------------
    # Normalisation par target
    # ----------------------------
    chi2_norm_all = []

    data = data.copy()
    data[chi2_col_out] = np.nan

    mask = data[target_col] == target_name
    chi2_vals = data.loc[mask, chi2_col].dropna()


    data.loc[mask, chi2_col_out] = data.loc[mask, chi2_col]
    chi2_norm_all=data.loc[mask, chi2_col_out].dropna()

    # ----------------------------
    # Bins logarithmiques communs
    # ----------------------------
    chi2_bins = np.logspace(
        np.log10(chi2_norm_all.min() if chi2_min_fig is None else chi2_min_fig),
        np.log10(chi2_norm_all.max() if chi2_max_fig is None else chi2_max_fig),
        bins_chi2,
    )

    # ============================================================
    # Cas per_target = True
    # ============================================================
    n_panels = 1


    if axs is None:
        fig, axs = plt.subplots(
            n_panels, 1,
            figsize=(figsize[0], figsize[1] * n_panels),
            constrained_layout=True,
        )
    if n_panels == 1:
        axs = [axs]
    else:
        fig = axs[0].figure
    ax = axs[0]
    sub = data[data[target_col] == target_name]

    ax.hist(
        sub[chi2_col_out].dropna(),
        bins=chi2_bins,
        histtype="step",
        lw=lw,
        density=density,
        color=target_color
    )

    ax.set_xscale("log")

    if chi2_cut is not None:
        ax.axvline(chi2_cut, ls="-.", c="k")

    ax.set_title(f"{target_name} – normalized CHI2 – Filter: {filter_select}")
    ax.set_xlabel(r"$\chi^2 / \langle \chi^2 \rangle$")
    ax.set_ylabel("Density" if density else "Counts")
    ax.grid(True, alpha=0.3)

    ax.minorticks_on()
    ax.tick_params(axis="both", which="both", top=True, right=True)

    if suptitle:
        fig.suptitle(suptitle, fontsize=16)

    return fig, axs


#-------------------------------------------------------------

def plot_frac_pass_per_param(
    df,
    param,
    target_dict,
    filter_order,
    value_col="frac_pass_all",
    annotate=True,
    suptitle=None,
):
    """_summary_

    Args:
        df (_type_): _description_
        param (_type_): _description_
        target_dict (_type_): _description_
        filter_order (_type_): _description_
        value_col (str, optional): _description_. Defaults to "frac_pass_all".
        annotate (bool, optional): _description_. Defaults to True.

    Returns:
        _type_: _description_
    """

    targets = list(target_dict.keys())
    n_filters = len(filter_order)

    fig, axes = plt.subplots(
        1,
        n_filters,
        figsize=(5 * n_filters, 8),
        sharey=True
    )

    if n_filters == 1:
        axes = [axes]

    for ax, filt in zip(axes, filter_order):

        sub = df[
            (df["param"] == param) &
            (df["FILTER"] == filt) &
            (df["TARGET"].isin(targets))
        ]

        # réindexation propre dans l’ordre voulu
        sub = (
            sub.set_index("TARGET")
               .reindex(targets)
               .reset_index()
        )

        y = np.arange(len(targets))
        values = sub[value_col].values

        bars = ax.barh(
            y,
            values,
            color=[target_dict[t] for t in targets]
        )

        ax.set_yticks(y)
        ax.set_yticklabels(targets,fontsize=18)
        ax.set_xlim(0, 1.05)
        ax.set_title(f"{filt}")

        ax.invert_yaxis()
        ax.grid()

        # Annotation n_pass / n_total
        if annotate:
            for i, (v, n_pass, n_total) in enumerate(
                zip(sub[value_col], sub["n_pass"], sub["n_total"])
            ):

                if pd.notna(n_pass) and pd.notna(n_total):
                    label = f"{int(n_pass)}/{int(n_total)}"
                else:
                    label = ""

                ax.text(
                    v + 0.02 if pd.notna(v) else 0.02,
                    i,
                    label,
                    va="center",
                    fontsize=12,fontweight="bold"
                )
        ax.set_xlabel("Fraction passing all cuts")

    if suptitle:
        fig.suptitle(suptitle, fontsize=20,fontweight="bold")

    fig.tight_layout()
    return fig

#----------------------------------------------------------------------------

def plot_param_hist_per_filter(
    df,
    param,
    target_dict,
    filter_order,
    cuts_dict=None,
    bins=40,
    stacked=False,
    density=False,
    vmin=None,
    vmax=None,
    window_factor=1.2,
    yscale = "lin",
    suptitle = None
):

    targets = list(target_dict.keys())
    n_filters = len(filter_order)

    fig, axes = plt.subplots(
        1,
        n_filters,
        figsize=(5 * n_filters, 4),
        sharey=True
    )

    if n_filters == 1:
        axes = [axes]

    # -------------------------
    # Global plotting range
    # -------------------------
    if vmin is not None and vmax is not None:
        center = 0.5 * (vmin + vmax)
        half_width = 0.5 * (vmax - vmin) * window_factor
        xmin = center - half_width
        xmax = center + half_width
    else:
        xmin = df[param].min()
        xmax = df[param].max()

    bins_edges = np.linspace(xmin, xmax, bins + 1)

    # -------------------------
    # Loop over filters
    # -------------------------
    for ax, filt in zip(axes, filter_order):

        data_list = []
        colors = []
        labels = []

        for target in targets:

            sub = df[
                (df["FILTER"] == filt) &
                (df["TARGET"] == target)
            ]

            values = sub[param].dropna().values

            if len(values) > 0:
                data_list.append(values)
                colors.append(target_dict[target])
                labels.append(target)

        if len(data_list) > 0:
            ax.hist(
                data_list,
                bins=bins_edges,
                range=(xmin, xmax),
                stacked=stacked,
                density=density,
                color=colors,
                alpha=0.8,
                label=labels
            )

        if yscale == "log":
            ax.set_yscale(yscale)


        # -------------------------
        # Filter-specific cuts
        # -------------------------
        if cuts_dict is not None and filt in cuts_dict:

            cutmin = cuts_dict[filt].get("min", None)
            cutmax = cuts_dict[filt].get("max", None)

            if cutmin is not None:
                ax.axvline(cutmin, linestyle="--", linewidth=2,color="r")

            if cutmax is not None:
                ax.axvline(cutmax, linestyle="--", linewidth=2,color="r")

        ax.set_xlim(xmin, xmax)
        ax.set_title(filt)

        if density:
            ax.set_ylabel("Density")
        else:
            ax.set_ylabel("Counts")

        ax.set_xlabel(param)

    #if not stacked:
        #axes[0].legend(fontsize=9)
    if suptitle:
        fig.suptitle(suptitle,fontsize=20,fontweight="bold")

    fig.tight_layout()
    return fig



def plot_exposure_time_intervals(
    df_spec,
    time_col="Time",
    filter_col="FILTER",
    night_col="nightObs",
    filters=("empty", "BG40_65mm_1", "OG550_65mm_1"),
    bins=50,
    figsize=(10, 5),
    DTMIN=0.,
    DTMAX=60.,
    yscale="log"
):
    """Distribution of time difference between exposires in minutes

    Args:
        df_spec (_type_): input dataframe with exposure times and filters
        time_col (str, optional): _description_. Defaults to "Time".
        filter_col (str, optional): _description_. Defaults to "FILTER".
        night_col (str, optional): _description_. Defaults to "nightObs".
        filters (tuple, optional): _description_. Defaults to ("empty", "BG40_65mm_1", "OG550_65mm_1").
        bins (int, optional): _description_. Defaults to 50.
        figsize (tuple, optional): _description_. Defaults to (10, 5).
        DTMIN (_type_, optional): _description_. Defaults to 0..
        DTMAX (_type_, optional): _description_. Defaults to 60..
        yscale (str, optional): _description_. Defaults to "log".

    Raises:
        ValueError: _description_
        ValueError: _description_
    """

    df = df_spec.copy()
    df[time_col] = pd.to_datetime(
        df[time_col], utc=True, errors="coerce"
    )

    df = df.dropna(subset=[time_col, night_col])

    if DTMAX <= DTMIN:
        raise ValueError("DTMAX must be greater than DTMIN.")

    if yscale not in ("linear", "log"):
        raise ValueError("yscale doit être 'linear' ou 'log'.")

    # --------------------------------------------------
    # 1. All filters: consecutive exposures, whatever
    #    the filter
    # --------------------------------------------------

    df_all = df.sort_values([night_col, time_col]).copy()

    #convert time difference to minutes
    df_all["delta_t_min"] = (
        df_all.groupby(night_col)[time_col]
        .diff()
        .dt.total_seconds() / 60.
    )

    df_all = df_all[
        (df_all["delta_t_min"] > 0)
        & (df_all["delta_t_min"] >= DTMIN)
        & (df_all["delta_t_min"] <= DTMAX)
    ].copy()

    # --------------------------------------------------
    # 2. Individual filters
    # --------------------------------------------------

    df_filter = df.dropna(subset=[filter_col]).copy()

    df_filter = df_filter.sort_values(
        [filter_col, night_col, time_col]
    )

    df_filter["delta_t_min"] = (
        df_filter.groupby([filter_col, night_col])[time_col]
        .diff()
        .dt.total_seconds() / 60.
    )

    df_filter = df_filter[
        df_filter[filter_col].isin(filters)
        & (df_filter["delta_t_min"] > 0)
        & (df_filter["delta_t_min"] >= DTMIN)
        & (df_filter["delta_t_min"] <= DTMAX)
    ].copy()

    # --------------------------------------------------
    # 3. Plot
    # --------------------------------------------------

    bin_edges = np.linspace(DTMIN, DTMAX, bins + 1)


    colors = {
        "empty": "#777777",       # Gris neutre
        "BG40_65mm_1": "#2676C9", # Bleu spectral
        "OG550_65mm_1": "#E34A33" # Rouge-orangé spectral
    }

    fig, ax = plt.subplots(figsize=figsize)

    # Global histogram: all filters together
    values_all = df_all["delta_t_min"].values

    if len(values_all) > 0:

        mean_all = np.mean(values_all)
        median_all = np.median(values_all)

        label_all = (
            f"All filters (N={len(values_all)})\n"
            f"  Mean = {mean_all:.2f} min\n"
            f"  Median = {median_all:.2f} min"
        )

        ax.hist(
            values_all,
            bins=bin_edges,
            histtype="step",
            color="black",
            linewidth=2.2,
            label=label_all,
            zorder=5
        )

        ax.axvline(
            median_all, color="black",
            linestyle=":", linewidth=2.0
        )

    # Individual filter histograms
    for f in filters:

        values = df_filter.loc[
            df_filter[filter_col] == f,
            "delta_t_min"
        ].values

        if len(values) == 0:
            continue

        mean_dt = np.mean(values)
        median_dt = np.median(values)

        label = (
            f"{f} (N={len(values)})\n"
            f"  Mean = {mean_dt:.2f} min\n"
            f"  Median = {median_dt:.2f} min"
        )

        ax.hist(
            values,
            bins=bin_edges,
            color=colors[f],
            alpha=0.35,
            edgecolor=colors[f],
            linewidth=1.2,
            label=label
        )

        ax.axvline(
            median_dt,
            color=colors[f],
            linestyle=":",
            linewidth=1.6
        )

    ax.set_xlim(DTMIN, DTMAX)
    ax.set_yscale(yscale)

    ax.set_xlabel(
        "Time difference between consecutive exposures [min]",
        fontsize=12
    )
    ax.set_ylabel("Number of exposure intervals", fontsize=12)

    ax.set_title(
        "Time intervals between consecutive exposures",
        fontsize=13
    )

    ax.legend(fontsize=9, frameon=True,loc="upper right",ncols=2)
    ax.grid(alpha=0.2, which="both")

    plt.tight_layout()
#    plt.show()

    return fig, ax, df_all, df_filter
