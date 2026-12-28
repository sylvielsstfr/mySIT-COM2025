"""Plot functions for PWV functions."""

# install with "pip install --user -e . "

from pprint import pprint

import matplotlib.colors as mcolors
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.dates import DateFormatter
from matplotlib.lines import Line2D
from pandas.api.types import is_datetime64_any_dtype

FILTER_COLORS = {
    "empty"       : "tab:gray",
    "BG40_65mm_1" : "blue",
    "OG550_65mm_1": "red",
    "FELH0600"    : "orange",
}

DEFAULT_FILTER_COLOR = "purple"
DEFAULT_TARGET_COLOR ="lightgrey"
FILTER_MARKERS = {
    "empty"        : "o",
    "BG40_65mm_1"  : "^",
    "OG550_65mm_1" : "x",
    "FELH0600"     : "s",
}
DEFAULT_FILTER_MARKER = "."

LSST_FILTERS_ORDER = ["u", "g", "r", "i", "z", "y"]

LSST_FILTER_COLORS = {
    "u": "tab:blue",
    "g":  "tab:green",
    "r": "tab:red",
    "i": "tab:orange",
    "z": "tab:gray",
    "y": "black"
}
LSST_FILTER_COLORS = {
    "u": "#4DA6FF",  # bright blue
    "g": "#2ECC71",  # bright green
    "r": "#FF4D4D",  # bright red
    "i": "#FF9F1A",  # bright orange
    "z": "#9B59B6",  # bright purple
    "y": "#34495E",  # dark steel (lisible sur fond blanc)
}

MERRA_COLOR="darkblue"

TARGETTYPE_COLORS = {"gaia": "red","calspec":"blue"}

def get_filter_color(filter_name):
    return FILTER_COLORS.get(filter_name, DEFAULT_FILTER_COLOR)

date_Format = DateFormatter("%y-%m-%d")


#------------------------------------------------------
# Functions called from PWV 01_ExploreHoloQuality.ipynb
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
    palette=None,
    figsize=(20,12)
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
        fig, ax = plt.subplots(figsize=figsize)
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


        ax_dccd.set_ylabel(dccd_col)
        ax_dccd.set_xlabel(time_col)
        ax_dccd.set_title(f"{dccd_col} vs {time_col} – Filter: {filter_select}")
        ax_dccd.xaxis.set_major_formatter(date_form)
        ax_dccd.grid(True, alpha=0.3)
        plt.setp(ax_dccd.get_xticklabels(), rotation=45, ha="right")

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


        ax_chi2.set_ylabel(chi2_col)
        ax_chi2.set_xlabel(time_col)
        ax_chi2.set_title(f"{chi2_col} vs {time_col} – Filter: {filter_select}")
        ax_chi2.xaxis.set_major_formatter(date_form)
        ax_chi2.grid(True, alpha=0.3)
        plt.setp(ax_chi2.get_xticklabels(), rotation=45, ha="right")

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



            ax_dccd.set_ylabel(dccd_col)
            ax_dccd.set_xlabel(t)
            ax_dccd.set_title(f"{t} – {dccd_col} vs {time_col} – Filter: {filter_select}")
            ax_dccd.xaxis.set_major_formatter(date_form)
            ax_dccd.grid(True, alpha=0.3)
            plt.setp(ax_dccd.get_xticklabels(), rotation=45, ha="right")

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

            ax_chi2.set_ylabel(chi2_col)
            ax_chi2.set_xlabel(time_col)
            ax_chi2.set_title(f"{t} – {chi2_col} vs {time_col} – Filter: {filter_select}")
            ax_chi2.xaxis.set_major_formatter(date_form)
            ax_chi2.grid(True, alpha=0.3)
            plt.setp(ax_chi2.get_xticklabels(), rotation=45, ha="right")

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

        ax_dccd.set_xlabel(dccd_col)
        ax_dccd.set_ylabel("Density" if density else "Counts")
        ax_dccd.set_title(f"{dccd_col} histogram – Filter: {filter_select}")
        ax_dccd.grid(True, alpha=0.3)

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

        ax_chi2.set_xlabel(chi2_col)
        ax_chi2.set_ylabel("Density" if density else "Counts")
        ax_chi2.set_title(f"{chi2_col} histogram – Filter: {filter_select}")
        ax_chi2.grid(True, alpha=0.3)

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

            ax_chi2.set_title(f"{t} – {chi2_col} – Filter: {filter_select}")
            ax_chi2.set_xlabel(chi2_col)
            ax_chi2.set_ylabel("Density" if density else "Counts")
            ax_chi2.grid(True, alpha=0.3)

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


        ax_dccd.set_ylabel(dccd_col)
        ax_dccd.set_xlabel(time_col)
        ax_dccd.set_title(f"{dccd_col} vs {time_col} – Filter: {filter_select}")
        ax_dccd.xaxis.set_major_formatter(date_form)
        ax_dccd.grid(True, alpha=0.3)
        plt.setp(ax_dccd.get_xticklabels(), rotation=45, ha="right")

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


        ax_chi2.set_ylabel(chi2_col)
        ax_chi2.set_xlabel(t)
        ax_chi2.set_title(f"{chi2_col} vs {time_col} – Filter: {filter_select}")
        ax_chi2.xaxis.set_major_formatter(date_form)
        ax_chi2.grid(True, alpha=0.3)
        plt.setp(ax_chi2.get_xticklabels(), rotation=45, ha="right")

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



            ax_dccd.set_ylabel(dccd_col)
            ax_dccd.set_xlabel(time_col)
            ax_dccd.set_title(f"{t} – {dccd_col} vs {time_col} – Filter: {filter_select}")
            ax_dccd.xaxis.set_major_formatter(date_form)
            ax_dccd.grid(True, alpha=0.3)
            plt.setp(ax_dccd.get_xticklabels(), rotation=45, ha="right")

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

            ax_chi2.set_ylabel(chi2_col)
            ax_chi2.set_xlabel(time_col)
            ax_chi2.set_title(f"{t} – {chi2_col} vs {time_col} – Filter: {filter_select}")
            ax_chi2.xaxis.set_major_formatter(date_form)
            ax_chi2.grid(True, alpha=0.3)
            plt.setp(ax_chi2.get_xticklabels(), rotation=45, ha="right")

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

        ax_dccd.set_xlabel(dccd_col)
        ax_dccd.set_ylabel("Density" if density else "Counts")
        ax_dccd.set_title(f"{dccd_col} histogram – Filter: {filter_select}")
        ax_dccd.grid(True, alpha=0.3)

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

        ax_chi2.set_xlabel(chi2_col)
        ax_chi2.set_ylabel("Density" if density else "Counts")
        ax_chi2.set_title(f"{chi2_col} histogram – Filter: {filter_select}")
        ax_chi2.grid(True, alpha=0.3)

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

            ax_dccd.set_title(f"{t} – {dccd_col} – Filter: {filter_select}")
            ax_dccd.set_xlabel(dccd_col)
            ax_dccd.set_ylabel("Density" if density else "Counts")
            ax_dccd.grid(True, alpha=0.3)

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

            ax_chi2.set_title(f"{t} – {chi2_col} – Filter: {filter_select}")
            ax_chi2.set_xlabel(chi2_col)
            ax_chi2.set_ylabel("Density" if density else "Counts")
            ax_chi2.grid(True, alpha=0.3)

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

        ax_dccd.set_xlabel(dccd_col)
        ax_dccd.set_ylabel("Counts" if not density else "Density")
        ax_dccd.set_title(f"{dccd_col} histogram – Filter: {filter_select}")
        ax_dccd.grid(True, alpha=0.3)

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

        ax_chi2.set_xlabel(chi2_col)
        ax_chi2.set_ylabel("Counts" if not density else "Density")
        ax_chi2.set_title(f"{chi2_col} histogram – Filter: {filter_select}")
        ax_chi2.grid(True, alpha=0.3)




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

            ax_dccd.set_title(f"{t} – {dccd_col}")
            ax_dccd.set_xlabel(dccd_col)
            ax_dccd.set_ylabel("Counts" if not density else "Density")
            ax_dccd.grid(True, alpha=0.3)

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

            ax_chi2.set_title(f"{t} – {chi2_col}")
            ax_chi2.set_xlabel(chi2_col)
            ax_chi2.set_ylabel("Counts" if not density else "Density")
            ax_chi2.grid(True, alpha=0.3)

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
    return fig, axs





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

            ax.minorticks_on()

            # ----------------------------
            # Labels
            # ----------------------------
            ax.set_xlabel(param)
            #if i == n_params - 1:
            #    ax.set_xlabel(param)
            #else:
            #    ax.set_xticklabels([])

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

    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("Time since start [days]")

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


    if zoomdiff is not None:
        ax.set_ylim(zoomdiff[0],zoomdiff[1])

    fig.autofmt_xdate()
    fig.tight_layout()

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

    import matplotlib.pyplot as plt
    import numpy as np
    from pandas.api.types import is_datetime64_any_dtype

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


    if zoomrange is not None:
        ax.set_ylim(zoomrange[0],zoomrange[1])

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
        right=True,
        labelleft=True,
        labelright=True, # # optional: set True if you want right ticks too
    )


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

    if zoomrange is not None:
        ax.set_ylim(zoomrange)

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
        right=True,
        labelleft=True,
        labelright=True, # o   # optional: set True if you want right ticks too
    )

    fig.autofmt_xdate()
    fig.tight_layout()

    return fig, ax


#--------------------------------------------------------
#----------------
def plot_atmparam_vs_time(
    df,
    time_col,
    filter_col,
    param_col,
    param_err_col = None,
    # thresholds / bounds
    param_min_fig=None,
    param_max_fig=None,
    param_min_cut=None,
    param_max_cut=None,

    title_param = None,

    # display
    marker="+",
    lw=1.5,
    alpha=0.5,

    # datetime
    date_format="%y-%m-%d",

    # titres
    suptitle=None,

    # axes externes
    axs = None,
    figsize=(18, 6),
):
    """
    Trace param_col vs time

    Parameters
    ----------
    axs : tuple(matplotlib.axes.Axes), optional
        (ax1, ax2) créés à l'extérieur. Si None, la figure est créée ici.
    """

    if title_param is None:
        title_param=f"{param_col} vs time"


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
        fig, ax = plt.subplots(1, 1, figsize=figsize)
    else:
        ax = axs
        fig = ax.figure


    # ----------------------------
    # Plot per filter
    # ----------------------------

    filters = data[filter_col].unique()

    for f in filters:
        sub = data[data[filter_col] == f]

        if param_err_col == None:

            sc= ax.scatter(
                sub[time_col],
                sub[param_col],
                color=get_filter_color(f),  # <- couleur fixe
                marker=marker,
                lw=lw,
                alpha=alpha,
                label=f  # pour la légende
            )
        else:
            ax.errorbar(
                sub[time_col],
                sub[param_col],
                yerr=sub[param_err_col],
                fmt=marker,
                color=get_filter_color(f),
                elinewidth=lw,
                capsize=0,
                alpha=alpha,
                label=f,
            )


    ax.legend(title=filter_col, ncol=len(filters))



    if param_min_fig is not None and param_max_fig is not None:
        ax.set_ylim(param_min_fig, param_max_fig)

    if param_min_cut is not None:
        ax.axhline(param_min_cut, ls="-.", c="k")
    if param_max_cut is not None:
        ax.axhline(param_max_cut, ls="-.", c="k")

    # ----------------------------
    # Labels, grid
    # ----------------------------


    #handles, _ = sc1.legend_elements(prop="colors", alpha=alpha)
    #ax1.legend(
    #    handles,
    #    filter_labels,
    #    title=filter_col,
    #    ncols=len(filter_labels),
    #)

    ax.set_ylabel(f"{param_col}")
    ax.set_title(title_param)
    ax.grid(True, alpha=0.3)


    # ----------------------------
    # Time axis
    # ----------------------------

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
        right=True,
        labelleft=True,
        labelright=True, # o   # optional: set True if you want right ticks too
    )

    # ----------------------------
    # Global title
    # ----------------------------

    if suptitle:
        fig.suptitle(suptitle)

    if ax is None:
        fig.tight_layout()

    return fig, ax

#--------------------


def plot_atmparam_diff_vs_time(
    df,
    time_col,
    filter_col,
    param1_col,
    param2_col,
    param1_err_col=None,
    param2_err_col=None,

    # thresholds / bounds
    param_min_fig=None,
    param_max_fig=None,
    param_min_cut=None,
    param_max_cut=None,

    title_param=None,

    # display
    marker="+",
    lw=1.5,
    alpha=0.5,

    # datetime
    date_format="%y-%m-%d",

    # titles
    suptitle=None,

    # external axes
    axs=None,
    figsize=(18, 6),
):
    """
    Plot (param1 - param2) vs time with optional error propagation.

    Error propagation:
        sigma = sqrt(sigma1^2 + sigma2^2)
        only if both error columns are provided.
    """

    if title_param is None:
        title_param = f"{param1_col} − {param2_col} vs time"

    data = df.copy()

    # ----------------------------
    # Datetime handling (robust)
    # ----------------------------
    if is_datetime64_any_dtype(data[time_col]):
        try:
            data[time_col] = data[time_col].dt.tz_convert(None)
        except TypeError:
            pass

    # ----------------------------
    # Compute difference
    # ----------------------------
    data["_param_diff"] = data[param1_col] - data[param2_col]

    use_errors = (param1_err_col is not None) and (param2_err_col is not None)

    if use_errors:
        data["_param_diff_err"] = np.sqrt(
            data[param1_err_col] ** 2 + data[param2_err_col] ** 2
        )

    # Drop NaNs
    cols = [time_col, filter_col, "_param_diff"]
    if use_errors:
        cols.append("_param_diff_err")

    data = data[cols].dropna()

    date_form = DateFormatter(date_format)

    # ----------------------------
    # Axes
    # ----------------------------
    if axs is None:
        fig, ax = plt.subplots(1, 1, figsize=figsize)
    else:
        ax = axs
        fig = ax.figure

    # ----------------------------
    # Plot per filter
    # ----------------------------
    filters = data[filter_col].unique()

    for f in filters:
        sub = data[data[filter_col] == f]

        if use_errors:
            ax.errorbar(
                sub[time_col],
                sub["_param_diff"],
                yerr=sub["_param_diff_err"],
                fmt=marker,
                color=get_filter_color(f),
                elinewidth=lw,
                capsize=0,
                alpha=alpha,
                label=f,
            )
        else:
            ax.scatter(
                sub[time_col],
                sub["_param_diff"],
                color=get_filter_color(f),
                marker=marker,
                lw=lw,
                alpha=alpha,
                label=f,
            )

    ax.legend(title=filter_col, ncol=len(filters))

    # ----------------------------
    # Y-axis limits and cuts
    # ----------------------------
    if param_min_fig is not None and param_max_fig is not None:
        ax.set_ylim(param_min_fig, param_max_fig)

    if param_min_cut is not None:
        ax.axhline(param_min_cut, ls="-.", c="k")
    if param_max_cut is not None:
        ax.axhline(param_max_cut, ls="-.", c="k")

    # ----------------------------
    # Labels, grid
    # ----------------------------
    ax.set_ylabel(f"{param1_col} − {param2_col}")
    ax.set_title(title_param)
    ax.grid(True, alpha=0.3)

    # ----------------------------
    # Time axis
    # ----------------------------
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
        right=True,
        labelleft=True,
        labelright=True, # optional: set True if you want right ticks too
    )


    # ----------------------------
    # Global title
    # ----------------------------
    if suptitle:
        fig.suptitle(suptitle)

    fig.tight_layout()

    return fig, ax


#------------------------------------------------------------------------------------------------
def plot_atmparam_hist_per_filter(
    df,
    filter_col,
    param_col,
    param_range,

    # histogram control
    bins=50,
    density=True,
    hist_alpha=0.4,

    # x-axis limits
    param_min_fig=None,
    param_max_fig=None,

    title_param=None,
    suptitle=None,

    axs=None,
    figsize=(10, 6),
):
    """
    Plot histograms of param on the same panel, per filter.

    For each filter, statistics are computed:
        - mean
        - standard deviation
        - robust sigma from IQR
    """

    if title_param is None:
        title_param = f"Histogram of {param_col}"

    data = df.copy()

    # ----------------------------
    # data to plot
    # ----------------------------
    data["_param"] = data[param_col]
    data = data[[filter_col, "_param"]].dropna()

    # ----------------------------
    # Axes
    # ----------------------------
    if axs is None:
        fig, ax = plt.subplots(1, 1, figsize=figsize)
    else:
        ax = axs
        fig = ax.figure

    filters = data[filter_col].unique()

    # Vertical placement for text
    y_text = 0.95
    dy = 0.25

    # ----------------------------
    # Plot per filter
    # ----------------------------
    for i, f in enumerate(filters):
        sub = data[data[filter_col] == f]["_param"].values
        color = get_filter_color(f)

        # Histogram
        ax.hist(
            sub,
            bins=bins,
            range=param_range,
            density=density,
            alpha=hist_alpha,
            color=color,
            label=f,
        )

        # ----------------------------
        # Statistics
        # ----------------------------
        mean = np.mean(sub)
        median = np.median(sub)
        std = np.std(sub, ddof=1)

        q25, q75 = np.percentile(sub, [25, 75])
        std_iqr = (q75 - q25) / 1.349

         # MAD-based sigma
        mad = np.median(np.abs(sub - median))
        std_mad = 1.4826 * mad



        text = (
            f"{f}\n"
            f"μ = {mean:.3g}\n"
            f"med = {median:.3g}\n"
            f"σ = {std:.3g}\n"
            f"σ(IQR) = {std_iqr:.3g}\n"
            f"σ(MAD) = {std_mad:.3g}"
        )

        ax.text(
            1.02,
            y_text - i * dy,
            text,
            transform=ax.transAxes,
            color=color,
            fontsize=10,
            verticalalignment="top",
            ha="left",
            bbox=dict(facecolor="white", alpha=0.6, edgecolor=color),
        )

    # ----------------------------
    # Axes cosmetics
    # ----------------------------
    if param_min_fig is not None and param_max_fig is not None:
        ax.set_xlim(param_min_fig, param_max_fig)

    ax.set_xlabel(f"{param_col}")
    ax.set_ylabel("Density" if density else "Counts")
    ax.set_title(title_param)
    ax.grid(True, alpha=0.3)

    ax.legend(title=filter_col)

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


    if suptitle:
        fig.suptitle(suptitle)

    #fig.tight_layout()
    fig.tight_layout(rect=[0, 0, 0.8, 1])


    return fig, ax
#------------------------------------------------------------------------------
def plot_atmparam_diff_hist_per_filter(
    df,
    filter_col,
    param1_col,
    param2_col,
    paramdiff_range,

    # histogram control
    bins=50,
    density=True,
    hist_alpha=0.4,

    # x-axis limits
    param_min_fig=None,
    param_max_fig=None,

    title_param=None,
    suptitle=None,

    axs=None,
    figsize=(10, 6),
):
    """
    Plot histograms of (param1 - param2) on the same panel, per filter.

    For each filter, statistics are computed:
        - mean
        - standard deviation
        - robust sigma from IQR
    """

    if title_param is None:
        title_param = f"Histogram of {param1_col} − {param2_col}"

    data = df.copy()

    # ----------------------------
    # Compute difference
    # ----------------------------
    data["_param_diff"] = data[param1_col] - data[param2_col]
    data = data[[filter_col, "_param_diff"]].dropna()

    # ----------------------------
    # Axes
    # ----------------------------
    if axs is None:
        fig, ax = plt.subplots(1, 1, figsize=figsize)
    else:
        ax = axs
        fig = ax.figure

    filters = data[filter_col].unique()

    # Vertical placement for text
    y_text = 0.95
    dy = 0.2

    # ----------------------------
    # Plot per filter
    # ----------------------------
    for i, f in enumerate(filters):
        sub = data[data[filter_col] == f]["_param_diff"].values
        color = get_filter_color(f)

        # Histogram
        ax.hist(
            sub,
            bins=bins,
            range=paramdiff_range,
            density=density,
            alpha=hist_alpha,
            color=color,
            label=f,
        )

        # ----------------------------
        # Statistics
        # ----------------------------
        mean = np.mean(sub)
        std = np.std(sub, ddof=1)

        q25, q75 = np.percentile(sub, [25, 75])
        std_iqr = (q75 - q25) / 1.349

         # MAD-based sigma
        median = np.median(sub)
        mad = np.median(np.abs(sub - median))
        std_mad = 1.4826 * mad

        #text = (
        #    f"{f}\n"
        #    f"μ = {mean:.3g}\n"
        #    f"σ = {std:.3g}\n"
        #    f"σ(IQR) = {std_iqr:.3g}"
        #)
        text = (
            f"{f}\n"
            f"μ = {mean:.3g}\n"
            f"σ = {std:.3g}\n"
            f"σ(IQR) = {std_iqr:.3g}\n"
            f"σ(MAD) = {std_mad:.3g}"
        )

        ax.text(
            1.02,
            y_text - i * dy,
            text,
            transform=ax.transAxes,
            color=color,
            fontsize=10,
            verticalalignment="top",
            ha="left",
            bbox=dict(facecolor="white", alpha=0.6, edgecolor=color),
        )

    # ----------------------------
    # Axes cosmetics
    # ----------------------------
    if param_min_fig is not None and param_max_fig is not None:
        ax.set_xlim(param_min_fig, param_max_fig)

    ax.set_xlabel(f"{param1_col} − {param2_col}")
    ax.set_ylabel("Density" if density else "Counts")
    ax.set_title(title_param)
    ax.grid(True, alpha=0.3)

    ax.legend(title=filter_col)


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

    if suptitle:
        fig.suptitle(suptitle)

    #fig.tight_layout()
    fig.tight_layout(rect=[0, 0, 0.8, 1])


    return fig, ax

#---------------------------------------------------------------
def decode_physical_filter(x):
    if isinstance(x, bytes):
        return x.decode("utf-8")
    if isinstance(x, str) and x.startswith("b'"):
        return x[2:-1]          # "b'i_39'" → "i_39"
    return x

def normalize_physical_filter(x):
    if pd.isna(x):
        return np.nan

    # bytes réels
    if isinstance(x, (bytes, bytearray)):
        x = x.decode("utf-8")

    # string représentant des bytes : "b'i_39'"
    if isinstance(x, str):
        x = x.strip()
        if x.startswith("b'") and x.endswith("'"):
            x = x[2:-1]

    return x
#---------------------------------------------------------------
def plotcompare_atmparam_fgcm_vs_time(
    df,
    df_fgcm,
    time_col,
    filter_col,
    param_col,
    time_fgcm_col,
    filter_fgcm_col,
    param_fgcm_col,
    param_err_col = None,
    # thresholds / bounds
    param_min_fig=None,
    param_max_fig=None,
    param_min_cut=None,
    param_max_cut=None,

    title_param = None,

    # display
    marker="+",
    lw=1.5,
    alpha=0.5,
    marker_fgcm="o",

    # datetime
    date_format="%y-%m-%d",

    # titres
    suptitle=None,

    # axes externes
    axs = None,
    figsize=(18, 6),
    ):
    """_summary_

    Args:
        df (_type_): _description_
        df_fgcm (_type_): _description_
        time_col (_type_): _description_
        filter_col (_type_): _description_
        param_col (_type_): _description_
        time_fgcm_col (_type_): _description_
        filter_fgcm_col (_type_): _description_
        param_fgcm_col (_type_): _description_
        param_err_col (_type_, optional): _description_. Defaults to None.
        param_min_fig (_type_, optional): _description_. Defaults to None.
        param_max_fig (_type_, optional): _description_. Defaults to None.
        param_min_cut (_type_, optional): _description_. Defaults to None.
        param_max_cut (_type_, optional): _description_. Defaults to None.
        title_param (_type_, optional): _description_. Defaults to None.
        marker (str, optional): _description_. Defaults to "+".
        lw (float, optional): _description_. Defaults to 1.5.
        alpha (float, optional): _description_. Defaults to 0.5.
        marker_fgcm (str, optional): _description_. Defaults to "o".
        date_format (str, optional): _description_. Defaults to "%y-%m-%d".
        suptitle (_type_, optional): _description_. Defaults to None.
        axs (_type_, optional): _description_. Defaults to None.
        figsize (tuple, optional): _description_. Defaults to (18, 6).

    Returns:
        _type_: _description_
    """



    if title_param is None:
        title_param=f"{param_col} vs time"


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
        fig, ax = plt.subplots(1, 1, figsize=figsize,layout="constrained")
    else:
        ax = axs
        fig = ax.figure

    # ----------------------------
    # Plot per filter in Auxtel
    # ----------------------------

    filters = data[filter_col].unique()

    #loop on filters for Auxtel
    for f in filters:
        sub = data[data[filter_col] == f]

        if param_err_col == None:

            sc= ax.scatter(
                sub[time_col],
                sub[param_col],
                color=get_filter_color(f),  # <- couleur fixe
                marker=marker,
                lw=lw,
                alpha=alpha,
                label=f  # pour la légende
            )
        else:
            ax.errorbar(
                sub[time_col],
                sub[param_col],
                yerr=sub[param_err_col],
                fmt=marker,
                color=get_filter_color(f),
                elinewidth=lw,
                capsize=0,
                alpha=alpha,
                label=f,
            )



    if param_min_fig is not None and param_max_fig is not None:
        ax.set_ylim(param_min_fig, param_max_fig)

    if param_min_cut is not None:
        ax.axhline(param_min_cut, ls="-.", c="k")
    if param_max_cut is not None:
        ax.axhline(param_max_cut, ls="-.", c="k")



    ax.set_ylabel(f"{param_col}")
    ax.set_title(title_param)
    ax.grid(True, alpha=0.3)


    # ----------------------------
    # Time axis
    # ----------------------------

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
            right=True,
            labelleft=True,
            labelright=True, # o   # optional: set True if you want right ticks too
    )


    # ----------------------------
    # FGCM preprocessing
    # ----------------------------
    dfg = df_fgcm.copy()

    dfg["_time"] = pd.to_datetime(dfg[time_fgcm_col]).dt.tz_localize(None)
    dfg["_val"]  = pd.to_numeric(dfg[param_fgcm_col], errors="coerce")

    dfg["_physicalFilter"] = dfg[filter_fgcm_col].apply(normalize_physical_filter)

    dfg["_filter"] = (
        dfg["_physicalFilter"]
        .astype(str)
        .str.extract(r"^([ugrizy])")
    )

    #print("FGCM filters decoded:", dfg["_physicalFilter"].unique())
    #print("FGCM photometric filters:", dfg["_filter"].value_counts())

    dfg = dfg[dfg["_filter"].notna() & np.isfinite(dfg["_val"])]

    # ----------------------------
    # Plot FGCM
    # ----------------------------
    for f in LSST_FILTERS_ORDER:
        sub = dfg[dfg["_filter"] == f]

        if sub.empty:
            print(f"Warning: no valid FGCM data for filter {f}")
            continue
        ax.scatter(
            sub["_time"],
            sub["_val"],
            marker=marker_fgcm,
            s=35,
            alpha=1.0,
            color=LSST_FILTER_COLORS[f],
            edgecolor=LSST_FILTER_COLORS[f],
            linewidths=0.4,
            zorder=5,
            label=f"FGCM {f}",
        )




    #---------------------------------
    # legend
    #-----------------------------------------------
    ax.legend(title=filter_col, ncol=len(filters),loc="upper left",fontsize=12)
    # ----------------------------
    # Global title
    # ----------------------------

    if suptitle:
        fig.suptitle(suptitle)


    fig.tight_layout()

    return fig, ax

    #--------------------

#---------------------------------------------------------------
def plotcompare_atmparam_merra_vs_time(
    df,
    df_merra,
    time_col,
    filter_col,
    param_col,
    time_merra_col,
    param_merra_col,
    param_err_col = None,
    # thresholds / bounds
    param_min_fig=None,
    param_max_fig=None,
    param_min_cut=None,
    param_max_cut=None,

    title_param = None,

    # display
    marker="+",
    lw=1.5,
    alpha=0.5,
    marker_merra=".",

    # datetime
    date_format="%y-%m-%d",

    # titres
    suptitle=None,

    # axes externes
    axs = None,
    figsize=(18, 6),
    ):
    """_summary_

    Args:
        df (_type_): _description_
        df_merra (_type_): _description_
        time_col (_type_): _description_
        filter_col (_type_): _description_
        param_col (_type_): _description_
        time_merra_col (_type_): _description_
        param_merra_col (_type_): _description_
        param_err_col (_type_, optional): _description_. Defaults to None.
        param_min_fig (_type_, optional): _description_. Defaults to None.
        param_max_fig (_type_, optional): _description_. Defaults to None.
        param_min_cut (_type_, optional): _description_. Defaults to None.
        param_max_cut (_type_, optional): _description_. Defaults to None.
        title_param (_type_, optional): _description_. Defaults to None.
        marker (str, optional): _description_. Defaults to "+".
        lw (float, optional): _description_. Defaults to 1.5.
        alpha (float, optional): _description_. Defaults to 0.5.
        marker_fgcm (str, optional): _description_. Defaults to "o".
        date_format (str, optional): _description_. Defaults to "%y-%m-%d".
        suptitle (_type_, optional): _description_. Defaults to None.
        axs (_type_, optional): _description_. Defaults to None.
        figsize (tuple, optional): _description_. Defaults to (18, 6).

    Returns:
        _type_: _description_
    """



    if title_param is None:
        title_param=f"{param_col} vs time"


    data = df.copy()

    DT = pd.Timedelta(minutes=7*24*60)
    TMIN  = df["Time"].min()-DT
    TMAX  = df["Time"].max()+DT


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
        fig, ax = plt.subplots(1, 1, figsize=figsize)
    else:
        ax = axs
        fig = ax.figure

    # ----------------------------
    # Plot per filter in Auxtel
    # ----------------------------

    filters = data[filter_col].unique()

    #loop on filters for Auxtel
    for f in filters:
        sub = data[data[filter_col] == f]

        if param_err_col is None:

            ax.scatter(
                sub[time_col],
                sub[param_col],
                color=get_filter_color(f),  # <- couleur fixe
                marker=marker,
                lw=lw,
                alpha=alpha,
                label=f  # pour la légende
            )
        else:
            ax.errorbar(
                sub[time_col],
                sub[param_col],
                yerr=sub[param_err_col],
                fmt=marker,
                color=get_filter_color(f),
                elinewidth=lw,
                capsize=0,
                alpha=alpha,
                label=f,
            )



    if param_min_fig is not None and param_max_fig is not None:
        ax.set_ylim(param_min_fig, param_max_fig)

    if param_min_cut is not None:
        ax.axhline(param_min_cut, ls="-.", c="k")
    if param_max_cut is not None:
        ax.axhline(param_max_cut, ls="-.", c="k")



    ax.set_ylabel(f"{param_col}")
    ax.set_title(title_param)
    ax.grid(True, alpha=0.3)


    # ----------------------------
    # Time axis
    # ----------------------------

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
            right=True,
            labelleft=True,
            labelright=True, # o   # optional: set True if you want right ticks too
    )


    # ----------------------------
    # MERRA preprocessing
    # ----------------------------
    dfm = df_merra.copy()

    dfm["_time"] = pd.to_datetime(dfm[time_merra_col]).dt.tz_localize(None)
    dfm["_val"]  = pd.to_numeric(dfm[param_merra_col], errors="coerce")


    # ----------------------------
    # Plot MERRA
    # ----------------------------

    ax.scatter(
            dfm["_time"],
            dfm["_val"],
            marker=marker_merra,
            s=10,
            alpha=1.0,
            color=MERRA_COLOR,
            edgecolor=MERRA_COLOR,
            #linewidths=0.2,
            zorder=1,
            #label=f"MERRA {f}",
        )
    ax.plot(
            dfm["_time"],
            dfm["_val"],
            alpha=1.0,
            color=MERRA_COLOR,
            linewidth=0.5,
            zorder=1,
            label="MERRA",
        )


    ax.set_xlim(TMIN, TMAX)
    #---------------------------------
    # legend
    #-----------------------------------------------
    ax.legend(title=filter_col, ncol=len(filters),loc="upper left",fontsize=12)
    # ----------------------------
    # Global title
    # ----------------------------

    if suptitle:
        fig.suptitle(suptitle)


    fig.tight_layout()

    return fig, ax

 #--------------------
def plot_atmparam_vs_time_byfilter_bytarget(
    df,
    time_col,
    filter_col,
    param_col,
    target_col="TARGET",
    param_err_col=None,

    # mappings
    target_color_map=None,
    filter_marker_map=None,

    # thresholds / bounds
    param_min_fig=None,
    param_max_fig=None,
    param_min_cut=None,
    param_max_cut=None,

    title_param=None,

    # display (fallback)
    marker="+",
    lw=1.5,
    alpha=0.5,

    date_format="%y-%m-%d",
    suptitle=None,
    axs=None,
    figsize=(18, 6),
    ):
    """_summary_

    Args:
        df (_type_): _description_
        time_col (_type_): _description_
        filter_col (_type_): _description_
        param_col (_type_): _description_
        target_col (str, optional): _description_. Defaults to "TARGET".
        param_err_col (_type_, optional): _description_. Defaults to None.
        target_color_map (_type_, optional): _description_. Defaults to None.
        filter_marker_map (_type_, optional): _description_. Defaults to None.
        param_min_fig (_type_, optional): _description_. Defaults to None.
        param_max_fig (_type_, optional): _description_. Defaults to None.
        param_min_cut (_type_, optional): _description_. Defaults to None.
        param_max_cut (_type_, optional): _description_. Defaults to None.
        title_param (_type_, optional): _description_. Defaults to None.
        marker (str, optional): _description_. Defaults to "+".
        lw (float, optional): _description_. Defaults to 1.5.
        alpha (float, optional): _description_. Defaults to 0.5.
        date_format (str, optional): _description_. Defaults to "%y-%m-%d".
        suptitle (_type_, optional): _description_. Defaults to None.
        axs (_type_, optional): _description_. Defaults to None.
        figsize (tuple, optional): _description_. Defaults to (18, 6).
    """
    if title_param is None:
        title_param=f"{param_col} vs time"

    if filter_marker_map is None:
        filter_marker_map = FILTER_MARKERS.copy()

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
        fig, ax = plt.subplots(1, 1, figsize=figsize)
    else:
        ax = axs
        fig = ax.figure


    # ----------------------------
    # Plot per target and per filter
    # ----------------------------

    filters_seen = set()
    groups = data.groupby([target_col, filter_col])

    for (target, filt), sub in groups:

        filters_seen.add(filt)
        # --- couleur (TARGET)
#        if target_color_map is not None:
#            color = target_color_map.get(target, "k")
#        else:
 #           color = get_filter_color(filt)
        color = (
            target_color_map.get(target, "k")
            if target_color_map is not None
            else "k"
        )


        # --- marker (FILTER)
        #if filter_marker_map is not None:
        #    m = filter_marker_map.get(filt, marker)
        #else:
        #    m = marker
        m = (
            filter_marker_map.get(filt, marker)
            if filter_marker_map is not None
            else marker
            )



        if param_err_col is None:
            ax.scatter(
                sub[time_col],
                sub[param_col],
                color=color,
                marker=m,
                lw=lw,
                alpha=alpha,
            )
        else:
            ax.errorbar(
                sub[time_col],
                sub[param_col],
                yerr=sub[param_err_col],
                fmt=m,
                color=color,
                elinewidth=lw,
                capsize=0,
                alpha=alpha,
                markersize=4,
            )


    filters = sorted(data[filter_col].unique())


     #handles, _ = sc1.legend_elements(prop="colors", alpha=alpha)
    #ax1.legend(
    #    handles,
    #    filter_labels,
    #    title=filter_col,
    #    ncols=len(filter_labels),
    #)

    legend_handles = []

    for f in filters_seen:
        marker = (
            filter_marker_map.get(f, "+")
            if filter_marker_map is not None
            else "+"
        )

        legend_handles.append(
            Line2D(
                [0], [0],
                marker=marker,
                linestyle="None",
                color="k",          # couleur neutre
                label=f,
                markersize=8,
            )
        )

    ax.legend(
        handles=legend_handles,
        title=filter_col,
        ncol=len(filters),
        frameon=True,
    )



    if param_min_fig is not None and param_max_fig is not None:
        ax.set_ylim(param_min_fig, param_max_fig)

    if param_min_cut is not None:
        ax.axhline(param_min_cut, ls="-.", c="k")
    if param_max_cut is not None:
        ax.axhline(param_max_cut, ls="-.", c="k")

    # ----------------------------
    # Labels, grid
    # ----------------------------

    ax.set_ylabel(f"{param_col}")
    ax.set_title(title_param)
    ax.grid(True, alpha=0.3)


    # ----------------------------
    # Time axis
    # ----------------------------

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
        right=True,
        labelleft=True,
        labelright=True, # o   # optional: set True if you want right ticks too
    )

    # ----------------------------
    # Global title
    # ----------------------------

    if suptitle:
        fig.suptitle(suptitle)

    if ax is None:
        fig.tight_layout()

    return fig, ax

#------------------------------------
def plot_atmparam_hist_stacked_bytarget(
    df,
    param_col,
    target_col="TARGET",
    filter_col=None,
    filter_value=None,          # ex: "OG550_65mm_1" ou None
    target_color_map=None,

    bins=50,
    value_range=None,
    density=False,

    title=None,
    axs=None,
    figsize=(10, 6),
    ylogscale=False,
):
    """
    Histogramme stacké de param_col par TARGET.

    - Empilement dans l'ordre de target_color_map
    - Couleur définie par target_color_map
    - Optionnellement filtré sur un filtre donné
    """

    if target_color_map is None:
        raise ValueError("target_color_map must be provided")

    data = df.copy()

    # ----------------------------
    # Sélection filtre (optionnelle)
    # ----------------------------
    if filter_col is not None and filter_value is not None:
        data = data[data[filter_col] == filter_value]

    # ----------------------------
    # Axes
    # ----------------------------
    if axs is None:
        fig, ax = plt.subplots(1, 1, figsize=figsize)
    else:
        ax = axs
        fig = ax.figure

    # ----------------------------
    # Construction des stacks
    # ----------------------------
    values = []
    colors = []
    labels = []

    for target, color in target_color_map.items():

        sub = data[data[target_col] == target][param_col].dropna()

        if len(sub) == 0:
            continue
        # calcul mean et sigma
        mean = np.mean(sub.values)
        sigma = np.std(sub.values)


        values.append(sub.values)
        colors.append(color)
        labels.append(f"{target} (μ={mean:.2f}, σ={sigma:.2f})")

    # ----------------------------
    # Histogramme stacké
    # ----------------------------
    ax.hist(
        values,
        bins=bins,
        range=value_range,
        stacked=True,
        color=colors,
        label=labels,
        density=density,
        edgecolor="none",
    )

    # ----------------------------
    # Labels & titre
    # ----------------------------
    ax.set_xlabel(param_col)
    ax.set_ylabel("Counts" if not density else "Density")

    if title is None:
        title = f"{param_col} distribution by TARGET"
        if filter_value is not None:
            title += f" ({filter_value})"

    ax.set_title(title)

    #ax.legend(
    #    title=target_col,
    #    fontsize=9,
    #    ncol=2,
    #    frameon=True,
    #)
    ax.legend(
        title=target_col,
        fontsize=9,
        ncol=1,
        frameon=True,
        loc="upper left",                 # point d’ancrage de la légende
        bbox_to_anchor=(1.01, 1.08),         # légèrement à droite du plot
        borderaxespad=0.5,
    )

    ax.grid(True, alpha=0.3)
    if ylogscale:
        ax.set_yscale("log")

     # ----------------------------

    fig.tight_layout()

    return fig, ax

#------------------- Difference Calspec Gaia --------------------------------------
#--------------------
def plot_atmparam_vs_time_byfilter_bytargetsedtype(
    df,
    time_col,
    filter_col,
    param_col,
    target_col="TARGET",
    targettype_col="TARGET_TYPE",
    param_err_col=None,

    # mappings
    targettype_color_map=None,
    filter_marker_map=None,

    # thresholds / bounds
    param_min_fig=None,
    param_max_fig=None,
    param_min_cut=None,
    param_max_cut=None,

    title_param=None,

    # display (fallback)
    marker="+",
    lw=1.5,
    alpha=0.5,

    date_format="%y-%m-%d",
    suptitle=None,
    axs=None,
    figsize=(18, 6),
    ):
    """_summary_

    Args:
        df (_type_): _description_
        time_col (_type_): _description_
        filter_col (_type_): _description_
        param_col (_type_): _description_
        target_col (str, optional): _description_. Defaults to "TARGET".
        param_err_col (_type_, optional): _description_. Defaults to None.
        target_color_map (_type_, optional): _description_. Defaults to None.
        filter_marker_map (_type_, optional): _description_. Defaults to None.
        param_min_fig (_type_, optional): _description_. Defaults to None.
        param_max_fig (_type_, optional): _description_. Defaults to None.
        param_min_cut (_type_, optional): _description_. Defaults to None.
        param_max_cut (_type_, optional): _description_. Defaults to None.
        title_param (_type_, optional): _description_. Defaults to None.
        marker (str, optional): _description_. Defaults to "+".
        lw (float, optional): _description_. Defaults to 1.5.
        alpha (float, optional): _description_. Defaults to 0.5.
        date_format (str, optional): _description_. Defaults to "%y-%m-%d".
        suptitle (_type_, optional): _description_. Defaults to None.
        axs (_type_, optional): _description_. Defaults to None.
        figsize (tuple, optional): _description_. Defaults to (18, 6).
    """
    if title_param is None:
        title_param=f"{param_col} vs time"

    if filter_marker_map is None:
        filter_marker_map = FILTER_MARKERS.copy()

    data = df.copy()


    # ----------------------------
    # Gestion datetime (robuste)
    # ----------------------------
    if is_datetime64_any_dtype(data[time_col]):
        try:
            data[time_col] = data[time_col].dt.tz_convert(None)
        except TypeError:
            pass



    date_form = DateFormatter(date_format)

    # ----------------------------
    # Axes
    # ----------------------------

    if axs is None:
        fig, ax = plt.subplots(1, 1, figsize=figsize)
    else:
        ax = axs
        fig = ax.figure


    # ----------------------------
    # Plot per target and per filter
    # ----------------------------

    filters_seen = set()
    groups = data.groupby([targettype_col, filter_col])

    for (targettype, filt), sub in groups:

        filters_seen.add(filt)
        # --- couleur (TARGET)
#        if target_color_map is not None:
#            color = target_color_map.get(target, "k")
#        else:
 #           color = get_filter_color(filt)
        color = (
            targettype_color_map.get(targettype, "k")
            if targettype_color_map is not None
            else "k"
        )

        # --- marker (FILTER)
        #if filter_marker_map is not None:
        #    m = filter_marker_map.get(filt, marker)
        #else:
        #    m = marker
        m = (
            filter_marker_map.get(filt, marker)
            if filter_marker_map is not None
            else marker
            )



        if param_err_col is None:
            ax.scatter(
                sub[time_col],
                sub[param_col],
                color=color,
                marker=m,
                lw=lw,
                alpha=alpha,
            )
        else:
            ax.errorbar(
                sub[time_col],
                sub[param_col],
                yerr=sub[param_err_col],
                fmt=m,
                color=color,
                elinewidth=lw,
                capsize=0,
                alpha=alpha,
                markersize=4,
            )


    filters = sorted(data[filter_col].unique())


     #handles, _ = sc1.legend_elements(prop="colors", alpha=alpha)
    #ax1.legend(
    #    handles,
    #    filter_labels,
    #    title=filter_col,
    #    ncols=len(filter_labels),
    #)

    legend_handles = []

    for f in filters_seen:
        marker = (
            filter_marker_map.get(f, "+")
            if filter_marker_map is not None
            else "+"
        )

        legend_handles.append(
            Line2D(
                [0], [0],
                marker=marker,
                linestyle="None",
                color="k",          # couleur neutre
                label=f,
                markersize=8,
            )
        )

    ax.legend(
        handles=legend_handles,
        title=filter_col,
        ncol=len(filters),
        frameon=True,
    )



    if param_min_fig is not None and param_max_fig is not None:
        ax.set_ylim(param_min_fig, param_max_fig)

    if param_min_cut is not None:
        ax.axhline(param_min_cut, ls="-.", c="k")
    if param_max_cut is not None:
        ax.axhline(param_max_cut, ls="-.", c="k")

    # ----------------------------
    # Labels, grid
    # ----------------------------

    ax.set_ylabel(f"{param_col}")
    ax.set_title(title_param)
    ax.grid(True, alpha=0.3)


    # ----------------------------
    # Time axis
    # ----------------------------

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
        right=True,
        labelleft=True,
        labelright=True, # o   # optional: set True if you want right ticks too
    )

    # ----------------------------
    # Global title
    # ----------------------------

    if suptitle:
        fig.suptitle(suptitle)

    if ax is None:
        fig.tight_layout()

    return fig, ax

#------------------------------------
def plot_atmparam_hist_bytargetsedtype(
    df,
    param_col,
    target_col="TARGET",
    targettype_col="TARGETTYPE",
    filter_col=None,
    filter_value=None,          # ex: "OG550_65mm_1" ou None
    targettype_color_map=None,

    bins=50,
    value_range=None,
    density=True,

    title=None,
    axs=None,
    figsize=(10, 6),
    ylogscale=False,
    stacked=False,
):
    """
    Histogramme stacké de param_col par TARGET.

    - Empilement dans l'ordre de target_color_map
    - Couleur définie par target_color_map
    - Optionnellement filtré sur un filtre donné
    """

    if targettype_color_map is None:
        raise ValueError("target_color_map must be provided")

    data = df.copy()

    # ----------------------------
    # Sélection filtre (optionnelle)
    # ----------------------------
    if filter_col is not None and filter_value is not None:
        data = data[data[filter_col] == filter_value]

    # ----------------------------
    # Axes
    # ----------------------------
    if axs is None:
        fig, ax = plt.subplots(1, 1, figsize=figsize)
    else:
        ax = axs
        fig = ax.figure

    # ----------------------------
    # Construction des stacks
    # ----------------------------
    values = []
    colors = []
    labels = []

    for targettype, color in targettype_color_map.items():

        sub = data[data[targettype_col] == targettype][param_col].dropna()

        if len(sub) == 0:
            continue
        # calcul mean et sigma
        mean = np.mean(sub.values)
        median = np.median(sub.values)
        sigma = np.std(sub.values,ddof=1)
        q25, q75 = np.percentile(sub.values, [25, 75])
        std_iqr = (q75 - q25) / 1.349

        mad = np.median(np.abs(sub.values - median))
        std_mad = 1.4826 * mad


        values.append(sub.values)
        colors.append(color)


        text = (
            f"{targettype}\n"
            f"μ = {mean:.3g}\n"
            f"med = {median:.3g}\n"
            f"σ = {sigma:.3g}\n"
            f"σ(IQR) = {std_iqr:.3g}\n"
            f"σ(MAD) = {std_mad:.3g}"
        )

        #labels.append(f"{targettype} (μ={mean:.2f}, σ={sigma:.2f})")
        labels.append(text)

    # ----------------------------
    # Histogramme stacké
    # ----------------------------
    ax.hist(
        values,
        bins=bins,
        range=value_range,
        stacked=stacked,
        color=colors,
        label=labels,
        density=density,
        edgecolor="none",

    )

    # ----------------------------
    # Labels & titre
    # ----------------------------
    ax.set_xlabel(param_col)
    ax.set_ylabel("Counts" if not density else "Density")

    if title is None:
        title = f"{param_col} distribution by TARGET TYPE"
        if filter_value is not None:
            title += f" ({filter_value})"

    ax.set_title(title)

    #ax.legend(
    #    title=target_col,
    #    fontsize=9,
    #    ncol=2,
    #    frameon=True,
    #)
    ax.legend(
        title=target_col,
        fontsize=9,
        ncol=1,
        frameon=True,
        loc="upper left",                 # point d’ancrage de la légende
        bbox_to_anchor=(1.01, 1.0),         # légèrement à droite du plot
        borderaxespad=0.5,
    )

    ax.grid(True, alpha=0.3)
    if ylogscale:
        ax.set_yscale("log")

    # ----------------------------

    fig.tight_layout()
    return fig, ax


def plot_atm2param_vs_time(
    df,
    time_col="Time",
    filter_col="FILTER",
    target_col="TARGET",
    param1_col="PWV [mm]_ram",
    param1_err_col="PWV [mm]_err_ram",
    param2_col="PWV [mm]_rum",
    param2_err_col="PWV [mm]_err_rum",
    target_color_map=None,
    filter_marker_map=None,
    param_min_fig=None,
    param_max_fig=None,
    param_min_cut=None,
    param_max_cut=None,
    title_param="Atmospheric Parameters vs Time",
    alpha=0.7,
    date_format="%y-%m-%d",
    figsize=(16, 4),
    axs=None
):
    """
    Plots two parameters vs time.
    Legend is dynamically filtered to show only present Targets and Filters.
    """
    data = df.copy()

    # --- Robust Map Handling (Local Copy) ---
    t_map_full = dict(target_color_map) if target_color_map is not None else {}
    f_map_full = dict(filter_marker_map) if filter_marker_map is not None else {}

    # Identify categories actually present in THIS dataframe
    present_filters = sorted(data[filter_col].unique())
    present_targets = sorted(data[target_col].unique())

    # --- Datetime handling ---
    if is_datetime64_any_dtype(data[time_col]):
        try:
            data[time_col] = data[time_col].dt.tz_convert(None)
        except:
            pass

    # --- Dynamic Date Format Test ---
    time_min = data[time_col].min()
    time_max = data[time_col].max()
    timespan = time_max - time_min

    # Si la durée totale est inférieure à 12 heures
    if timespan < pd.Timedelta(hours=12):
        actual_date_format = "%H:%M"
    else:
        actual_date_format = date_format



    if axs is None:
        fig, ax = plt.subplots(1, 1, figsize=figsize)
    else:
        ax = axs
        fig = ax.figure

    # --- Plotting loop ---
    for target in present_targets:
        target_sub = data[data[target_col] == target]
        color = t_map_full.get(target, "black")

        for filt in present_filters:
            sub = target_sub[target_sub[filter_col] == filt]
            if sub.empty:
                continue

            marker = f_map_full.get(filt, "o")

            # Param 1: Full
            ax.errorbar(
                sub[time_col], sub[param1_col], yerr=sub[param1_err_col],
                fmt=marker, color=color, markersize=7, alpha=alpha, capsize=0
            )

            # Param 2: Open
            ax.errorbar(
                sub[time_col], sub[param2_col], yerr=sub[param2_err_col],
                fmt=marker, color=color, markersize=9, markerfacecolor='none',
                markeredgewidth=1.5, alpha=alpha, capsize=0
            )

    # --- Dynamic Legend Construction ---
    legend_elements = []

    # 1. Parameter Definitions (Always shown)
    legend_elements.append(Line2D([0], [0], color='k', marker='o', linestyle='None', label=f'Full: {param1_col}'))
    legend_elements.append(Line2D([0], [0], color='k', marker='o', markerfacecolor='none', markeredgewidth=1.5, linestyle='None', label=f'Open: {param2_col}'))

    # 2. Present Filters Only
    legend_elements.append(Line2D([0], [0], color='w', label=' ')) # Spacer
    for f in present_filters:
        m = f_map_full.get(f, "o")
        legend_elements.append(Line2D([0], [0], marker=m, color='w', markerfacecolor='gray', markersize=8, label=f"Filt: {f}"))

    # 3. Present Targets Only
    legend_elements.append(Line2D([0], [0], color='w', label=' ')) # Spacer
    for t in present_targets:
        c = t_map_full.get(t, "black")
        legend_elements.append(Line2D([0], [0], marker='s', color='w', markerfacecolor=c, markersize=8, label=f"Obj: {t}"))

    # Since the legend is filtered, 1 column is usually enough
    ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1.05, 1),
              ncol=1, fontsize='small', title="Night Observations")

    # --- Formatting ---
    if param_min_fig is not None and param_max_fig is not None:
        ax.set_ylim(param_min_fig, param_max_fig)

    ax.set_ylabel("PWV [mm]")
    ax.set_title(title_param)
    ax.grid(True, alpha=0.4)
    ax.xaxis.set_major_formatter(DateFormatter(actual_date_format))
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    ax.minorticks_on()
    ax.tick_params(axis="both", which="both", top=True, right=True, labelright=True)

    return fig, ax

