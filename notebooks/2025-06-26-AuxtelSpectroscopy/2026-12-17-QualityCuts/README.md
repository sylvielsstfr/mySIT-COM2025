# README — Quality Cuts (AuxTel Spectroscopy)

- author: Sylvie Dagoret-Campagne
- creation date: 2026-01-16
- last update: 2026-12-29
- affiliation: IJCLab
- kernels: `w_2026_02` / `w_2026_03` (USDF), `base` (emac), `conda_py313` (laptop)

## Overview

This notebook series defines, studies and validates **quality selection cuts** on AuxTel hologram spectra processed by the Spectractor pipeline. The two main quality discriminators are the **D_CCD** (hologram-to-CCD distance, in mm) and **CHI2_FIT** (goodness of fit of the atmospheric spectrum fit). The series progresses from initial exploration of these parameters, to a systematic study of their dependence on external conditions, to a final consolidated set of cuts and an assessment of their impact on PWV accuracy and resolution.

All notebooks load the shared configuration file `QCUT00_parameters.py` and use the `mysitcom.auxtel.qualitycuts` module.

QCUT16 and QCUT16b complement the hand-made cuts (QCUT13 / QCUT13b) with cuts derived automatically from the parameter distributions, and compare both on the PWV repeatability.

---

## Configuration file

- **`QCUT00_parameters.py`**: defines input data paths (Spectractor parquet output), Butler collection version, cut thresholds for D_CCD and CHI2_FIT, and a `DumpConfig()` function to print the active configuration. Must be imported with `from QCUT00_parameters import *`.

---

## Notebooks

### QCUT01 — Initial exploration of hologram data quality
**`QCUT01_ExploreHoloQuality.ipynb`**

First look at the distribution of quality parameters D_CCD and CHI2_FIT over time and across all targets. Scatter plots, strip plots, and histograms of D_CCD and CHI2_FIT are produced for the three filters (empty, OG550, BG40), both globally and per target. Colour-coding by stellar spectral type (SED type, from B-V colour index). Produces a summary table of mean and sigma of D_CCD and CHI2_FIT per target/filter, with a CALSPEC flag. Figures saved in `figs_QCUT01/`.

### QCUT02 — Visual inspection of Spectractor spectra via Butler
**`QCUT02_CheckFitQualityInSpectractorResults.ipynb`**

⚠️ **Requires access to the USDF Butler repository** (`/sdf/group/rubin/repo/main`).

Retrieves individual `spectractorSpectrum` products from Butler and displays their spectrum summary and spectrogram for a selected target (e.g. HD38666 = μ Col). Allows visual diagnosis of spectra with high or low CHI2_FIT. Loops over a sample of N observations to compare good and bad quality fits side by side. Figures saved in `figs_QCUT02/`.

### QCUT03 — CHI2 normalisation and quality cut per target
**`QCUT03_QualityCut-CHI2-PerTarget.ipynb`**

Normalises the CHI2_FIT values to allow meaningful comparison across targets (which have different flux levels and numbers of fitted parameters). Studies the per-target distribution of normalised chi2 and proposes target-specific cut thresholds.

### QCUT03b — CHI2 per target (variant)
**`QCUT03b_QualityCut-CHI2-PerTarget.ipynb`**

Variant of QCUT03 exploring alternative normalisation schemes or cut strategies. Figures saved in `figs_QCUT03b/`.

### QCUT04 — Impact of telescope/instrument external conditions on quality
**`QCUT04_ExploreHoloQuality_ImpactOfExternalConditions.ipynb`**

Correlates D_CCD and CHI2_FIT with external telescope/instrument parameters (e.g. airmass, pointing, rotator angle, focus). Identifies which instrumental conditions degrade the fit quality. Figures saved in `figs_QCUT04/`.

### QCUT05 — Impact of weather conditions on quality
**`QCUT05_ExploreHoloQuality_ImpactOfWeatherConditions.ipynb`**

Same correlation study as QCUT04, but focused on weather parameters (humidity, wind speed, temperature, seeing). Helps understand which atmospheric conditions lead to poor spectral fits. Figures saved in `figs_QCUT05/`.

### QCUT06 — ConsDB exploration for a single target (HD38666)
**`QCUT06_ConstDB_target38666.ipynb`**

⚠️ **Requires access to the USDF ConsDB** (`https://usdf-rsp-dev.slac.stanford.edu/consdb/`).

Queries the Consolidated Database (ConsDB) for exposure metadata (exposure time, conditions) associated with the CALSPEC target HD38666 (μ Col). Used to cross-check Spectractor results with observatory telemetry.

### QCUT07 — ConsDB exploration for external parameters (all targets)
**`QCUT07_ConstDB_ExternalParameters.ipynb`**

⚠️ **Requires access to USDF ConsDB.**

Extends QCUT06 to query ConsDB external parameters for all targets. Provides a broader view of the correlation between observing conditions stored in ConsDB and the quality of the hologram fits.

### QCUT08 — Full parameter histograms and PWV accuracy without cuts
**`QCUT08_ExploreHoloQuality_ImpactOfAllQualityCuts.ipynb`**

Produces comprehensive histograms and 2D scatter plots of all quality parameters (D_CCD, CHI2_FIT, airmass, PWV, ΔPW V…) with **no cut applied**. Computes and writes to CSV the **PWV accuracy and resolution** in the no-cut case, serving as the baseline reference. Figures saved in `figs_QCUT08/`, data saved in `data_QCUT08/`.
- The results on repeatavility of this notebook without quality cut are used later to compare esults on repeatavility of this notebook with quality cuts

### QCUT09 — Parameter histograms per target with extended ranges
**`QCUT09_ExploreHoloQuality_ImpactOfAllQualityCuts_bytarget.ipynb`**

Same as QCUT08 but broken down per target, with extended parameter ranges for better visualisation. Figures saved in `figs_QCUT09/`.

### QCUT09b — Parameter histograms per target with reduced cut set
**`QCUT09b_ExploreHoloQuality_ImpactOfLessQualityCuts_bytarget.ipynb`**

Variant of QCUT09 testing a reduced (looser) set of quality cuts. Figures saved in `figs_QCUT09b/`.

### QCUT09c — Parameter histograms for Gaia targets only
**`QCUT09c_ExploreHoloQuality_ImpactOfLessQualityCuts_byGaiatarget.ipynb`**

Same exploration as QCUT09b restricted to Gaia targets. Useful to separately assess the quality of Gaia observations. Figures saved in `figs_QCUT09c/`.

### QCUT10 — Generate default cut configuration JSON file
**`QCUT10_SelectQualityCuts-GenerateDefaultConfig.ipynb`**

Studies the fraction of selected observations as a function of cut thresholds. Generates a default JSON configuration file (`cuts_default.json`) encoding the chosen cut values for all parameters. Also produces the demo cut files in `demo_cuts/`. Figures saved in `figs_QCUT10/`, data in `data_QCUT10/`.

### QCUT11 — Apply per-user cuts and compute PWV accuracy/resolution
**`QCUT11_SelectQualityCuts-CompareUsersConfig.ipynb`**

Reads JSON cut configuration files from multiple users, applies each user's cuts to the dataset, and computes the resulting PWV accuracy and resolution per filter. Writes per-user CSV result tables. Figures saved in `figs_QCUT11/`, data in `data_QCUT11/`.
- Don't forget to run this notebooks, once per user : `sylvie`, `corentin`, `enya`

### QCUT12 — Summary table: compare no-cut vs user cuts on PWV performance
**`QCUT12_SummaryQualityCuts-ComparePWV_accuracy_resolution_Users.ipynb`**

Reads the CSV files produced by QCUT08 (no-cut baseline) and QCUT11 (per-user cuts) and assembles a combined comparison table showing PWV accuracy and resolution for each user's cut configuration. Output HTML and PDF tables are written. Figures saved in `figs_QCUT12/`, data in `data_QCUT12/`.
- Just do substraction of pandas dataframes on repeatability : `No cut` - `with cut`for the 3 users `sylvie`, `corentin`, `enya` to find the best quality cut

### QCUT13 — Final decision on cut parameter configuration
**`QCUT13_SelectQualityCuts-ParameterCutConfig-FinalDecision.ipynb`**
Makes the final selection of cut thresholds based on the results of QCUT10–QCUT12. Produces the definitive cut configuration and documents the rationale. Figures saved in `figs_QCUT13/`, data in `data_QCUT13/`.
- Check quality cuts on parameters, one parameter by one (must change the slected parameter by hand) ==> usefull to tune the selection cuts  

### QCUT13b — Final decision (variant)
**`QCUT13b_SelectQualityCuts-ParameterCutConfig-FinalDecision.ipynb`**
Variant of QCUT13 exploring an alternative final cut configuration. Figures saved in `figs_QCUT13b/`, data in `data_QCUT13b/`.
View all parameters

### QCUT14 — Performance summary for the final cut configuration
**`QCUT14_SelectQualityCuts-ParameterCutConfig-Performances.ipynb`**

Evaluates the performance (PWV accuracy, resolution, efficiency) of the final cut configuration decided in QCUT13. Produces the main performance summary figures and tables for the paper/report. Figures saved in `figs_QCUT14/`, data in `data_QCUT14/`.

### QCUT15 — Full summary: all cuts, all targets
**`QCUT15_SummaryQualityCuts-ComparePWV_accuracy_resolution_allcuts_alltargets.ipynb`**

Final consolidated comparison of PWV accuracy and resolution across all cut configurations and all targets. Extends QCUT12 to include the final cut decisions from QCUT13/14. Generates the definitive summary tables. Figures saved in `figs_QCUT15/`, data in `data_QCUT15/`.

### QCUT16 — Automatic quality cuts (loose / medium / strict), pairs and triplets
**`QCUT16_SelectQualityCuts-AutoCuts-ThreeLevels.ipynb`**

Searches the cut bounds automatically, writes three cut sets as JSON files (same format as QCUT13) and measures their effect on the PWV repeatability, together with the hand-made cuts.

- **Bounds**, per (parameter, filter): `lo = median - k*(median - q16)`, `hi = median + k*(q84 - median)`, where q16 / q84 are the +-1 sigma quantiles of a Gaussian. `k` = 5 (loose), 4 (medium), 3 (strict). `CHI2_FIT_norm` has an upper bound only. A (parameter, filter) needs at least `MIN_N = 50` spectra. No PWV-derived quantity enters the bounds.
- **Sections**: (4) reference without cuts and time gaps; (5) distributions and bounds; (6) one parameter at a time; (7) sweep of `k` from 2 to 10, repeatability versus fraction of spectra kept, plus a figure with the 6 hand-made cut sets of QCUT13 and QCUT13b; (8) JSON files, comparison and bootstrap on the nights (hand-made cuts of QCUT13 only); (9) summary.
- **End of the notebook**: cross-check between `PairRepeatabilityEvaluator` and `RepeatabilityEvaluator`, then histograms of dt and dPWV (automatic and hand-made cuts) with their widths (MAD, IQR, std) and summary tables.
- **Helper scripts** (run with `%run -i`, they use the notebook variables):
  - `QCUT16_sweep_hand.py`: hand-made cuts on top of the sweep of `k`;
  - `QCUT16_histograms.py`: histograms and summary tables (set `HIST_YSCALE = "linear"` or `"log"` before the run).

Figures saved in `figs_QCUT16/`, data in `data_QCUT16/`.

### QCUT16b — Automatic quality cuts, from pairs only
**`QCUT16b_SelectQualityCuts-AutoCuts-ThreeLevels_fromPairsOnly.ipynb`**

Same cuts as QCUT16, with a single metric: `repeatdiff` on pairs of consecutive spectra. The class `PairEvaluator`, defined in the notebook, extends `PairRepeatabilityEvaluator` with summary statistics and a bootstrap on the nights, and applies `DTMAX_MIN` to both protocols.

- **Section 7** is the plot used to choose the final cut set: sweep of `k`, then the 3 automatic levels and the 6 hand-made sets (`hand-*` = QCUT13, `handb-*` = QCUT13b) with their 95 % bootstrap intervals. The numbers are written to `data_QCUT16b/qcut16b_<type>_choice_of_cuts.csv`.
- **Section 8**: JSON files and comparison of all the cut sets. **Section 10**: histograms of dt and dPWV.
- All the code is in the notebook (no helper script).

Figures saved in `figs_QCUT16b/`, data in `data_QCUT16b/`.

---

## PWV metrics used in QCUT16 and QCUT16b

Spectra are grouped by (`nightObs`, `FILTER`) and sorted in time. **The targets may differ** inside a pair or a triplet (`same_target=False`), unlike in QCUT08 / QCUT11. Code: `mysitcom/auxtel/qualitycuts/libAutoCuts.py`.

| Metric | Definition | Time gap `dt_min` | Used in |
|---|---|---|---|
| `repdiff` (pairs) | PWV_cur - PWV_prev | t_cur - t_prev | QCUT16b, end of QCUT16 |
| `repdiff` (triplets) | PWV_cur - PWV_prev | t_next - t_prev | QCUT16, sections 4 to 9 |
| `repinterp` (triplets) | PWV_cur - linear interpolation of PWV_prev and PWV_next | t_next - t_prev | QCUT16 |

- `DTMAX_MIN = 10` min applies to `dt_min`: to **one** time step for pairs, to **two** steps for triplets. The widths of QCUT16 and QCUT16b are therefore not directly comparable.
- **Protocol B** (reference): pairs / triplets are built once without cuts and kept if all their spectra pass the cuts. **Protocol A**: neighbours recomputed in the selected sample.
- Consecutive pairs share a spectrum and are not independent: uncertainties come from a bootstrap on the nights.
- A ratio `sigma(with cuts) / sigma(no cut)` below 1 means a better repeatability.

**Known inconsistencies in QCUT16** (to be fixed):
- the time-gap table of section 4 and the sigma-versus-dt table of section 8 still use `PWV_next - PWV_prev`;
- the comparison with the `mysitcom.auxtel.pwv` functions (section 4) uses a different definition and grouping, so equality is not expected;
- `PairRepeatabilityEvaluator.differences(protocol="A")` in the library does not apply `dtmax_min` (handled in `QCUT16_histograms.py` and QCUT16b).

---

## PWV metrics used in QCUT08 and QCUT11

The PWV performance of a selection is characterised by three metrics, computed for the **spectrogram** PWV (`ram`, column `PWV [mm]_ram`) and for the **spectrum** PWV (`rum`, column `PWV [mm]_rum`), separately for each filter (`empty`, `OG550_65mm_1`). QCUT08 computes them with **no cut**, QCUT11 with the cuts of one user (`df_keep`), QCUT12 compares both.

Observations are grouped by (`TARGET`, `nightObs`, `FILTER`) and sorted in time: PWV_1 ... PWV_n measured at t_1 < ... < t_n. The metric of the central measurement i uses its previous (i-1) and next (i+1) neighbours in the same group. A group needs at least 3 measurements; the first and last measurement of a group get NaN.

| Metric | Definition | Columns | Function (`mysitcom.auxtel.pwv`) |
|---|---|---|---|
| `diff_PWV` | PWV_ram - PWV_rum of the same exposure (consistency between the two estimates, not a repeatability) | `diff_PWV`, `diff_PWV_norm` | pre-processing section of the notebooks |
| interpolation repeatability | PWV_i minus the linear interpolation of PWV_(i-1) and PWV_(i+1) at time t_i | `PWV [mm]_ram_repeatinterp_ram`, `PWV [mm]_rum_repeatinterp_rum`, `dt_repeatinterp_*` | `pwv_deviation_from_linear_interp_datetime` |
| difference repeatability | PWV_(i+1) - PWV_(i-1) (next minus previous), stored on the central row i | `PWV [mm]_ram_repeatdiff_ram`, `PWV [mm]_rum_repeatdiff_rum`, `dt_repeatdiff_*` | `pwv_next_prev_difference_datetime` |

```
w              = (t_i - t_(i-1)) / (t_(i+1) - t_(i-1))
repeatinterp_i = PWV_i - [ (1 - w) * PWV_(i-1) + w * PWV_(i+1) ]
repeatdiff_i   = PWV_(i+1) - PWV_(i-1)
dt_i           = t_(i+1) - t_(i-1)      (minutes)
```

Points to keep in mind:

- `repeatdiff` is **not** the difference of two consecutive measurements: it is next minus previous (two steps apart), the central measurement is not used.
- With cuts (QCUT11) the neighbours are the neighbours **inside the selected sample**, so dt is larger than without cuts (QCUT08).
- **dt units (fixed 2026-12-18 in `libProcessDataPWV.py`)**: `dt_*` columns are real pandas Timedelta whatever `time_unit` is (`time_unit` is kept for backward compatibility only), so `.dt.total_seconds() / 60` gives minutes. Before the fix, `time_unit="min"` gave `dt_*_min` in hours, and the interpolation weights of `repeatinterp` used dt truncated to whole seconds. PWV statistics computed before the fix must be recomputed (`diff_PWV` and `repeatdiff` are unchanged, `repeatinterp` changes slightly).
- In the notebooks, the `dropna` on the `repeatinterp` columns (removes first and last point of each group) is done before `repeatdiff` is computed, so `repeatdiff` is evaluated on that reduced sample.
- Statistics per filter (`compute_atmparam_stats_per_filter`): mean, median, sigma (std, ddof=1), sigma_mad (1.4826 x MAD), sigma_iqr (IQR / 1.349). They are combined in one table (Table 6) and written to CSV in `data_QCUT08/` and `data_QCUT11/`.
- The tables give the raw spreads of the metrics. For independent measurements with the same error sigma: std(repeatdiff) = sqrt(2) x sigma, and std(repeatinterp) = sigma x sqrt(1 + (1-w)^2 + w^2), i.e. sqrt(1.5) x sigma for w = 1/2. These factors are not applied in the code.

### Structure of QCUT11

1. Setup (imports, paths, configuration from `QCUT00_parameters.py`)
2. Data loading and pre-processing (time, `nightObs`, filters)
3. Targets list and colour palette (one colour per target, all targets covered)
4. Derived quantities before the cuts (`diff_PWV`, normalised chi2, angles)
5. Cut definitions of each user (`data_QCUT11/cuts_<user>.json`) and user selection
6. Apply the cuts: `df_stats` (per target and filter), `df_stats_v2` (per target, filter and parameter), `df_keep` (selected rows)
7. Selection fraction per target / filter / parameter
8. PWV repeatability on `df_keep`
9. Summary table of PWV accuracy / resolution, written to CSV

---

## Workflow summary

```
QCUT00_parameters.py   ← shared configuration (paths, thresholds, Butler collection)
        │
        ├── QCUT01  Explore D_CCD & CHI2 distributions (no cut)
        ├── QCUT02  Visual check via Butler spectra           ← USDF only
        ├── QCUT03/03b  Chi2 normalisation per target
        ├── QCUT04  Correlate quality vs telescope params
        ├── QCUT05  Correlate quality vs weather params
        ├── QCUT06/07   ConsDB telemetry cross-check         ← USDF only
        ├── QCUT08  Baseline histograms + PWV metrics (no cut) → CSV
        ├── QCUT09/09b/09c  Per-target histograms
        ├── QCUT10  Generate default JSON cut config → cuts_default.json
        ├── QCUT11  Apply per-user cuts → per-user CSV
        ├── QCUT12  Compare no-cut vs user cuts → summary table
        ├── QCUT13/13b  Final cut decision
        ├── QCUT14  Performance of final cuts → summary figures
        ├── QCUT15  Full summary: all cuts × all targets
        ├── QCUT16  Automatic cuts vs hand-made cuts (pairs and triplets)
        └── QCUT16b Same, pairs only → choice of the final cut set
```

---

## Output structure

| Directory / File | Content |
|---|---|
| `cuts_default.json` | Default cut configuration generated by QCUT10 |
| `demo_cuts/` | Example cut configuration files |
| `data_QCUT08/` | Baseline PWV metrics (no cut) |
| `data_QCUT10/` | Selection fraction data |
| `data_QCUT11/` | Per-user cut results |
| `data_QCUT12/` | Comparison tables no-cut vs user cuts |
| `data_QCUT13/`, `data_QCUT13b/` | Final cut data |
| `data_QCUT14/` | Final cut performance data |
| `data_QCUT15/` | Full summary data |
| `data_QCUT16/`, `data_QCUT16b/` | Automatic cut JSON files (`cuts_auto_<level>_<type>.json`), bounds, performances, CSV tables |
| `figs_QCUT*/` | Figures for each notebook |
| `table_output.html/pdf` | Final output tables |

---

## Dependencies

- `mysitcom` package (install at top level: `pip install --user -e .`)
- `mysitcom.auxtel.qualitycuts` module
- `astropy`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `scipy`
- `getCalspec` package (to flag CALSPEC targets)
- Butler access (for QCUT02): USDF kernel `w_2026_02`
- ConsDB access (for QCUT06/07): USDF kernel `w_2026_03`
- Input data: Spectractor parquet output (path defined in `QCUT00_parameters.py`)
