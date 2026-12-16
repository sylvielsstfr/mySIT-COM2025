# AuxTel spectro-photometry: Spectractor results and observation strategy

Merging of AuxTel Spectractor extractions and figures describing the observation
strategy (targets observed without filter, with BG40 and with OG550).

## Contents

| File | Purpose |
|---|---|
| `CONCAT_ManyRunsSpectractorResults_fromCorentinRuns.ipynb` | Merge Spectractor results from several runs |
| `CHECK_SpectractionStatistics.ipynb` | Statistics of the extractions |
| `SHOW_ObservationStrategy.ipynb` | Original target-versus-time plot |
| `SHOW_ObservationStrategy_paper.ipynb` | Paper figures on the observation strategy |
| `obs_strategy.py` | Functions used by the paper notebook |
| `BUTLER00_parameters.py` | Run version and input file paths |
| `data/` | Merged results (`spectro_merged/`) and cached target catalog |

## Requirements

Python with `numpy`, `pandas` (>= 2), `matplotlib`, `astropy`,
`astroquery` (>= 0.4.8) and `getCalspec`. Kernel: `conda_py313`.

## Usage

Run `SHOW_ObservationStrategy_paper.ipynb` from this folder. Figures are written
as PDF files to `figs_SHOWSTRA02/`, with the prefix `showstra02_`.

| Figure | Content |
|---|---|
| `counts` | Exposures per target and filter (log scale) |
| `heatmap` | Exposures per target and month |
| `airmass` | Airmass of HD185975 vs other targets, and nightly airmass range |
| `colormag` | V and M_V versus B-V |
| `skymap` | Targets in a south polar projection, with the Galactic plane |
| `skyproj_mcbryde`, `skyproj_southpole` | Same targets drawn with `skyproj` (requires the `skyproj` package) |
| `calspec` | CALSPEC spectra normalized at 550 nm, sorted by B-V |

## Target catalog

`build_catalog` queries SIMBAD (CDS, then the Harvard mirror) and caches the
result in `data/target_catalog.csv`. Delete this file to force a new query.
If both servers fail, it falls back to Hipparcos (CfA VizieR mirror). The
fallback covers HD stars only and is not cached.

## Conventions and caveats

- Only `empty`, `BG40` and `OG550` exposures are kept.
- Spelling variants of target names are merged (`HD 38666` -> `HD38666`).
- A night is identified by `id // 100000`.
- Airmass is `sec(z)`, computed from catalog coordinates and `DATE-OBS` (assumed UTC).
- B-V and M_V are not corrected for extinction.
- The BG40 band drawn on the spectra is indicative, not a measured transmission.
- HD185975 is a circumpolar CALSPEC standard (airmass about 2 at Cerro Pachon).
  It is not sigma Octantis, the star usually called the southern pole star.
