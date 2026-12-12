# Mangrove Extent, Ecosystem Carbon and Sea-Level-Rise Exposure across India

Earth observation-based assessment of mangrove extent, ecosystem carbon stocks, coastal vulnerability and
sea-level-rise exposure across seven Indian mangrove systems.

This repository contains the analysis code, the final report and the final presentation of the B.Tech project
*Earth Observation-Based Assessment of Mangrove Extent, Ecosystem Carbon Stocks, Coastal Vulnerability and
Sea-Level-Rise Exposure across India*, carried out at the Lab for Spatial Informatics, International Institute of
Information Technology, Hyderabad.

- **Author:** Vishakha Agrawal
- **Advisor:** Prof. P. Rama Chandra Prasad
- **Report:** [`docs/Final_Report.docx`](docs/Final_Report.docx)
- **Presentation:** [`docs/Final_Presentation.pdf`](docs/Final_Presentation.pdf)

## Contents

1. [Overview](#overview)
2. [Study sites](#study-sites)
3. [Key results](#key-results)
4. [Methods](#methods)
5. [Data sources](#data-sources)
6. [Repository structure](#repository-structure)
7. [Requirements](#requirements)
8. [Installation](#installation)
9. [Configuration](#configuration)
10. [Usage](#usage)
11. [Scope and limitations](#scope-and-limitations)
12. [Citation](#citation)
13. [License](#license)
14. [Acknowledgements](#acknowledgements)

## Overview

Mangroves store most of their carbon in organic-rich soils, so their value as blue-carbon ecosystems depends on
whether the sedimentary platform persists under sea-level rise, cyclones, hypersalinity and land-use change. The
project integrates five analyses into one framework:

1. **Extent and canopy density.** Annual mangrove extent and three-class canopy density at 10 m resolution for
   2017–2025, mapped from fused Sentinel-1 and Sentinel-2 imagery with a Random Forest classifier and evaluated
   against an independent spaceborne-lidar (GEDI) canopy-cover reference.
2. **Ecosystem carbon stocks.** Above-ground biomass from GEDI L4A footprints with a stacking ensemble,
   below-ground biomass from site-specific root-to-shoot ratios, and soil organic carbon to 1 m depth. The low bias
   of lidar-derived biomass is quantified and corrected against an independent reference biomass product.
3. **Coastal vulnerability.** A six-component, pixel-level vulnerability index (climate, sea-level-rise and cyclone
   exposure, anthropogenic pressure, ecological sensitivity and salinity), validated against observed Global
   Mangrove Watch loss over 1996–2020.
4. **Habitat projection.** A multi-algorithm occurrence ensemble projects habitat suitability under SSP1-2.6,
   SSP2-4.5 and SSP5-8.5 at 2050 and 2100, with sea-level rise represented by a datum-independent
   relative-niche squeeze driven by IPCC AR6 regional projections plus site-specific vertical land motion.
5. **Carbon at risk and conservation priority.** Present-day carbon on pixels projected to lose habitat, split
   into biomass and soil carbon, bounded by accretion end-members, and combined with validated vulnerability into
   absolute and proportional priority scores.

## Study sites

| Site | State | Tidal class | Analyses |
|---|---|---|---|
| Sundarbans | West Bengal | macrotidal | all |
| Gulf of Kachchh | Gujarat | macrotidal | all |
| Coringa (Godavari) | Andhra Pradesh | microtidal | all |
| Bhitarkanika | Odisha | mesotidal | all |
| Krishna delta | Andhra Pradesh | microtidal | all |
| Muthupet lagoon | Tamil Nadu | microtidal | all |
| Pichavaram | Tamil Nadu | – | extent and canopy density only |

The districts containing the sites hold about 69% of India's mangrove cover (Forest Survey of India, 2021).
Pichavaram is excluded from carbon modelling because only 28 lidar footprints were available there and its
Sentinel-2 salinity layer was unavailable.

## Key results

| Quantity | Result |
|---|---|
| Extent classification, overall accuracy (spatial-block cross-validation) | 0.921 (Muthupet) to 0.997 (Sundarbans) |
| Total ecosystem carbon, six sites (bias-corrected) | 58.6 Mt C, of which about 84% is soil carbon |
| Effect of the lidar bias correction | biomass carbon 4.1 → 9.6 Mt C; total 53.0 → 58.6 Mt C |
| Vulnerability index skill against 1996–2020 loss | AUC 0.86 (supervised weighting); 0.71 (equal weighting) |
| Contribution of the 20 m dry-season salinity index | AUC 0.76 → 0.86 (supervised); 0.52 → 0.71 (equal) |
| Projected habitat loss, SSP5-8.5 at 2100 | 13.6% (Gulf of Kachchh) to 60.0% (Krishna delta) |
| Carbon at risk by 2050, no accretion | 2.2–2.7 Mt C across the three pathways |
| Carbon at risk by 2100, SSP5-8.5 | 16.1 Mt C without accretion (about 85% soil carbon); 5.2 Mt C with keep-up accretion |
| Combined uncertainty of carbon at risk | about ±23% |

**Carbon at risk across the six carbon sites (Mt C, reference-corrected biomass).** No accretion and keep-up
accretion (6 mm yr⁻¹) are end-member assumptions, not forecasts.

| Pathway | 2050, no accretion | 2050, keep-up | 2100, no accretion | 2100, keep-up |
|---|---|---|---|---|
| SSP1-2.6 | 2.17 | 0.18 | 8.33 | 0.62 |
| SSP2-4.5 | 2.25 | 0.20 | 10.44 | 1.58 |
| SSP5-8.5 | 2.69 | 0.49 | 16.05 | 5.16 |

**Site exposure under SSP5-8.5 at 2100.** R<sub>s</sub> is the relative sea-level rise applied at each site (AR6
median regional projection plus vertical land motion); carbon at risk assumes no accretion.

| Site | R<sub>s</sub> (m) | Projected habitat loss (%) | Carbon stock (Mt C) | Carbon at risk (Mt C) | Share of own stock (%) |
|---|---|---|---|---|---|
| Sundarbans | 0.90 | 29.7 | 42.63 | 12.085 | 28.3 |
| Krishna delta | 0.78 | 60.0 | 3.31 | 1.770 | 53.5 |
| Coringa | 0.78 | 28.0 | 4.19 | 1.042 | 24.9 |
| Gulf of Kachchh | 0.66 | 13.6 | 4.57 | 0.537 | 11.8 |
| Bhitarkanika | 0.85 | 19.3 | 3.52 | 0.519 | 14.8 |
| Muthupet | 0.79 | 37.8 | 0.34 | 0.100 | 29.5 |
| **Total** | | | **58.56** | **16.053** | |

The Sundarbans has the largest absolute exposure and the Krishna delta the largest exposure relative to its own
stock. Carbon at risk is the carbon associated with pixels projected to lose habitat; it is not an emission
estimate, because the fate of soil carbon after habitat loss is not modelled. Full results, uncertainty analyses
and sensitivity tests are given in the [report](docs/Final_Report.docx).

## Methods

### Extent and canopy density
- Seasonal Sentinel-2 and Sentinel-1 composites: ten Sentinel-2 bands, NDVI, EVI, NDMI and the mangrove vegetation
  index (MVI), intra-annual NDVI statistics, GLCM texture, VV, VH and VV−VH backscatter, lidar canopy height,
  elevation and slope.
- Labels: Global Mangrove Watch 2020 mangrove (positive) and ESA WorldCover non-mangrove classes (negative), with a
  50 m boundary zone excluded.
- Random Forest with 200 trees and balanced class weights; five-fold spatial-block cross-validation with 5 km
  blocks.
- Canopy density classes from NDVI thresholds of 0.3, 0.5 and 0.7, evaluated against GEDI L2B canopy cover.

### Biomass and ecosystem carbon
- Training labels: GEDI L4A footprints passing the quality and degrade flags, with sensitivity above 0.9, inside
  the mapped mangrove.
- Stacking ensemble of Random Forest (500 trees), gradient boosting and a fully connected neural network, combined
  by ridge regression on out-of-fold predictions; one model per site with at least 50 footprints.
- Total carbon: C<sub>total</sub> = CF · (1 + ρ) · AGB + SOC, with CF = 0.451 (IPCC, 2014), site-specific
  root-to-shoot ratio ρ, and soil organic carbon to 1 m from Maxwell et al. (2023).
- Bias correction: a site factor f = 1 / median(L<sub>i</sub> / R<sub>i</sub>) of mapped to reference biomass at
  matched footprints, with 90% confidence intervals from 2,000 bootstrap resamples (site-specific where at least
  100 footprints match, pooled otherwise).

### Coastal vulnerability index
- Six components normalised to 0–1 over the pooled pixels of all sites. Sea-level-rise exposure is
  I<sub>SLR</sub> = clip(1 − e / h<sub>max</sub>, 0, 1), where h<sub>max</sub> is the AR6 median rise to 2050 under
  SSP5-8.5 plus land motion (at least 0.1 m). Cyclone exposure uses a wind-weighted Gaussian kernel (50 km) on
  IBTrACS best-track positions. Salinity is the dry-season index SI = √(B4 · B3) at 20 m (January–May median,
  2020–2024).
- Weighting schemes: equal (the mapped index), supervised logistic regression (used for prioritisation), entropy
  and principal-component weights.
- Skill: AUC against observed Global Mangrove Watch loss under five-fold spatial-block cross-validation, over
  cumulative and consecutive windows, with each component removed in turn and scored alone.

### Habitat projection
- A ConvLSTM biomass forecast was benchmarked against persistence before the projection approach was chosen; it did
  not outperform persistence at any site, so an occurrence ensemble was used.
- Occurrence ensemble on elevation and distance to water: Random Forest, extremely randomised trees, gradient
  boosting, GLM, GAM and MaxEnt; members with AUC ≥ 0.70 are retained and AUC-weighted.
- Relative-niche squeeze: a mangrove pixel is lost when P(e, d) ≥ 0.5 and P(e − R<sub>s</sub>, d) < 0.5, where
  R<sub>s</sub> is the AR6 median regional rise at the nearest grid point plus the site's vertical land motion.
- Horizons 2050 and 2100 (with 2030, 2040 and 2070 for the trajectory); a datum-referenced tidal-frame formulation
  is used as a sensitivity analysis.

### Carbon at risk and conservation priority
- Carbon at risk: ΔC = Σ C<sub>total</sub>(i) · a<sub>i</sub> over the projected loss pixels, partitioned into
  biomass and soil carbon.
- Accretion end-members: none, or keep-up at 6 mm yr⁻¹.
- Priority scores: PS<sub>abs</sub> = ΔC(k) / max ΔC · V(k) and PS<sub>prop</sub> = ΔC(k) / C<sub>stock</sub>(k) ·
  V(k), with V the supervised vulnerability score.

## Data sources

| Dataset | Source | Use |
|---|---|---|
| Sentinel-2 MSI L2A and cloud probability | `COPERNICUS/S2_SR_HARMONIZED`, `COPERNICUS/S2_CLOUD_PROBABILITY` | optical predictors, salinity index, cloud masking |
| Sentinel-1 SAR GRD | `COPERNICUS/S1_GRD` | radar backscatter predictors |
| Landsat 5/7/8/9 Collection 2 Level 2 | `LANDSAT/{LT05,LE07,LC08,LC09}/C02/T1_L2` | vegetation-index trends; 2000–2003 salinity index |
| GEDI L4A, L2A, L2B | `LARSE/GEDI/GEDI04_A_002_MONTHLY`, `LARSE/GEDI/GEDI02_A_002_MONTHLY`, `LARSE/GEDI/GEDI02_B_002_MONTHLY` | biomass labels, canopy height, canopy-cover reference |
| Global Mangrove Watch v3 | `projects/sat-io/open-datasets/GMW/extent/GMW_V3` | positive labels; observed loss for validation |
| ESA WorldCover v200 | `ESA/WorldCover/v200` | negative labels |
| FABDEM | `projects/sat-io/open-datasets/FABDEM` | elevation and slope |
| ERA5-Land monthly | `ECMWF/ERA5_LAND/MONTHLY_AGGR` | air-temperature and precipitation anomalies |
| NOAA OISST v2.1 | `NOAA/CDR/OISST/V2_1` | sea-surface-temperature anomalies |
| NEX-GDDP-CMIP6 | `NASA/GDDP-CMIP6`, NASA NCCS | scenario climate for the biomass-forecast benchmark |
| IPCC AR6 sea-level projections | Garner et al. (2021), Zenodo 10.5281/zenodo.5914709 | relative sea-level rise |
| VIIRS night-time lights | `NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG` | anthropogenic pressure |
| ALOS PALSAR yearly mosaic | `JAXA/ALOS/PALSAR/YEARLY/SAR` | L-band biomass-predictor test |
| Mangrove soil organic carbon | Maxwell et al. (2023), Zenodo 10.5281/zenodo.7727569 | soil carbon to 1 m and its prediction intervals |
| Reference mangrove biomass | Simard et al. (2019), `projects/sat-io/.../global_mangrove_distribution/agb` | biomass bias correction |
| IBTrACS v04r01 (North Indian) | NOAA NCEI | tropical-cyclone exposure |

Full asset identifiers are listed in [`code/config/datasets.yaml`](code/config/datasets.yaml). No data or model
outputs are distributed with this repository; every product is regenerated from the sources above.

## Repository structure

```
.
├── README.md
├── LICENSE
├── docs/
│   ├── Final_Report.docx          final project report
│   └── Final_Presentation.pdf     final presentation
└── code/
    ├── run_all.sh                 submits the core pipeline (phases P0–P8) as a SLURM dependency chain
    ├── setup_env.sh               creates the Python virtual environment
    ├── requirements.txt           Python dependencies
    ├── config/                    pipeline, site, dataset and parameter configuration
    ├── src/mangrove/              Python package
    ├── scripts/                   analysis scripts behind the reported results
    ├── slurm/                     SLURM batch scripts
    └── tests/                     unit tests and a synthetic end-to-end test
```

| Package module | Contents |
|---|---|
| `mangrove/pipeline.py` | orchestrator for phases P0–P8 |
| `mangrove/download/` | Earth Engine exports (Sentinel, Landsat, GEDI, climate, ancillary) and downloads of external sources |
| `mangrove/process/` | composites, features, labels, raster handling, climate anomalies, CMIP6 processing, tiling |
| `mangrove/model/` | extent Random Forest, biomass stacking ensemble, vulnerability index, ConvLSTM and baselines, spatial cross-validation |
| `mangrove/analysis/` | carbon stocks, carbon at risk, validation, cyclone validation, temporal benchmark |
| `mangrove/runners/` | module runners called by the pipeline phases |
| `mangrove/plugins/` | registries of exporters, data sources, models, carbon pools, vulnerability components, channels, figures and storage |
| `mangrove/viz/` | figure generation and theme |

## Requirements

- Linux with Python 3.12.
- Python packages listed in [`code/requirements.txt`](code/requirements.txt), including `earthengine-api`,
  `scikit-learn`, `xgboost`, `torch`, `rasterio`, `geopandas`, `xarray`, `elapid` and `pygam`.
- A Google Earth Engine account with a registered Cloud project.
- [rclone](https://rclone.org/) configured with a Google Drive remote; exported and intermediate products are
  stored on Drive.
- A SLURM cluster for the batch scripts, and an NVIDIA GPU for the ConvLSTM phase (P7). The largest sites need
  tens of gigabytes of memory and disk.

## Installation

```bash
git clone <repository-url>
cd mangrove-blue-carbon-india/code
./setup_env.sh                 # creates .venv and installs requirements.txt
source .venv/bin/activate
export PYTHONPATH="$PWD/src"
```

`setup_env.sh` installs the CUDA build of PyTorch when an NVIDIA driver is present and the CPU build otherwise
(`GPU=1` or `GPU=0` forces either). Set `PYBIN` to choose the Python interpreter and `FORCE=1` to reinstall.

## Configuration

| File | Purpose |
|---|---|
| `config/pipeline.yaml` | Earth Engine project, Drive remote, working paths, cluster settings, time windows, scenarios, climate models and model hyperparameters |
| `config/sites.yaml` | site keys, bounding boxes and area-of-interest buffer |
| `config/regions.yaml` | region attributes such as the cyclone basin |
| `config/datasets.yaml` | Earth Engine asset identifiers and external endpoints |
| `config/params_v4.yaml` | parameter set used for the reported results, with a source for every value: carbon fraction, root-to-shoot ratios, vertical land motion, mean spring tidal range, soil-carbon uncertainty and sensitivity ranges |
| `config/params_v3.yaml` | previous parameter set, used only by the parity checks |

Before running:

1. **Earth Engine project.** Replace `YOUR_GEE_PROJECT_ID` in `config/pipeline.yaml`, or set
   `MANGROVE_GEE__PROJECT`. The standalone export scripts and `slurm/gee_export_v2.sbatch` also set this variable
   to the placeholder and need the same replacement.
2. **Authentication.** Run `earthengine authenticate` once, or use a service account by setting
   `GEE_SERVICE_ACCOUNT` and `GEE_SERVICE_ACCOUNT_KEY`.
3. **Storage.** Set the rclone remote and root folder under `drive:` in `config/pipeline.yaml`.
4. **Paths.** Set `paths.scratch_root` for the pipeline. The analysis scripts and batch jobs read the project root
   from `MANGROVE_ROOT` and expect this `code/` folder at `$MANGROVE_ROOT/code`, with data and outputs under
   `$MANGROVE_ROOT/data` and `$MANGROVE_ROOT/outputs`.
5. **Cluster.** The `#SBATCH` directives in `slurm/` and the `compute:` block of `config/pipeline.yaml` (account,
   partition, QoS, node list) refer to the cluster used for this project and must be adapted.

Any configuration key can be overridden with an environment variable of the form `MANGROVE_<SECTION>__<KEY>`, for
example `MANGROVE_PATHS__SCRATCH_ROOT=/path/to/workdir`.

## Usage

### Tests

```bash
cd code
pip install pytest
PYTHONPATH=src python -m pytest tests
PYTHONPATH=src python tests/synthetic_e2e.py    # phases P4–P8 on synthetic data; no Earth Engine, Drive or GPU
```

`tests/test_params.py::test_params_v3_equals_the_v3_sources` reads `data/tidal_datum.json`, which the pipeline
produces, and fails on a fresh checkout.

### Core pipeline

| Phase | Step |
|---|---|
| P0 | setup: folders, Drive folder, Earth Engine authentication check |
| P1 | areas of interest and training labels |
| P2 | Earth Engine exports (Sentinel-2, Sentinel-1, Landsat, GEDI, FABDEM, climate, VIIRS, PALSAR) |
| P3 | external downloads (CMIP6, IBTrACS, soil organic carbon, PSMSL, NEX-GDDP SSP1-2.6) |
| P4 | Module 1: extent and canopy density |
| P5 | Module 2: above-ground biomass and total carbon |
| P6 | Module 3: vulnerability index |
| P7 | Module 4: ConvLSTM projection (GPU) |
| P8 | synthesis: carbon at risk and figures |

```bash
SUBMIT=0 ./run_all.sh                                   # print the job plan without submitting
./run_all.sh                                            # submit P0–P8 for all sites
./run_all.sh --sites sundarbans bhitarkanika            # a subset of sites
python -m mangrove.pipeline --phases P4 P5 --sites coringa   # run phases directly
```

### Reported results

The numbers in the report come from the analysis scripts in `code/scripts/`, run with
`config/params_v4.yaml`. The batch scripts in `code/slurm/` record the order and arguments used; they run from
`$MANGROVE_ROOT`.

1. `scripts/rslr_grid_v4_ar6.py`: per-site relative sea-level rise from the AR6 regional projections plus vertical
   land motion.
2. `slurm/v4_a_carbon.sbatch`, then `slurm/v4_a2_carbon.sbatch`: carbon maps with the carbon fraction,
   root-to-shoot ratios, soil-carbon prediction intervals and the soil-gap fill.
3. `slurm/v4_c_main.sbatch`: habitat projection at the six carbon sites, carbon-at-risk bounds, bias-corrected
   carbon at risk, the horizon trajectory and the stock check.
4. `slurm/v4_d_index.sbatch`: sea-level-rise component of the vulnerability index and rescoring of the index.
5. `slurm/v4_e_vlm_sens.sbatch`: sensitivity to the low and high vertical-land-motion values.
6. `slurm/v4_f_tidal.sbatch`: tidal-frame comparison.
7. `slurm/v4_g_mvi.sbatch` and `slurm/v4_h_table4.sbatch`: vulnerability-index coefficients, site means and maps,
   and the entropy and principal-component configurations.

`slurm/v4_b_parity.sbatch` reruns the projection and carbon-at-risk steps with `config/params_v3.yaml` and compares
every number with the previous outputs, exactly and within a stated tolerance, using `scripts/parity_compare.py`.

| Analysis | Main scripts |
|---|---|
| Canopy density against lidar canopy cover | `density_cover_export.py`, `density_calibrate.py`, `density_cover_characterize.py`, `cover_model_feasibility.py` |
| Biomass models, lidar bias and its correction | `agb_bias.py`, `simard_export.py`, `agb_remap_v3.py`, `agb_factor_rebase.py`, `agb_factors_v3.py`, `agb_correct.py`, `agb_regression.py`, `agb_lband_eval.py` |
| Carbon stocks | `maxwell_bounds_clip.py`, `carbon_total_v4.py`, `diag_soc_gap.py` |
| Vulnerability-index validation | `mvi_longwindow_validate.py`, `mvi_multiwindow.py`, `export_gmw_midepochs.py`, `mvi_loco.py`, `slr_component_v4.py`, `slr_rescore_v3.py`, `mvi_rebuild_v4.py`, `table4_rescore_v4.py` |
| Salinity component | `salinity_s2_export.py`, `salinity_s2_test.py`, `mvi_add_salinity.py`, `landsat_si_composite.py`, `salinity_leakage_compare.py` |
| Temporal-overlap checks | `sensitivity_pre2020.py`, `sensitivity_leakage_compare.py`, `sensitivity_leakage_config_a.py` |
| Cyclone component cross-check | `run_cyclone_validation.py` |
| ConvLSTM benchmark | `run_module4.py`, `run_temporal_benchmark.py` |
| Occurrence ensemble and habitat squeeze | `occurrence_skill_test.py`, `sdm_pivot.py`, `sdm_projection_v2.py`, `diag_kachchh_b2.py` |
| Tidal-frame comparison | `o4o5_tidal.py`, `params_v4_derive.py` |
| Carbon at risk, accretion bounds and trajectory | `o4o5_bounds_v2.py`, `agb_correct.py`, `o4o5_horizons.py` |

## Scope and limitations

- Corrected biomass is anchored to a field-calibrated reference product from 2000 at 30 m, not to contemporary
  field plots; a single factor per site is a first-order adjustment.
- The salinity component is a relative dry-season index and is not calibrated against soil electrical
  conductivity.
- One relative sea-level-rise increment is applied per site; vertical land motion is measured only at the
  Sundarbans and the Godavari delta.
- The occurrence ensemble represents sea-level-rise squeeze through elevation and distance to water; it does not
  simulate shifts in thermal or precipitation niches, and the 0.5 suitability threshold is not varied.
- Carbon at risk is not an emission estimate; the fate of soil carbon after habitat loss is not modelled.

## Citation

```bibtex
@techreport{agrawal2026mangrove,
  author      = {Agrawal, Vishakha},
  title       = {Earth Observation-Based Assessment of Mangrove Extent, Ecosystem Carbon Stocks,
                 Coastal Vulnerability and Sea-Level-Rise Exposure across India},
  institution = {International Institute of Information Technology, Hyderabad},
  type        = {B.Tech Project Report},
  year        = {2026}
}
```

## License

The code is released under the [MIT License](LICENSE). The datasets used by the code remain subject to the
licences and terms of their providers.

## Acknowledgements

Open datasets were provided by the European Space Agency and the Copernicus Programme, NASA, USGS, the University
of Maryland, Global Mangrove Watch, ESA WorldCover, ECMWF, NOAA, the World Climate Research Programme and JAXA.
The NASA Sea Level Change Team develops and hosts the IPCC AR6 Sea Level Projection Tool. Computation used Google
Earth Engine and the Ada high-performance computing cluster at IIIT Hyderabad; Landsat imagery for the
salinity-index comparison was accessed through the Microsoft Planetary Computer.
