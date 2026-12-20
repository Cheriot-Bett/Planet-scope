# Planet-scope: monitoring hafir water storage in Somaliland

Code for *Monitoring hafir water storage in the Horn of Africa: a test in Somaliland with PlanetScope, a fine-tuned RiverScope model and satellite altimetry* (Cheruiyot, CEE 697-RS, 2026).

The pipeline maps water in small, turbid excavated reservoirs (hafirs) from 3 m PlanetScope imagery, converts water area to depth and volume from basin geometry, and tests Sentinel-2 shortwave infrared, SWOT and ICESat-2 as independent checks.

## Data in this repository

Shared by the Pharo Foundation for this study.

| File | Contents |
|---|---|
| `data/study_sites.csv` | Coordinates of the 13 study sites: seven Pharo hafirs, two inventory dams in the SWOT swath, three field-measured dams and the eastern Sabowanaag basin |
| `data/basin_dimensions.csv` | Bed and top length and width and depth: design dimensions for the Pharo hafirs, measured dimensions (January 2026) for the three field-measured dams |
| `data/illinta_field.csv` | Illinta field water-level record (top and bottom dimensions, depth, area and volume per reading), August 2022 to June 2024 |
| `data/chirps_daily.csv` | CHIRPS v2.0 daily rainfall (Funk et al., 2015; ~5 km) at each of the nine dams, June 2023 to November 2026, from Google Earth Engine (`UCSB-CHG/CHIRPS/DAILY`); written by `rain_vs_fill.py` |
| `data/inventory_dams.csv` | The Pharo Foundation inventory of 1,024 dams and hafirs in Somaliland: location, administrative area, outline area, inventory volume estimate (1.585 × area), shape, lining, silt trap, fence, embankment condition, land cover. Two privately owned dams named after individuals are anonymised (`Private dam <OID>`). |
| `planet_aoi/*.geojson` | Site points used to search and clip imagery |
| `config/sites.json` | Coordinates used by the SWOT, ICESat-2 and field-measured-dam scripts |

## What is not in this repository

| Not included | Why | How to get it |
|---|---|---|
| PlanetScope imagery and the labels drawn on it | Licensed (University of Massachusetts Amherst research licence); cannot be redistributed | Your own Planet access; `scripts/planet_search.py` lists the scenes |
| Sentinel-2, SWOT, ICESat-2 | Public, large | `s2_fetch.py`, `swot_extract.py`, `icesat2_fetch.py` |
| Fine-tuned model weights (`checkpoints/*.pt`, ~100 MB each) | Size | On request |
| RiverScope base model and code | Daroya et al. (2025) | RiverScope release (arXiv:2509.02451) |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export RIVERSCOPE_DIR=/path/to/riverscope-models          # RiverScope code + checkpoints/fpn_rn50_imagenet.pth.tar
```

Credentials are read at run time and never stored in the repository: NASA Earthdata from `~/.netrc` (SWOT, ICESat-2) and Planet from `~/.planet_api_key`.

Downloaded imagery and extracts go under `data/` (git-ignored apart from the published tables), fine-tuned folds under `checkpoints/`, and results under `outputs/` (created by the scripts).

## Pipeline, in run order

**1. Imagery and basins**
- `planet_search.py`: find PlanetScope scenes per site
- `coreg.py`: per-scene co-registration to a site reference
- `basin_masks.py`, `fig_silt_trap.py`, `plot_basins.py`: basin outline from wet frequency; silt-trap trimming
- `hafirlib.py`: shared loader (aligned clips, private coordinates)

**2. Labels and model**
- `draft_labels.py` → `calibrate_rule.py` → `apply_review.py`: draft labels from relative NDWI, reviewed set
- `finetune_riverscope.py --fold A|B|C`: fine-tune RiverScope with whole sites held out
- `riverscope_hafir.py`: RiverScope off the shelf
- `test_red_nir.py`, `hybrid_test.py`, `table_persite.py`: turbid-water term, model–index fusion, per-site accuracy

**3. Water area, depth and volume**
- `levelfit.py`: single-level fit of the fused water score
- `predict_areas.py`: water-area time series from every scene (held-out fold per site)
- `illinta_field.py`: parse the original Illinta field workbook into `data/illinta_field.csv` (already provided)
- `volumes.py`: area → depth → volume from design geometry, with uncertainty
- `qolujeed_inflow.py`: fill events at Qolujeed #4

**4. Independent checks**
- Sentinel-2: `s2_fetch.py`, `s2_swir_check.py`, `s2_pixel_check.py`, `measured_s2.py`, `biyo_rehab_s2.py`
- SWOT: `swot_extract.py`, `swot_timeseries.py`, `swot_test.py`; `swot_swath_coverage.py` maps the science-orbit swaths and the high-rate (HR) acquisition mask over Somaliland and lists each dam's passes (needs the AVISO swath shapefiles `sph_science_swath.zip`, `swot_science_hr_Aug2021-v05_shapefile_swath.zip`, `swot_science_hr_Aug2021-v05_shapefile_nadir.zip` and `swot_science_hr_Nov2024-v09-seasonal_swath_shapefile.zip`, unzipped into `data/swot_orbit/dl/`)
- ICESat-2: `icesat2_fetch.py`, `icesat2_dams.py`, `icesat2_inventory.py`, `icesat2_measured.py`, `icesat2_sabowanaag_east.py`

**5. Field-measured dams**
- `measured_quicklook.py`, `measured_check.py`, `measured_compare.py`, `combo_matrix.py`, `sabowanaag_east_check.py`

**6. Figures**
- Rainfall: `rain_vs_fill.py <gcloud project>` fetches CHIRPS daily rain at each basin centroid through Earth Engine (needs `earthengine-api` and an Earth Engine-enabled Google Cloud project; without a project it reuses `data/chirps_daily.csv`) and tests whether mapped fill events follow rain (`outputs/rain/`)
- `fig_study_area.py`, `fig_example_masks.py`, `fig_illinta_validation.py`, `fig_shansha_flood.py`, `fig4_shansha_wide.py`, `explain_riverscope.py` + `explain_occlusion.py`, `fig_storage.py`, `fig_s2_confirm.py`, `fig_measured_icesat2.py`, `fig_method_matrix.py`, `fig_sabowanaag_nov2024.py`, `fig_swot_geometry.py`, `fig_swot_pixel_width.py`

Each script's docstring describes its inputs, method and outputs.

`latex/gdoc_to_latex.py` converts the manuscript from a Google Docs export to LaTeX.

## Citation

Cheruiyot, D. (2026). Monitoring hafir water storage in the Horn of Africa: a test in Somaliland with PlanetScope, a fine-tuned RiverScope model and satellite altimetry. CEE 697-RS final project, University of Massachusetts Amherst.
