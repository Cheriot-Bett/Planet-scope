"""Sentinel-2 SWIR check at Shansha-cade, 2026: does shortwave infrared separate water from a wet floor?
Open water absorbs SWIR (B11 1.6 um, B12 2.2 um) almost completely even when turbid; wet soil reflects
much more. Indices: MNDWI = (G - SWIR1)/(G + SWIR1) (Xu 2006) and the basin SWIR1 relative to the soil.
Reservoir interior = Planet reservoir mask (silt trap removed) resampled to the 20 m S2 grid, >= 90% cover.
One tile (38PNQ) used: the dam lies ~120 m inside the western edge of 38PPQ, where the
windowed read of s2_fetch.py is clipped and mis-registered (PPQ clips are not used); dates with any cloud/shadow (SCL 3,8,9,10) or no data over the basin skipped.
Output: outputs/sentinel2/shansha_swir_2026.csv, outputs/figures/fig_s2_swir_shansha.png"""
import glob, os
from pathlib import Path
import numpy as np, pandas as pd, rasterio
from rasterio.warp import reproject, Resampling
from scipy import ndimage
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import sys
ROOT = Path(__file__).resolve().parents[1]
S = sys.argv[1] if len(sys.argv) > 1 else "Shansha-cade"
TILE = {"Shansha-cade": "38PNQ"}.get(S, "*")
FULL = {"Shansha-cade": 136 * 116, "Taalo-Buur": 120 * 85, "Higlada": 120 * 85, "Biyo-fadhiisiga": 120 * 85, "Ijaara": 132 * 92, "Wado-makahil": 132 * 92, "Illinta": 85 * 70}[S]
with rasterio.open(ROOT / f"outputs/basins/{S}_basin.tif") as b: basin = b.read(1).astype(bool); btr, bcrs = b.transform, b.crs
disc = lambda q: np.hypot(*np.mgrid[-q:q + 1, -q:q + 1]) <= q
res = basin if S == "Illinta" else basin & ndimage.binary_dilation(ndimage.binary_opening(basin, disc(12)), disc(2))
core = res if S == "Illinta" else ndimage.binary_erosion(res, disc(3))   # Illinta too small to erode   # 9 m inside the outline, away from the banks
pl = pd.read_csv(ROOT / "outputs/areas/areas_all.csv", parse_dates=["date"]); pl = pl[pl.site == S].set_index("date").area_main_m2
rows = []
for fp in sorted(glob.glob(str(ROOT / f"data/sentinel2/{S}/*_{TILE}.tif"))):
    with rasterio.open(fp) as s: a = s.read().astype(float); tr, crs = s.transform, s.crs
    frac = np.zeros(a.shape[1:], "float32")
    reproject(core.astype("float32"), frac, src_transform=btr, src_crs=bcrs, dst_transform=tr, dst_crs=crs, resampling=Resampling.average)
    inner = frac >= (0.75 if S == "Illinta" else 0.9)
    cy, cx = ndimage.center_of_mass(inner); R, C = np.mgrid[:inner.shape[0], :inner.shape[1]]; dist = np.hypot(R - cy, C - cx) * 20
    ring = (dist > 250) & (dist < 550)
    scl = a[6]; bad = np.isin(scl, [0, 3, 8, 9, 10]) | (a[:6] <= 0).any(0)
    if inner.sum() < (5 if S == "Illinta" else 8) or bad[inner].any() or bad[ring].mean() > 0.2: continue
    v = {k: np.median(a[i][inner]) / 1e4 for i, k in enumerate(["B", "G", "R", "NIR", "SW1", "SW2"])}
    sv = {k: np.median(a[i][ring & ~bad]) / 1e4 for i, k in enumerate(["B", "G", "R", "NIR", "SW1", "SW2"])}
    d = pd.to_datetime(os.path.basename(fp)[:8])
    near = pl.iloc[np.argmin(abs(pl.index - d))] if len(pl) else np.nan; dd = int(min(abs(pl.index - d)).days)
    rows.append(dict(date=d, n_px=int(inner.sum()), **{f"basin_{k}": v[k] for k in v}, soil_SW1=sv["SW1"], soil_NIR=sv["NIR"],
                     MNDWI=(v["G"] - v["SW1"]) / (v["G"] + v["SW1"]), soil_MNDWI=(sv["G"] - sv["SW1"]) / (sv["G"] + sv["SW1"]),
                     NDWI=(v["G"] - v["NIR"]) / (v["G"] + v["NIR"]), SW1_vs_soil=v["SW1"] / sv["SW1"],
                     planet_area_pct=round(100 * near / FULL) if dd <= 3 else np.nan))
t = pd.DataFrame(rows).drop_duplicates("date"); od = ROOT / "outputs/sentinel2"; od.mkdir(exist_ok=True); t.to_csv(od / f"{S.lower()}_swir.csv", index=False)
print(t[["date", "n_px", "basin_NIR", "basin_SW1", "soil_SW1", "SW1_vs_soil", "MNDWI", "soil_MNDWI", "NDWI", "planet_area_pct"]].round(3).to_string(index=False))

fig, ax = plt.subplots(3, 1, figsize=(12, 9.5), sharex=True)
ax[0].plot(t.date, t.MNDWI, "o-", color="#1f5fa8", label="basin MNDWI (Sentinel-2)"); ax[0].plot(t.date, t.soil_MNDWI, "s--", color="#b5651d", ms=4, label="surrounding soil")
ax[0].axhline(0, color="k", lw=.8); ax[0].set_ylabel("MNDWI"); ax[0].legend(frameon=False, fontsize=9)
ax[1].plot(t.date, t.basin_SW1, "o-", color="#1f5fa8", label="basin SWIR1 (B11)"); ax[1].plot(t.date, t.soil_SW1, "s--", color="#b5651d", ms=4, label="surrounding soil")
ax[1].set_ylabel("SWIR1 reflectance"); ax[1].legend(frameon=False, fontsize=9)
pp = pl[(pl.index >= t.date.min() - pd.Timedelta("5D")) & (pl.index <= t.date.max() + pd.Timedelta("5D"))]
ax[2].plot(pp.index, 100 * pp / FULL, ".-", color="tab:green", label="PlanetScope water area (main method)")
ax[2].set_ylabel("% of full surface"); ax[2].legend(frameon=False, fontsize=9)
for a_ in ax: a_.grid(alpha=.3)
if S == "Shansha-cade":
    for a_ in ax:
        a_.axvspan(pd.Timestamp("2026-10-19"), pd.Timestamp("2026-11-04"), color="tab:blue", alpha=.1)
        a_.axvspan(pd.Timestamp("2026-05-20"), pd.Timestamp("2026-06-20"), color="tab:orange", alpha=.1)
    ax[0].text(pd.Timestamp("2026-10-20"), ax[0].get_ylim()[1] * .9, "field: full\n(21 Oct)", fontsize=9)
fig.suptitle(f"{S}, Sentinel-2 shortwave infrared (20 m), reservoir interior", fontsize=12)
fig.tight_layout(); fig.savefig(ROOT / f"outputs/figures/fig_s2_swir_{S.lower()}.png", dpi=170)
