"""Per-pixel Sentinel-2 SWIR check (complements s2_swir_check.py, whose basin MEDIAN is diluted by mixed
water/slope pixels at small dams). For each clear date: the darkest SWIR1 (B11) and SWIR2 (B12) pixels
inside the reservoir outline (20 m pixels >= 50 % inside), and the area of pixels with SWIR1 < 0.08
(open water at 20 m: SWIR1 0.02-0.06 in the field-confirmed full Shansha-cade, Oct-Nov 2026).
Co-registration: PlanetScope outlines and Sentinel-2 differ by up to ~1 S2 pixel. For each dam the outline is
shifted (10 m steps, within +/-40 m) to minimise the mean multi-date median SWIR1 inside it; shift reported.
Output: outputs/sentinel2/swir_pixels_all.csv, outputs/sentinel2/coreg_shifts.csv"""
import glob, os
from pathlib import Path
import numpy as np, pandas as pd, rasterio
from affine import Affine
from rasterio.warp import reproject, Resampling
from scipy import ndimage
ROOT = Path(__file__).resolve().parents[1]
disc = lambda q: np.hypot(*np.mgrid[-q:q + 1, -q:q + 1]) <= q
TILE = {"Shansha-cade": "38PNQ"}
rows, shifts = [], []
for S in ["Illinta", "Ijaara", "Wado-makahil", "Biyo-fadhiisiga", "Higlada", "Taalo-Buur", "Shansha-cade"]:
    with rasterio.open(ROOT / f"outputs/basins/{S}_basin.tif") as b: basin = b.read(1).astype(bool); btr, bcrs = b.transform, b.crs
    res = basin if S == "Illinta" else basin & ndimage.binary_dilation(ndimage.binary_opening(basin, disc(12)), disc(2))
    files = sorted(glob.glob(str(ROOT / f"data/sentinel2/{S}/*_{TILE.get(S, '*')}.tif")))
    ref_tile = files[len(files) // 2].split("_")[-1]; files = [f for f in files if f.endswith(ref_tile)]   # one tile per dam
    stack = []
    for fp in files:
        with rasterio.open(fp) as s: a = s.read().astype(float); tr, crs = s.transform, s.crs
        if not (np.isin(a[6], [0, 3, 8, 9, 10]).any() or (a[:6] <= 0).any()): stack.append(a[4] / 1e4)
    med = np.median(stack, 0)
    best = None
    for dx in range(-40, 41, 10):
        for dy in range(-40, 41, 10):
            fr = np.zeros(med.shape, "float32")
            reproject(res.astype("float32"), fr, src_transform=Affine.translation(dx, dy) * btr, src_crs=bcrs,
                      dst_transform=tr, dst_crs=crs, resampling=Resampling.average)
            sc = (fr * med).sum() / fr.sum()
            if best is None or sc < best[0]: best = (sc, dx, dy)
    shifts.append(dict(site=S, dx_m=best[1], dy_m=best[2], tile=ref_tile[:-4], n_clear=len(stack)))
    btr = Affine.translation(best[1], best[2]) * btr
    pl = pd.read_csv(ROOT / "outputs/areas/areas_all.csv", parse_dates=["date"]); pl = pl[pl.site == S].set_index("date").area_main_m2.sort_index()
    for fp in files:
        with rasterio.open(fp) as s: a = s.read().astype(float); tr, crs = s.transform, s.crs
        frac = np.zeros(a.shape[1:], "float32")
        reproject(res.astype("float32"), frac, src_transform=btr, src_crs=bcrs, dst_transform=tr, dst_crs=crs, resampling=Resampling.average)
        inn = frac >= 0.5
        bad = np.isin(a[6], [0, 3, 8, 9, 10]) | (a[:6] <= 0).any(0)
        if bad[ndimage.binary_dilation(inn, iterations=3)].any(): continue
        sw1, sw2, nir = a[4] / 1e4, a[5] / 1e4, a[3] / 1e4
        if np.median(nir[inn]) > 0.3: continue   # haze
        d = pd.to_datetime(os.path.basename(fp)[:8])
        near = pl.iloc[np.argmin(abs(pl.index - d))]; dd = int(min(abs(pl.index - d)).days)
        rows.append(dict(site=S, date=d, n_in=int(inn.sum()), sw1_min=sw1[inn].min(), sw2_min=sw2[inn].min(),
                         sw1_p25=np.percentile(sw1[inn], 25), sw1_med=np.median(sw1[inn]),
                         water_px_m2=400 * int((sw1[inn] < 0.08).sum()),
                         planet_m2=near if dd <= 3 else np.nan, reservoir_m2=res.sum() * 9))
t = pd.DataFrame(rows).drop_duplicates(["site", "date"]); t.to_csv(ROOT / "outputs/sentinel2/swir_pixels_all.csv", index=False)
pd.DataFrame(shifts).to_csv(ROOT / "outputs/sentinel2/coreg_shifts.csv", index=False)
print(pd.DataFrame(shifts).to_string(index=False)); print(len(t), "clear site-dates")
