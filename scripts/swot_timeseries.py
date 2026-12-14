"""Build per-dam SWOT time series (water surface elevation + water area) from PIXC extracts.

WSE = height - geoid - solid_earth_tide - load_tide_fes - pole_tide   (SWOT PIXC convention;
height_cor_xover is already applied in `height`, and contains fill values here).
Water pixels: classification 3 (water_near_land), 4 (open_water), 5 (dark_water),
6/7 (low-coherence water), within R_M of the dam centre.
Area  = sum(pixel_area * water_frac) for classes 3, 5, 6 (edge pixels) + sum(pixel_area) for 4, 7
        (standard SWOT area convention), clipped water_frac to [0, 1].
WSE   = median of water pixels after removing outliers > 3 * MAD from the median.
Output: outputs/swot_timeseries.csv, outputs/swot_timeseries.png
"""
from pathlib import Path
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"; OUT.mkdir(exist_ok=True)
R_M = {"Qolujeed_4": 90.0, "Dam_12": 80.0, "Dam_9": 85.0}   # ~ half-diagonal of mapped footprint
WATER = [3, 4, 5, 6, 7]

d = pd.concat([pd.read_parquet(f) for f in glob.glob(str(ROOT / "data/swot_extract/*.parquet"))], ignore_index=True)
d = d[d.dam.isin(R_M)]
d["date"] = pd.to_datetime(d.granule.str.split("_").str[7].str[:8])
d["wse"] = d.height - d.geoid - d.solid_earth_tide - d.load_tide_fes - d.pole_tide
d["r"] = np.hypot(d.x_m, d.y_m)

rows = []
for (dam, date, gran), g in d.groupby(["dam", "date", "granule"]):
    g = g[(g.r <= R_M[dam]) & g.classification.isin(WATER)]
    n = len(g)
    if n == 0:
        rows.append(dict(dam=dam, date=date, granule=gran, n_water=0)); continue
    wf = g.water_frac.clip(0, 1)
    area = float(np.where(g.classification.isin([4, 7]), g.pixel_area, g.pixel_area * wf).sum())
    h = g.wse.values
    med = np.median(h); mad = np.median(np.abs(h - med)) * 1.4826
    keep = np.abs(h - med) <= max(3 * mad, 0.25)
    rows.append(dict(dam=dam, date=date, granule=gran, n_water=n, n_used=int(keep.sum()),
                     wse_m=float(np.median(h[keep])), wse_mad_m=float(mad),
                     wse_se_m=float(1.2533 * np.std(h[keep]) / np.sqrt(keep.sum())) if keep.sum() > 1 else np.nan,
                     area_m2=area, cross_track_km=float(g.cross_track.mean() / 1000)))
ts = pd.DataFrame(rows).sort_values(["dam", "date"])
# keep latest processing version when a date was reprocessed
ts = ts.sort_values("granule").groupby(["dam", "date"]).tail(1).sort_values(["dam", "date"])
ts.to_csv(OUT / "swot_timeseries.csv", index=False)

fig, axs = plt.subplots(len(R_M), 2, figsize=(12, 3.0 * len(R_M)), sharex=True)
for (dam, _), ax in zip(R_M.items(), axs):
    t = ts[ts.dam == dam]; ok = t.n_water >= 5
    ax[0].errorbar(t.date[ok], t.wse_m[ok], yerr=t.wse_mad_m[ok], fmt="o-", ms=3, lw=0.8, capsize=2)
    ax[0].set_ylabel("WSE (m)"); ax[0].set_title(f"{dam}: water surface elevation")
    ax[1].bar(t.date, t.area_m2, width=8, color="tab:blue")
    ax[1].set_ylabel("SWOT water area (m²)"); ax[1].set_title(f"{dam}: water area (n dates with ≥5 water px: {ok.sum()}/{len(t)})")
fig.tight_layout(); fig.savefig(OUT / "swot_timeseries.png", dpi=150)
print(ts.groupby("dam").agg(dates=("date", "nunique"), with_water=("n_water", lambda s: (s >= 5).sum()),
                            wse_min=("wse_m", "min"), wse_max=("wse_m", "max"),
                            area_max=("area_m2", "max"), mad_median=("wse_mad_m", "median")).round(2))
