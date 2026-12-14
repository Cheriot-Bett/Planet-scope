"""Biyo-fadhiisiga before and after rehabilitation (rebuilt mid-2024, completed January 2025), from Sentinel-2 SWIR.
PlanetScope starts only in January 2025, so the 'before' record is Sentinel-2 alone. Same per-pixel test as
s2_pixel_check.py: open water confirmed when a 20 m pixel >= 50 % inside the (post-rehabilitation) reservoir outline
has B11 < 0.08; outline shifted by the co-registration offset found there (+10 m, +10 m).
Periods: before = Jul 2023 - May 2024; works = Jun - Dec 2024; after = Jan 2025 onward. The SWIR test is one-way
(glint Jun-Sep, high turbidity Mar-May), so seasons are compared like for like, mainly October to February.
Outputs: outputs/sentinel2/biyo_rehab.csv, biyo_rehab_summary.txt, outputs/figures/fig_biyo_rehab.png"""
import glob, os
from pathlib import Path
import numpy as np, pandas as pd, rasterio
from affine import Affine
from rasterio.warp import reproject, Resampling
from scipy import ndimage
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.dates as mdates
ROOT = Path(__file__).resolve().parents[1]; S = "Biyo-fadhiisiga"
disc = lambda q: np.hypot(*np.mgrid[-q:q + 1, -q:q + 1]) <= q
with rasterio.open(ROOT / f"outputs/basins/{S}_basin.tif") as b: basin = b.read(1).astype(bool); btr, bcrs = b.transform, b.crs
res = basin & ndimage.binary_dilation(ndimage.binary_opening(basin, disc(12)), disc(2))
btr = Affine.translation(10, 10) * btr
rows = []
for fp in sorted(glob.glob(str(ROOT / f"data/sentinel2/{S}/*_38PMR.tif"))):
    with rasterio.open(fp) as s: a = s.read().astype(float); tr, crs = s.transform, s.crs
    frac = np.zeros(a.shape[1:], "float32")
    reproject(res.astype("float32"), frac, src_transform=btr, src_crs=bcrs, dst_transform=tr, dst_crs=crs, resampling=Resampling.average)
    inn = frac >= 0.5
    bad = np.isin(a[6], [0, 3, 8, 9, 10]) | (a[:6] <= 0).any(0)
    if bad[ndimage.binary_dilation(inn, iterations=3)].any(): continue
    sw1, nir = a[4] / 1e4, a[3] / 1e4
    if np.median(nir[inn]) > 0.3: continue
    rows.append(dict(date=pd.to_datetime(os.path.basename(fp)[:8]), sw1_min=sw1[inn].min(), water_px_m2=400 * int((sw1[inn] < 0.08).sum())))
t = pd.DataFrame(rows).drop_duplicates("date").sort_values("date")
t["period"] = np.where(t.date < "2024-06-01", "before", np.where(t.date < "2025-01-01", "works", "after"))
t["water"] = t.sw1_min < 0.08; m = t.date.dt.month
t["season"] = np.select([m.isin([10, 11, 12, 1, 2]), m.isin([3, 4, 5])], ["Oct-Feb", "Mar-May"], "Jun-Sep")
t.to_csv(ROOT / "outputs/sentinel2/biyo_rehab.csv", index=False)
g = t.groupby(["period", "season"]).agg(n=("water", "size"), confirmed=("water", "sum"), frac=("water", "mean"),
                                        median_px_m2_when_water=("water_px_m2", lambda x: x[x > 0].median()))
# by wet season (Oct-Feb windows)
t["wy"] = np.where(m >= 10, t.date.dt.year, t.date.dt.year - 1)
w = t[t.season == "Oct-Feb"].groupby("wy").agg(n=("water", "size"), confirmed=("water", "sum"), max_px_m2=("water_px_m2", "max"), min_sw1=("sw1_min", "min"))
txt = g.round(2).to_string() + "\n\nOct-Feb windows (labelled by October year):\n" + w.round(3).to_string() + f"\n\nreservoir outline {res.sum()*9:.0f} m2\n"
open(ROOT / "outputs/sentinel2/biyo_rehab_summary.txt", "w").write(txt); print(txt)
fig, ax = plt.subplots(figsize=(10, 3.6))
for p, c in [("before", "#999999"), ("works", "#d9a441"), ("after", "#1f4e9c")]:
    d = t[t.period == p]; ax.plot(d.date, d.sw1_min, "o", ms=4, color=c, label={"before": "before rehabilitation", "works": "rebuilding (Jun–Dec 2024)", "after": "after completion"}[p])
ax.axhline(0.08, color="k", ls="--", lw=1); ax.text(t.date.min(), 0.081, " open water below this line", fontsize=8, va="bottom")
for y in range(2023, 2027): ax.axvspan(pd.Timestamp(f"{y}-06-01"), pd.Timestamp(f"{y}-09-30"), color="0.9", lw=0, zorder=0)
ax.set_ylabel("Darkest SWIR1 pixel in basin"); ax.set_ylim(0, min(0.4, t.sw1_min.max() * 1.05)); ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper left")
ax.spines[["top", "right"]].set_visible(False); ax.grid(alpha=.3); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
fig.tight_layout(); fig.savefig(ROOT / "outputs/figures/fig_biyo_rehab.png", dpi=180)
