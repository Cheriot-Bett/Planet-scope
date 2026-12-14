"""Which Sabowanaag dam is which? Water at the eastern and western Sabowanaag dams in the same four
PlanetScope scenes of November 2024 (the month of the field survey).

Water = relative NDWI > 0.15 (ring 250-700 m from each dam, same scene) or NDVI < 0 (turbid-water term),
taken as the connected water body touching the dam centre (within 60 m), so nearby ponds are excluded.
Volumes by the inventory rule (1.585 x area) for comparison with the survey's two 'current water' values
(Sabowanaag dam 1,521 m3 of 3,549; Sabowanaag 2 8,960 m3 of 17,919).
Output: outputs/measured/sabowanaag_east_check.csv and outputs/figures/fig_sabowanaag_east_check.png"""
import glob, os
from pathlib import Path
import numpy as np, pandas as pd, rasterio
from rasterio.warp import transform
from scipy import ndimage
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
import sys; sys.path.insert(0, str(Path(__file__).parent)); from hafirlib import site_coords
C = site_coords()
DAMS = {"east (OID 744)": ("data/planet_measured/Nov2024_east/Sabowanaag_east", *C["sabowanaag_east"][:2]),
        "west (OID 743, analysed)": ("data/planet_measured/Nov2024/Sabowanaag", *C["measured_dams"]["Sabowanaag"])}
rows, panels = [], []
for lab, (d, la, lo) in DAMS.items():
    for fp in sorted(glob.glob(str(ROOT / d / "*AnalyticMS_SR_clip.tif"))):
        with rasterio.open(fp) as s:
            b = s.read().astype(float) / 1e4; tr = s.transform; crs = s.crs
        udm = fp.replace("AnalyticMS_SR_clip", "udm2_clip")
        x, y = transform("EPSG:4326", crs, [lo], [la]); cx, cy = x[0], y[0]
        R, C = np.mgrid[:b.shape[1], :b.shape[2]]; X = tr.c + (C + .5) * tr.a; Y = tr.f + (R + .5) * tr.e
        dist = np.hypot(X - cx, Y - cy)
        g, r, n = b[1], b[2], b[3]
        ndwi = (g - n) / (g + n + 1e-6); ndvi = (n - r) / (n + r + 1e-6)
        ring = (dist > 250) & (dist < 700) & (n > 0)
        rel = ndwi - np.median(ndwi[ring])
        water = ((rel > 0.15) | (ndvi < 0)) & (dist < 150) & (n > 0)
        lbl, _ = ndimage.label(water)
        keep = np.setdiff1d(np.unique(lbl[(dist < 60) & water]), [0])
        body = np.isin(lbl, keep)
        area = float(body.sum() * abs(tr.a * tr.e))
        rows.append(dict(dam=lab, date=Path(fp).name[:8], water_m2=round(area), inventory_rule_m3=round(1.585 * area),
                         max_rel_ndwi=round(float(rel[dist < 60].max()), 2)))
        if Path(fp).name.startswith("20241113"):
            win = dist < 160
            rr, cc = np.where(win); sl = (slice(rr.min(), rr.max() + 1), slice(cc.min(), cc.max() + 1))
            rgb = np.clip(np.dstack([b[2], b[1], b[0]])[sl] / 0.25, 0, 1)
            panels.append((lab, rgb, rel[sl], body[sl], area))
df = pd.DataFrame(rows); df.to_csv(ROOT / "outputs/measured/sabowanaag_east_check.csv", index=False)
print(df.to_string(index=False))
print(df.groupby("dam")[["water_m2", "inventory_rule_m3"]].agg(["min", "max"]))

fig, ax = plt.subplots(2, len(panels), figsize=(5 * len(panels), 9.5), squeeze=False)
for j, (lab, rgb, rel, body, area) in enumerate(panels):
    ax[0, j].imshow(rgb); ax[0, j].set_title(f"Sabowanaag {lab}\nPlanetScope 13 Nov 2024", fontsize=11)
    im = ax[1, j].imshow(rel, cmap="RdBu", vmin=-0.3, vmax=0.6); ax[1, j].contour(body, [0.5], colors="gold", linewidths=1.2)
    ax[1, j].set_title(f"relative NDWI; mapped water {area:,.0f} m²", fontsize=11)
    for a in ax[:, j]: a.set_xticks([]); a.set_yticks([])
    ax[0, j].plot([rgb.shape[1] - 5 - 50 / 3, rgb.shape[1] - 5], [rgb.shape[0] - 6] * 2, color="w", lw=3)
    ax[0, j].text(rgb.shape[1] - 5 - 25 / 3, rgb.shape[0] - 9, "50 m", color="w", ha="center", fontsize=9)
fig.colorbar(im, ax=ax[1, :].tolist(), shrink=0.8, label="relative NDWI")
fig.savefig(ROOT / "outputs/figures/fig_sabowanaag_east_check.png", dpi=150, bbox_inches="tight")
