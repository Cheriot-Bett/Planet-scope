"""Sabowanaag 2 (west, 88 x 88 m top, 78 x 78 m bed), November 2024: PlanetScope true colour with the water
mapped by the FINAL METHOD (three fine-tuned RiverScope fold models averaged, fused with relative NDWI and the
turbid-water term, then the level fit; same code path as measured_compare.py), relative NDWI > 0.15 for comparison,
and the measured top and bed squares, and Sentinel-2 true colour and B11.
For checking why the November 2024 water area converts to almost no volume."""
import glob, json, os
from pathlib import Path
import numpy as np, pandas as pd, rasterio, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import ndimage
ROOT = Path(__file__).resolve().parents[1]
import sys, torch; sys.path.insert(0, str(ROOT / "scripts")); from levelfit import model_from, prob
MODELS = [model_from(torch.load(ROOT / f"checkpoints/hafir_fold{f}_reviewed.pt", map_location="cpu")["state_dict"]) for f in "ABC"]
def rect_uv(X, Y, L):
    u = (X - cx) * np.cos(ang) + (Y - cy) * np.sin(ang); v = -(X - cx) * np.sin(ang) + (Y - cy) * np.cos(ang)
    return (abs(u) <= L / 2) & (abs(v) <= L / 2), u, v
cx, cy, ang = json.load(open(ROOT / "outputs/measured/rectangles.json"))["Sabowanaag"]
A = pd.read_csv(ROOT / "outputs/measured/areas.csv", parse_dates=["date"]); A = A[A.site == "Sabowanaag"]
S2 = pd.read_csv(ROOT / "outputs/measured/s2_areas.csv", parse_dates=[1], header=0); S2 = S2[S2.iloc[:, 0] == "Sabowanaag"]
HALF = 130  # m shown either side of the centre

def square(L, **kw):
    c = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]]) * L / 2
    x = cx + c[:, 0] * np.cos(ang) - c[:, 1] * np.sin(ang); y = cy + c[:, 0] * np.sin(ang) + c[:, 1] * np.cos(ang)
    return x, y

def stretch(rgb):
    lo, hi = np.percentile(rgb[np.isfinite(rgb)], [2, 98]); return np.clip((rgb - lo) / (hi - lo), 0, 1)

pl = sorted(glob.glob(str(ROOT / "data/planet_measured/Nov2024/Sabowanaag/*AnalyticMS_SR_clip.tif")))
s2 = sorted(glob.glob(str(ROOT / "data/sentinel2/Sabowanaag/2024111*_38PMR.tif")) + glob.glob(str(ROOT / "data/sentinel2/Sabowanaag/2024110[27]_38PMR.tif")) + glob.glob(str(ROOT / "data/sentinel2/Sabowanaag/2024112[27]_38PMR.tif")))
s2 = [f for f in s2 if os.path.basename(f)[:8] in {d.strftime("%Y%m%d") for d in S2.iloc[:, 1]}]
fig, axs = plt.subplots(3, 4, figsize=(15, 11.5))
ext = [cx - HALF, cx + HALF, cy - HALF, cy + HALF]
for ax, fp in zip(axs[0], pl):
    with rasterio.open(fp) as r: im = r.read().astype("float32") / 1e4; tr = r.transform
    R, C = np.mgrid[:im.shape[1], :im.shape[2]]; X = tr.c + (C + .5) * tr.a; Y = tr.f + (R + .5) * tr.e
    d = np.hypot(X - cx, Y - cy); nd = (im[1] - im[3]) / (im[1] + im[3] + 1e-6)
    rel = nd - np.median(nd[(d > 250) & (d < 700) & (im > 0).all(0)])
    w = ndimage.median_filter(rel > 0.15, size=3) & (d < 70)
    # final method: blend score, turbid-water term, level fit ranked by distance from the rim inside the 88 m top square
    res, uu, vv = rect_uv(X, Y, 88)
    pm = np.mean([prob(m, im) for m in MODELS], axis=0); ndvi = (im[3] - im[2]) / (im[3] + im[2] + 1e-6)
    ST = np.maximum(0.5 * pm + 0.5 * np.clip(rel / 0.3, 0, 1), np.clip(0.5 - ndvi / 0.2, 0, 1))
    rank = np.minimum(44 - abs(uu), 44 - abs(vv)); sv, rv = ST[res], rank[res]; o = np.argsort(-rv, kind="stable")
    gain = np.cumsum(sv[o] - 0.5); k = int(np.argmax(gain)); fm = np.zeros(res.sum(), bool)
    if gain[k] > 0: fm[o[:k + 1]] = True
    final = np.zeros_like(res); final[res] = fm
    e = [tr.c, tr.c + tr.a * im.shape[2], tr.f + tr.e * im.shape[1], tr.f]
    ax.imshow(stretch(np.dstack([im[2], im[1], im[0]])), extent=e)
    ax.contourf(X, Y, final.astype(float), [0.5, 1.5], colors=["#3fa9ff"], alpha=.35)
    ax.contour(X, Y, final.astype(float), [0.5], colors="#3fa9ff", linewidths=1.8)
    ax.contour(X, Y, w.astype(float), [0.5], colors="yellow", linewidths=.9, linestyles=":")
    ax.plot(*square(88), color="cyan", lw=1.3); ax.plot(*square(78), color="white", lw=1.1, ls="--")
    dt = pd.Timestamp(os.path.basename(fp)[:8]); row = A[A.date == dt]
    ax.set_title(f"PlanetScope {dt:%d %b %Y}\nfinal method {final.sum() * 9:,.0f} m² (saved {row.area_m2.iloc[0]:,.0f}); bed 6,084 m²" if len(row) else f"PlanetScope {dt:%d %b %Y}", fontsize=10)
for k, fp in enumerate(s2[:4]):
    with rasterio.open(fp) as r: b = {n: r.read(i + 1).astype("float32") for i, n in enumerate(r.descriptions)}; tr = r.transform
    sc = 1e4 if np.nanmax(b["B04"]) > 2 else 1
    e = [tr.c, tr.c + tr.a * b["B04"].shape[1], tr.f + tr.e * b["B04"].shape[0], tr.f]
    dt = pd.Timestamp(os.path.basename(fp)[:8]); row = S2[S2.iloc[:, 1] == dt]
    if k < 2:
        ax = axs[1, 2 * k]; ax.imshow(stretch(np.dstack([b["B04"], b["B03"], b["B02"]]) / sc), extent=e)
        ax.set_title(f"Sentinel-2 true colour {dt:%d %b %Y}", fontsize=10)
        ax.plot(*square(88), color="cyan", lw=1.3); ax.plot(*square(78), color="white", lw=1.1, ls="--")
        ax = axs[1, 2 * k + 1]
    else:
        ax = axs[2, 2 * (k - 2)]; ax2 = axs[2, 2 * (k - 2) + 1]
        ax2.imshow(stretch(np.dstack([b["B04"], b["B03"], b["B02"]]) / sc), extent=e); ax2.set_title(f"Sentinel-2 true colour {dt:%d %b %Y}", fontsize=10)
        ax2.plot(*square(88), color="cyan", lw=1.3); ax2.plot(*square(78), color="white", lw=1.1, ls="--")
    im = ax.imshow(b["B11"] / sc, extent=e, cmap="gray", vmin=0, vmax=0.35)
    R, C = np.mgrid[:b["B11"].shape[0], :b["B11"].shape[1]]; X = tr.c + (C + .5) * tr.a; Y = tr.f + (R + .5) * tr.e
    ax.contour(X, Y, (b["B11"] / sc < 0.08).astype(float), [0.5], colors="#3fa9ff", linewidths=1.4)
    ax.plot(*square(88), color="cyan", lw=1.3); ax.plot(*square(78), color="white", lw=1.1, ls="--")
    lab = f", NDWI area {row.iloc[0, 3]:,.0f}–{row.iloc[0, 2]:,.0f} m²" if len(row) else ""
    ax.set_title(f"Sentinel-2 B11 (SWIR) {dt:%d %b %Y}\nblue: B11 < 0.08 (open water){lab}", fontsize=9.5)
for ax in axs.ravel():
    ax.set_xlim(ext[:2]); ax.set_ylim(ext[2:]); ax.set_xticks([]); ax.set_yticks([])
    if not ax.images: ax.axis("off")
axs[0, 0].plot([ext[0] + 15, ext[0] + 65], [ext[2] + 15] * 2, "w-", lw=3); axs[0, 0].text(ext[0] + 40, ext[2] + 22, "50 m", color="w", ha="center", fontsize=9)
fig.suptitle("Sabowanaag 2, November 2024 (field record: 'about half full', 8,960 m³). Cyan: measured top, 88 × 88 m; white dashed: bed, 78 × 78 m\nPlanetScope: blue = final-method water mask, yellow dotted = relative NDWI > 0.15; Sentinel-2: blue = B11 < 0.08 (open water)", fontsize=12)
fig.tight_layout(); out = ROOT / "outputs/figures/fig_sabowanaag_nov2024.png"; fig.savefig(out, dpi=150); print(out, len(pl), len(s2))
