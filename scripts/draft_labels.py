"""Draft water labels for fine-tuning RiverScope on hafirs.

1. Per site, per clear scene (UDM2 clear >= 0.98 within 300 m of the basin), compute relative NDWI
   (NDWI minus median NDWI of a 250-700 m soil ring) and the draft water fraction of the basin
   (relNDWI > 0.15, 3x3 median filtered, holes filled, inside the basin footprint).
2. Pick ~7 scenes per site stratified by water fraction (empty / low / mid / full) and, within the
   wet bins, by turbidity (absolute NDWI of the water: muddy ~0, clear > 0.2). Scenes before a
   dam's completion are skipped (Biyo < 2025-01, Higlada < 2025-07, Taalo-Buur < 2025-08).
3. Everything is computed on co-registered images (hafirlib.load_aligned); the saved label is
   shifted back to the raw scene's pixel frame so it pairs with the raw image for training.
   Label raster: 1 water, 0 land, 255 ignore (> 300 m from basin centre, where
   other water bodies are not labelled).
Outputs: data/labels/<site>/<scene>_label.tif, data/labels/labels.csv, and review contact sheets
outputs/labels_review/sheet_<site>.png (RGB | draft outline).
"""
import glob, os
from pathlib import Path
import numpy as np, pandas as pd, rasterio
from scipy import ndimage
import sys; sys.path.insert(0, str(Path(__file__).parent)); from hafirlib import load_aligned, roll_fill
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DTHR, R_LAB = 0.15, 300.0
START = {"Biyo-fadhiisiga": "2025-01-15", "Higlada": "2025-07-15", "Taalo-Buur": "2025-08-15"}
LAB = ROOT / "data/labels"; REV = ROOT / "outputs/labels_review"
REV.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(42)
basins = pd.read_csv(ROOT / "outputs/basins/basins.csv")


def scene_stats(fp, basin, dist, site):
    im, clear, _ = load_aligned(site, fp)   # co-registered to the site reference grid
    valid = (im > 0).all(0)
    near = dist <= R_LAB
    if (clear & valid)[near].mean() < 0.98:
        return None
    nd = (im[1] - im[3]) / (im[1] + im[3] + 1e-6)
    ring = (dist > 250) & (dist < 700) & valid
    rel = nd - np.median(nd[ring])
    w = ndimage.median_filter(rel > DTHR, size=3) & basin
    w = ndimage.binary_fill_holes(w)
    frac = w.sum() / basin.sum()
    turb = float(np.median(nd[w])) if w.sum() > 20 else np.nan
    return w, frac, turb, im


rows = []
for s in basins.site:
    with rasterio.open(ROOT / f"outputs/basins/{s}_basin.tif") as b:
        basin = b.read(1).astype(bool); tr = b.transform
    cy, cx = ndimage.center_of_mass(basin)
    R, C = np.mgrid[:basin.shape[0], :basin.shape[1]]
    dist = np.hypot(C - cx, R - cy) * abs(tr.a)
    files = sorted(glob.glob(str(ROOT / f"data/planet/{s}/*_AnalyticMS_SR_clip.tif")))
    files = [f for f in files if os.path.basename(f)[:8] >= START.get(s, "2000").replace("-", "")]
    stats = []
    for fp in files:
        with rasterio.open(fp) as r:
            if r.transform != tr:
                continue
        st = scene_stats(fp, basin, dist, s)
        if st:
            stats.append((fp, st[1], st[2]))
    df = pd.DataFrame(stats, columns=["fp", "frac", "turb"])
    df["bin"] = pd.cut(df.frac, [-1, 0.03, 0.3, 0.7, 2], labels=["empty", "low", "mid", "full"])
    pick = []
    for bn, k in [("empty", 1), ("low", 2), ("mid", 2), ("full", 2)]:
        g = df[df.bin == bn].sort_values("turb")
        if len(g) == 0:
            continue
        idx = np.unique(np.linspace(0, len(g) - 1, min(k, len(g))).round().astype(int))  # span turbidity
        pick += list(g.iloc[idx].fp)
    # top up to 7 with random scenes if some bins were empty
    rest = [f for f in df.fp if f not in pick]
    pick += list(rng.choice(rest, size=min(len(rest), max(0, 7 - len(pick))), replace=False))
    print(f"{s}: {len(df)} clear scenes, bins {df.bin.value_counts().to_dict()}, picked {len(pick)}", flush=True)

    (LAB / s).mkdir(parents=True, exist_ok=True)
    n = len(pick); fig, axs = plt.subplots(2, n, figsize=(2.9 * n, 6.2)); axs = np.atleast_2d(axs)
    cr = (slice(int(cy) - 70, int(cy) + 70), slice(int(cx) - 70, int(cx) + 70))
    for j, fp in enumerate(sorted(pick)):
        w, frac, turb, im = scene_stats(fp, basin, dist, s)
        lab = np.where(dist > R_LAB, 255, w.astype("uint8")).astype("uint8")
        sid = os.path.basename(fp).split("_3B_")[0]
        from hafirlib import shift_of
        dy, dx = shift_of(s, fp)
        lab = roll_fill(lab, dy, dx, 255)   # back to the scene's own pixel frame (pairs with raw image)
        with rasterio.open(fp) as r:
            p = r.profile.copy()
        p.update(count=1, dtype="uint8", nodata=255, compress="lzw")
        with rasterio.open(LAB / s / f"{sid}_label.tif", "w", **p) as d:
            d.write(lab, 1)
        rows.append(dict(site=s, scene=sid, date=sid[:8], water_frac=round(frac, 3), water_ndwi=turb,
                         water_m2=float(w.sum() * 9), img=os.path.relpath(fp, ROOT),
                         label=os.path.relpath(LAB / s / f"{sid}_label.tif", ROOT)))
        rgb = np.transpose(im[[2, 1, 0]], (1, 2, 0)); rgb = np.clip(rgb / np.percentile(rgb[cr], 99), 0, 1)
        for i in range(2):
            ax = axs[i, j]; ax.imshow(rgb[cr]); ax.set_xticks([]); ax.set_yticks([])
            if i == 1:
                ax.contour(w[cr], [.5], colors="cyan", linewidths=1.2)
                ax.contour(basin[cr], [.5], colors="r", linewidths=.6, linestyles=":")
        axs[0, j].set_title(f"#{len(rows)}  {sid[:4]}-{sid[4:6]}-{sid[6:8]}", fontsize=10)
        axs[1, j].set_title(f"{w.sum()*9:,.0f} m²  ndwi {turb:+.2f}" if w.sum() > 20 else "dry", fontsize=9)
    axs[0, 0].set_ylabel("image"); axs[1, 0].set_ylabel("draft water (cyan)")
    fig.suptitle(f"{s}: draft labels — flag any # where cyan is wrong", fontsize=12)
    fig.tight_layout(); fig.savefig(REV / f"sheet_{s}.png", dpi=80); plt.close(fig)

pd.DataFrame(rows).to_csv(LAB / "labels.csv", index=False)
print(len(rows), "labels")
