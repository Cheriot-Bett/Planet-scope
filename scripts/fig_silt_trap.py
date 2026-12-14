"""Paper figure: basin outline before (inlet silt trap included) and after trimming.
'Before' = wet-frequency >= 5 % component overlapping the final basin, holes filled, +2 px buffer
(the outline before the morphological opening step in basin_masks.py); 'after' = saved basin.
Background: a clear PlanetScope scene (co-registered) near 2026-02-01."""
import glob, os, sys
from pathlib import Path
import numpy as np, pandas as pd, rasterio, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import ndimage
sys.path.insert(0, str(Path(__file__).parent)); from hafirlib import load_aligned
ROOT = Path(__file__).resolve().parents[1]
SITES = ["Ijaara", "Wado-makahil", "Shansha-cade", "Biyo-fadhiisiga", "Higlada", "Taalo-Buur"]
fig, axs = plt.subplots(1, len(SITES), figsize=(3.1 * len(SITES), 4.0)); rows = []
for ax, s in zip(axs, SITES):
    f = rasterio.open(ROOT / f"outputs/basins/{s}_wetfreq.tif").read(1)
    after = rasterio.open(ROOT / f"outputs/basins/{s}_basin.tif").read(1).astype(bool)
    lab, _ = ndimage.label(f >= 0.05)
    ids = np.unique(lab[after & (lab > 0)])
    before = ndimage.binary_dilation(ndimage.binary_fill_holes(np.isin(lab, ids) & (lab > 0)), iterations=2)
    fs = sorted(glob.glob(str(ROOT / f"data/planet/{s}/*_AnalyticMS_SR_clip.tif")))
    d = pd.to_datetime([os.path.basename(x)[:8] for x in fs]); order = np.argsort(abs(d - pd.Timestamp("2026-02-01")))
    for k in order:                                   # nearest scene that is clear over the basin
        im, clear, _ = load_aligned(s, fs[k])
        if clear[before].mean() > 0.99: break
    cy, cx = [int(v) for v in ndimage.center_of_mass(after)]; c = (slice(cy - 55, cy + 55), slice(cx - 55, cx + 55))
    rgb = np.transpose(im[[2, 1, 0]], (1, 2, 0)); rgb = np.clip(rgb / np.percentile(rgb[c], 99), 0, 1)
    ax.imshow(rgb[c]); ax.set_xticks([]); ax.set_yticks([])
    ax.contour(before[c], [.5], colors="orange", linewidths=1.4, linestyles="--")
    ax.contour(after[c], [.5], colors="cyan", linewidths=1.4)
    rm = (before & ~after).sum() * 9
    ax.set_title(f"{s}\n{d[k].date()}  removed {rm:,.0f} m²", fontsize=9)
    rows.append(dict(site=s, scene_date=d[k].date(), before_m2=before.sum() * 9, after_m2=after.sum() * 9, removed_m2=rm))
axs[0].plot([], [], "--", c="orange", label="before: incl. inlet silt trap"); axs[0].plot([], [], c="cyan", label="after: basin only")
fig.legend(loc="lower center", ncol=2, fontsize=9, frameon=False)
fig.tight_layout(rect=(0, 0.07, 1, 0.97)); fig.savefig(ROOT / "outputs/figures/fig_silt_trap_removal.png", dpi=200)
pd.DataFrame(rows).to_csv(ROOT / "outputs/figures/fig_silt_trap_removal.csv", index=False); print(pd.DataFrame(rows))
