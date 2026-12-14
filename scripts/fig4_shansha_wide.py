"""Figure 4: Shansha-cade and its surroundings (1.5 km) before and after the October 2026 rains, with the 250-700 m soil ring
used as the dry reference for relative NDWI. Top: true colour (fixed stretch); bottom: NDWI with the ring median and the basin-ring contrast.
Dates: 19 Sep 2026 (empty), 19 Oct 2026 (full, surroundings flooded), 2 Nov 2026 (full, surroundings largely dry; clear, unlike 1 Nov).
Output: outputs/figures/fig4_shansha_wide.png"""
import glob, sys
from pathlib import Path
import numpy as np, rasterio
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import ndimage
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(Path(__file__).parent)); from hafirlib import load_aligned
S = "Shansha-cade"
DATES = [("20260919", "19 Sep 2026: empty"), ("20261019", "19 Oct 2026: full, surroundings flooded"), ("20261102", "2 Nov 2026: full, surroundings drying")]
with rasterio.open(ROOT / f"outputs/basins/{S}_basin.tif") as b: basin = b.read(1).astype(bool)
cy, cx = ndimage.center_of_mass(basin); R, C = np.mgrid[:basin.shape[0], :basin.shape[1]]
dist = np.hypot(C - cx, R - cy) * 3; ring = (dist > 250) & (dist < 700)
inner = ndimage.binary_erosion(basin, iterations=4)
w = 250; yw, xw = slice(max(int(cy) - w, 0), int(cy) + w), slice(max(int(cx) - w, 0), int(cx) + w)
ew = [0, (xw.stop - xw.start) * 3, (yw.stop - yw.start) * 3, 0]
plt.rcParams.update({"font.size": 9})
fig, axs = plt.subplots(2, 3, figsize=(11, 7.6), gridspec_kw=dict(wspace=0.04, hspace=0.2))
for j, (d, lab) in enumerate(DATES):
    fp = glob.glob(str(ROOT / f"data/planet/{S}/{d}_*_AnalyticMS_SR_clip.tif"))[0]
    im, clear, _ = load_aligned(S, fp); im = im.astype("float32"); im = im / 1e4 if im.max() > 2 else im
    valid = (im > 0).all(0); nd = (im[1] - im[3]) / (im[1] + im[3] + 1e-6)
    ref = np.median(nd[ring & valid]); bas = np.median(nd[inner])
    print(d, f"ring {ref:+.3f} basin {bas:+.3f} contrast {bas - ref:+.3f} ring clear {clear[ring].mean():.2f}")
    axs[0, j].imshow(np.clip(np.dstack([im[2], im[1], im[0]])[yw, xw] / 0.30, 0, 1) ** 0.8, extent=ew, interpolation="nearest")
    h = axs[1, j].imshow(nd[yw, xw], cmap="RdBu", vmin=-0.7, vmax=0.1, extent=ew, interpolation="nearest")
    for ax in axs[:, j]:
        for rad in (250, 700): ax.add_patch(plt.Circle(((cx - xw.start) * 3, (cy - yw.start) * 3), rad, fill=False, color="w", ls="--", lw=1.1))
        ax.set_xticks([]); ax.set_yticks([])
    L = "abc"[j]; axs[0, j].set_title(lab, fontsize=10)
    axs[0, j].text(25, 25, f"({L})", color="w", fontsize=11, fontweight="bold", va="top")
    axs[1, j].text(25, 25, f"({'def'[j]})", color="k", fontsize=11, fontweight="bold", va="top", bbox=dict(fc="white", ec="none", alpha=.8, pad=1.5))
    axs[1, j].set_title(f"NDWI: soil ring {ref:+.2f}, basin {bas:+.2f}\nbasin − ring = {bas - ref:+.2f}".replace("-0", "−0"), fontsize=9.5)
axs[1, 2].plot([ew[1] - 520, ew[1] - 20], [ew[2] - 40] * 2, color="k", lw=3); axs[1, 2].text(ew[1] - 270, ew[2] - 75, "500 m", ha="center", fontsize=8.5)
cax = fig.add_axes([0.915, 0.13, 0.012, 0.33]); fig.colorbar(h, cax=cax, label="NDWI")
out = ROOT / "outputs/figures/fig4_shansha_wide.png"; fig.savefig(out, dpi=200, bbox_inches="tight"); print(out)
