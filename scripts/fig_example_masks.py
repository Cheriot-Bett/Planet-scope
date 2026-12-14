"""Example water masks on reviewed labels (Section 5.1 figure). Rows: four labelled PlanetScope scenes chosen to show
the claims in 5.1 (fine-tuning gain on an unlined dam, the turbid-water term on a lined dam, the field-validated dam,
and a failure on a newly built lined dam). Columns: true colour with the reviewed label, then each method's mask
(blue) against the label outline (yellow) with its IoU. Methods are scored exactly as in Table A1:
  RiverScope off the shelf and fine-tuned (held-out fold model): probability > 0.3 on all labelled pixels;
  relative NDWI (> 0.15) and the final fused mask (0.5 p_ft + 0.5 clip(rel/0.3) > 0.5, or NDVI < 0), each with
  3x3 median, basin clip and hole filling, before the level fit (as in test_red_nir.py).
Run with the RiverScope environment: python scripts/fig_example_masks.py
Output: outputs/figures/fig_example_masks.png"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent))
from levelfit import *
from test_red_nir import FOLD_OF
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
off = model_from({k.split("module.")[-1]: v for k, v in ck["state_dict"].items()})
M = {f: model_from(torch.load(ROOT / f"checkpoints/hafir_fold{f}_reviewed.pt", map_location="cpu")["state_dict"]) for f in "ABC"}
lab = pd.read_csv(ROOT / "data/labels_reviewed/labels.csv", dtype={"date": str})
PICK = [("Qolujeed_4", "20241024", "unlined, clear water"), ("Taalo-Buur", "20260723", "lined, turbid water"),
        ("Illinta", "20231203", "field-validated dam"), ("Higlada", "20251205", "newly built lined dam (failure)")]
COLS = ["PlanetScope, reviewed label", "RiverScope off the shelf", "Fine-tuned RiverScope", "Relative NDWI > 0.15", "Final (fused, before level fit)"]
fig, axs = plt.subplots(len(PICK), 5, figsize=(13, 2.75 * len(PICK)))
for i, (site, date, note) in enumerate(PICK):
    r = lab[(lab.site == site) & (lab.date == date)].iloc[0]
    with rasterio.open(ROOT / f"outputs/basins/{site}_basin.tif") as b: basin_al = b.read(1).astype(bool)
    _, _, (dy, dx) = load_aligned(site, str(ROOT / r.img)); basin = np.roll(basin_al, (dy, dx), (0, 1))
    with rasterio.open(ROOT / r.img) as s: im = s.read().astype("float32") / 1e4
    with rasterio.open(ROOT / r.label) as s: L = s.read(1)
    L = np.where((im == 0).all(0), 255, L); valid = (im > 0).all(0)
    nd = (im[1] - im[3]) / (im[1] + im[3] + 1e-6); ndvi = (im[3] - im[2]) / (im[3] + im[2] + 1e-6)
    cy, cx = ndimage.center_of_mass(basin); R, C = np.mgrid[:basin.shape[0], :basin.shape[1]]; dd = np.hypot(C - cx, R - cy) * 3
    rel = nd - np.median(nd[(dd > 250) & (dd < 700) & valid])
    pf = prob(M[FOLD_OF[site]], im); po = prob(off, im); S = 0.5 * pf + 0.5 * np.clip(rel / 0.3, 0, 1)
    clean = lambda w: ndimage.binary_fill_holes(ndimage.median_filter(w, size=3) & basin)
    truth = L == 1; known = L != 255
    masks = {"off": (po > 0.3) & known, "ft": (pf > 0.3) & known, "rel": clean(rel > 0.15) & known & basin, "final": clean((S > 0.5) | (ndvi < 0)) & known & basin}
    tb = truth & basin
    def iou(k):
        t = tb if k in ("rel", "final") else truth
        u = (masks[k] | t).sum(); return (masks[k] & t).sum() / u if u else np.nan
    rows, cols = np.where(basin); pad = 25
    sl = (slice(max(rows.min() - pad, 0), rows.max() + pad), slice(max(cols.min() - pad, 0), cols.max() + pad))
    rgb = np.clip(np.stack([im[2], im[1], im[0]], -1) / np.percentile(im[:3][:, valid], 98), 0, 1)[sl]
    grey = rgb.mean(-1)
    for j in range(5):
        ax = axs[i, j]; ax.set_xticks([]); ax.set_yticks([])
        if j == 0:
            ax.imshow(rgb, interpolation="nearest"); ax.contour(truth[sl].astype(float), [0.5], colors="yellow", linewidths=1.2)
            ax.set_ylabel(f"{site.replace('_', ' ')}\n{date[6:]}/{date[4:6]}/{date[:4]}\n{note}", fontsize=8.5)
            ax.text(0.03, 0.04, f"label {truth.sum() * 9:,.0f} m²", transform=ax.transAxes, color="white", fontsize=7.5)
            if i == 0: ax.plot([5, 5 + 50 / 3], [rgb.shape[0] - 14] * 2, color="white", lw=2); ax.text(5, rgb.shape[0] - 17, "50 m", color="white", fontsize=7)
        else:
            k = ["off", "ft", "rel", "final"][j - 1]; m = masks[k][sl]
            ax.imshow(grey, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.imshow(np.ma.masked_where(~m, m), cmap=matplotlib.colors.ListedColormap(["#2f8fff"]), alpha=.65, interpolation="nearest")
            ax.contour(truth[sl].astype(float), [0.5], colors="yellow", linewidths=1.0)
            ax.text(0.03, 0.04, f"IoU {iou(k):.2f}", transform=ax.transAxes, color="white", fontsize=8.5, fontweight="bold",
                    bbox=dict(fc="black", ec="none", alpha=.55, pad=1.5))
            print(site, date, k, round(iou(k), 2))
        if i == 0: ax.set_title(COLS[j], fontsize=9)
plt.tight_layout(h_pad=.6, w_pad=.3)
out = ROOT / "outputs/figures/fig_example_masks.png"; fig.savefig(out, dpi=200, bbox_inches="tight"); print(out)
