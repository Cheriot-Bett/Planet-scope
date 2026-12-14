"""Build the reviewed label set from the draft labels + visual review.

Per scene (category from calibrate_rule.CAT; the reviewer's note overrides TRUE/FALSE):
  ok        : draft mask kept as approved (relNDWI > 0.15)
  over      : water = relNDWI > T_REL and NDWI > T_ABS (calibrated, calibration_best.json);
              if that removes more than half the draft, the draft eroded by 2 px (6 m) instead
  under     : looser rule, relNDWI > T_REL - 0.05 and NDWI > T_ABS - 0.05
  dry       : basin labelled land (reviewer sees no water)
  drop      : excluded (unclear image, doubtful, or wrong without a note)
Labels are written in each raw scene's pixel frame (as in draft_labels.py) to
data/labels_reviewed/<site>/<scene>_label.tif, listed in data/labels_reviewed/labels.csv.
Review sheets of the changed labels: outputs/labels_review/reviewed_<site>.png.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, rasterio
from scipy import ndimage
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent))
from hafirlib import load_aligned, roll_fill, shift_of

ROOT = Path(__file__).resolve().parents[1]
src = open(Path(__file__).parent / "calibrate_rule.py").read()
CAT = {}; exec(src[src.index("CAT = {}"):src.index("assert len(CAT)")])   # same categories as calibration
best = json.load(open(ROOT / "outputs/labels_review/calibration_best.json"))
TR, TA, R_LAB = best["t_rel"], best["t_abs"], 300.0
OUT = ROOT / "data/labels_reviewed"
lab = pd.read_csv(ROOT / "data/labels/labels.csv"); lab["num"] = range(1, len(lab) + 1); lab["cat"] = lab.num.map(CAT)
rows = []; sheets = {}
for r in lab.itertuples():
    if r.cat == "drop":
        continue
    with rasterio.open(ROOT / f"outputs/basins/{r.site}_basin.tif") as b:
        basin = b.read(1).astype(bool)
    cy, cx = ndimage.center_of_mass(basin); R, C = np.mgrid[:basin.shape[0], :basin.shape[1]]
    dist = np.hypot(C - cx, R - cy) * 3
    fp = str(ROOT / r.img); im, _, _ = load_aligned(r.site, fp)
    nd = (im[1] - im[3]) / (im[1] + im[3] + 1e-6)
    rel = nd - np.median(nd[(dist > 250) & (dist < 700) & (im > 0).all(0)])
    rule = lambda tr, ta: ndimage.binary_fill_holes(ndimage.median_filter((rel > tr) & (nd > ta), size=3) & basin)
    draft = rule(0.15, -9.0)                                   # the mask the reviewer saw
    if r.cat == "dry":
        w = np.zeros_like(basin)
    elif r.cat == "ok":
        w = draft                                              # approved as drawn
    elif r.cat == "under":
        w = rule(TR - 0.05, TA - 0.05)
    else:                                                      # over
        w = rule(TR, TA)
        if w.sum() < 0.5 * draft.sum():                       # calibrated rule removes too much:
            w = ndimage.binary_erosion(draft, iterations=2)    # trim 6 m off the draft edges instead
    out = np.where(dist > R_LAB, 255, w.astype("uint8")).astype("uint8")
    dy, dx = shift_of(r.site, fp); out = roll_fill(out, dy, dx, 255)
    (OUT / r.site).mkdir(parents=True, exist_ok=True)
    with rasterio.open(fp) as s:
        p = s.profile.copy()
    p.update(count=1, dtype="uint8", nodata=255, compress="lzw")
    lp = OUT / r.site / f"{r.scene}_label.tif"
    with rasterio.open(lp, "w", **p) as d:
        d.write(out, 1)
    rows.append(dict(num=r.num, site=r.site, scene=r.scene, date=r.date, cat=r.cat, draft_m2=r.water_m2,
                     water_m2=float(w.sum() * 9), img=r.img, label=str(lp.relative_to(ROOT))))
    sheets.setdefault(r.site, []).append((r.num, r.date, r.cat, im, w, basin, cy, cx, r.water_m2))
df = pd.DataFrame(rows); df.to_csv(OUT / "labels.csv", index=False)
print(df.groupby("cat").agg(n=("num", "size"), draft_m2=("draft_m2", "mean"), new_m2=("water_m2", "mean")).round(0))
print(f"{len(df)} labels kept of {len(lab)}")

for s, items in sheets.items():
    n = len(items); fig, axs = plt.subplots(1, n, figsize=(2.9 * n, 3.4)); axs = np.atleast_1d(axs)
    for ax, (num, date, cat, im, w, basin, cy, cx, d0) in zip(axs, items):
        c = (slice(int(cy) - 70, int(cy) + 70), slice(int(cx) - 70, int(cx) + 70))
        rgb = np.transpose(im[[2, 1, 0]], (1, 2, 0)); rgb = np.clip(rgb / np.percentile(rgb[c], 99), 0, 1)
        ax.imshow(rgb[c]); ax.set_xticks([]); ax.set_yticks([])
        if w.any(): ax.contour(w[c], [.5], colors="cyan", linewidths=1.2)
        ax.set_title(f"#{num} {str(date)[:4]}-{str(date)[4:6]}-{str(date)[6:]} [{cat}]\n{d0:,.0f} → {w.sum()*9:,.0f} m²", fontsize=9)
    fig.suptitle(f"{s}: reviewed labels (cyan = water)", fontsize=11); fig.tight_layout()
    fig.savefig(ROOT / f"outputs/labels_review/reviewed_{s}.png", dpi=80); plt.close(fig)
