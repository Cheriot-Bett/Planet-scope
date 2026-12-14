"""Calibrate the label rule against the visual review (outputs/labels_review/label_review.csv).

Rule: water = relative NDWI > T_REL  AND  NDWI > T_ABS  (inside the basin, 3x3 median, holes filled).
The second condition separates water (green ~ NIR or higher) from a dry dark liner, which also has
low NIR and so passes the relative test alone.

Review categories (from the reviewer's notes; the note overrides TRUE/FALSE):
  ok        mask correct or only slightly off -> new area should stay close to the draft
  dry       reviewer sees no water           -> new area should be ~0
  over      mask overstated                  -> new area should be smaller than the draft
  under     mask missed water                -> new area should be larger than the draft
  drop      image unclear / doubtful / wrong with no note -> not used, removed from training
Penalty (fraction of basin area) summed over scenes; grid search over T_REL x T_ABS.
Output: outputs/labels_review/calibration.csv (grid), calibration_best.json, printed summary.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, rasterio
from scipy import ndimage
sys.path.insert(0, str(Path(__file__).parent)); from hafirlib import load_aligned

ROOT = Path(__file__).resolve().parents[1]
CAT = {}
for n in [3, 4, 5, 6, 7, 9, 12, 14, 16, 17, 21, 32, 33, 39, 40, 41, 42, 43, 51, 52, 53, 55, 56, 57, 58, 62, 1, 2, 63]:
    CAT[n] = "ok"
for n in [11, 18, 22, 23, 25, 26, 27, 28, 36, 44, 59]:
    CAT[n] = "dry"
for n in [8, 13, 15, 29, 30, 37, 45, 46, 47, 48, 49, 60]:
    CAT[n] = "over"
for n in [19, 20, 34, 54]:
    CAT[n] = "under"
for n in [10, 24, 31, 35, 38, 50, 61]:
    CAT[n] = "drop"
assert len(CAT) == 63, len(CAT)

lab = pd.read_csv(ROOT / "data/labels/labels.csv"); lab["num"] = range(1, len(lab) + 1)
lab["cat"] = lab.num.map(CAT)
T_REL = np.round(np.arange(0.10, 0.36, 0.025), 3)
T_ABS = np.round(np.arange(-0.40, 0.051, 0.025), 3)
cache = {}
for s in lab.site.unique():
    with rasterio.open(ROOT / f"outputs/basins/{s}_basin.tif") as b:
        basin = b.read(1).astype(bool)
    cy, cx = ndimage.center_of_mass(basin); R, C = np.mgrid[:basin.shape[0], :basin.shape[1]]
    cache[s] = (basin, np.hypot(C - cx, R - cy) * 3)

feats = {}
for r in lab.itertuples():
    basin, dist = cache[r.site]
    im, _, _ = load_aligned(r.site, str(ROOT / r.img))
    nd = (im[1] - im[3]) / (im[1] + im[3] + 1e-6)
    ring = (dist > 250) & (dist < 700) & (im > 0).all(0)
    feats[r.num] = (nd - np.median(nd[ring]), nd, basin)


def area(num, tr, ta):
    rel, nd, basin = feats[num]
    w = ndimage.median_filter((rel > tr) & (nd > ta), size=3) & basin
    return ndimage.binary_fill_holes(w).sum() * 9


rows = []
use = lab[lab.cat != "drop"]
draft = {r.num: area(r.num, 0.15, -9) for r in use.itertuples()}   # current rule (no NDWI floor)
for tr in T_REL:
    for ta in T_ABS:
        pen = {"ok": 0., "dry": 0., "over": 0., "under": 0.}
        for r in use.itertuples():
            A = feats[r.num][2].sum() * 9; a, d = area(r.num, tr, ta), draft[r.num]
            if r.cat == "ok":    p = abs(a - d) / A
            elif r.cat == "dry": p = a / A
            elif r.cat == "over": p = max(0., a - 0.85 * d) / A
            else:                p = max(0., 1.15 * d - a) / A
            pen[r.cat] += p
        rows.append(dict(t_rel=tr, t_abs=ta, total=sum(pen.values()), **{f"pen_{k}": v for k, v in pen.items()}))
g = pd.DataFrame(rows).sort_values("total")
g.to_csv(ROOT / "outputs/labels_review/calibration.csv", index=False)
best = g.iloc[0]; base = g[(g.t_rel == 0.15) & (g.t_abs == -0.4)].iloc[0]
print("current rule (rel>0.15, NDWI>-0.40 ~ none):\n", base.round(2).to_dict())
print("best:\n", best.round(3).to_dict())
print(g.head(8).round(3).to_string(index=False))
json.dump({"t_rel": float(best.t_rel), "t_abs": float(best.t_abs)}, open(ROOT / "outputs/labels_review/calibration_best.json", "w"))
# per-scene effect of the best rule
out = []
for r in lab.itertuples():
    out.append(dict(num=r.num, site=r.site, date=r.date, cat=r.cat, draft_m2=area(r.num, 0.15, -9),
                    new_m2=area(r.num, best.t_rel, best.t_abs)))
pd.DataFrame(out).to_csv(ROOT / "outputs/labels_review/calibration_per_scene.csv", index=False)
print(pd.DataFrame(out).groupby("cat")[["draft_m2", "new_m2"]].mean().round(0))
