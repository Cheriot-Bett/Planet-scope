"""Brainstorm test: hybrids of relative NDWI and fine-tuned RiverScope, scored against the Illinta field record.

Per Illinta scene (held-out fold A model, threshold 0.3; co-registered; basin footprint):
  ndwi       rel > 0.15                      (relative-NDWI rule)
  ft         p > 0.3                         (fine-tuned RiverScope)
  mean_area  (ndwi + ft) / 2                 (area average)
  and        p > 0.3 and rel > 0.15          (strict agreement: lower bound)
  or         p > 0.3 or  rel > 0.15          (either: upper bound)
  agree      (p > 0.3 and rel > 0.05) or rel > 0.25   (model, confirmed by NDWI; plus confident NDWI)
  problend   0.5 p + 0.5 clip(rel / 0.3, 0, 1) > 0.5 (pixel probability blend)
Each mask: 3x3 median, holes filled, inside the basin. Scored on scenes within 1 day of a field
reading, separately for Jul-Dec 2023 and Jan-Jun 2024 (a method must work in both periods).
Output: outputs/hybrid/illinta_hybrid.csv, printed table.
"""
import glob, os, sys
from pathlib import Path
import numpy as np, pandas as pd, rasterio, torch
import torch.nn.functional as F
import torchvision.transforms as T
from scipy import ndimage
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent)); from hafirlib import load_aligned
RS = Path(__import__("os").environ.get("RIVERSCOPE_DIR", ROOT.parent / "riverscope-models")); sys.path.insert(0, str(RS))
from models.get_model import get_model  # noqa: E402

SITE, FOLD = "Illinta", "A"
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
ck = torch.load(RS / "checkpoints/fpn_rn50_imagenet.pth.tar", map_location="cpu", weights_only=False)
m = get_model(ck["opt"], tasks_outputs={"water_mask": 1}, num_inp_feats=4, pretrained=False)
m.load_state_dict(torch.load(ROOT / f"checkpoints/hafir_fold{FOLD}_reviewed.pt", map_location="cpu")["state_dict"]); m.to(dev).eval()

f = pd.read_csv(ROOT / "data/illinta_field.csv", parse_dates=["date"]).iloc[1:].groupby("date", as_index=False).mean(numeric_only=True)
with rasterio.open(ROOT / f"outputs/basins/{SITE}_basin.tif") as b:
    basin = b.read(1).astype(bool); tr = b.transform
cy, cx = ndimage.center_of_mass(basin); R, C = np.mgrid[:basin.shape[0], :basin.shape[1]]
dist = np.hypot(C - cx, R - cy) * 3; ring = (dist > 250) & (dist < 700)
clean = lambda w: ndimage.binary_fill_holes(ndimage.median_filter(w, size=3) & basin).sum() * 9

rows = []
for fp in sorted(glob.glob(str(ROOT / f"data/planet/{SITE}/*_AnalyticMS_SR_clip.tif"))):
    date = pd.to_datetime(os.path.basename(fp)[:8])
    k = (f.date - date).abs().idxmin()
    if abs((f.date[k] - date).days) > 1 or not ("2023-07-01" <= str(date.date()) <= "2024-06-30"):
        continue
    with rasterio.open(fp) as r:
        if r.transform != tr: continue
        raw = r.read().astype("float32") / 1e4
    im, clear, (dy, dx) = load_aligned(SITE, fp)
    if clear[basin].mean() < 0.9: continue
    nd = (im[1] - im[3]) / (im[1] + im[3] + 1e-6); rel = nd - np.median(nd[ring & (im > 0).all(0)])
    with torch.no_grad():
        x = T.Resize((512, 512), antialias=True)(torch.from_numpy(raw))
        x = x - x.min(); x = x / torch.maximum(x.max(), torch.tensor(1.0))
        p = m(x[None].to(dev))["water_mask"][0, 0].cpu()
        p = F.interpolate(p[None, None], size=raw.shape[1:], mode="bilinear", align_corners=False)[0, 0].numpy()
    p = np.roll(p, (-dy, -dx), (0, 1))
    a = dict(ndwi=clean(rel > 0.15), ft=clean(p > 0.3), **{"and": clean((p > 0.3) & (rel > 0.15)), "or": clean((p > 0.3) | (rel > 0.15))},
             agree=clean(((p > 0.3) & (rel > 0.05)) | (rel > 0.25)),
             problend=clean(0.5 * p + 0.5 * np.clip(rel / 0.3, 0, 1) > 0.5))
    a["mean_area"] = (a["ndwi"] + a["ft"]) / 2
    rows.append(dict(date=date, field_m2=f.area_top_m2[k], **a))
d = pd.DataFrame(rows)
out = ROOT / "outputs/hybrid"; out.mkdir(parents=True, exist_ok=True); d.to_csv(out / "illinta_hybrid.csv", index=False)
res = []
for meth in ["ndwi", "ft", "mean_area", "and", "or", "agree", "problend"]:
    r = {"method": meth}
    for per, (a0, a1) in {"all": ("2023-07-01", "2024-06-30"), "Jul-Dec23": ("2023-07-01", "2023-12-31"), "Jan-Jun24": ("2024-01-01", "2024-06-30")}.items():
        s = d[(d.date >= a0) & (d.date <= a1)]; e = s[meth] - s.field_m2
        r[f"RMSE_{per}"] = round(float(np.sqrt((e ** 2).mean())))
        r[f"bias_{per}"] = round(float(e.mean()))
    r["r_all"] = round(float(np.corrcoef(d[meth], d.field_m2)[0, 1]), 2)
    res.append(r)
print(f"n = {len(d)} scenes  (Jul-Dec23: {(d.date < '2024-01-01').sum()}, Jan-Jun24: {(d.date >= '2024-01-01').sum()})")
print(pd.DataFrame(res).sort_values("RMSE_all").to_string(index=False))
