"""Sentinel-2 water area at the measured dams (20 m clips from s2_fetch.py): pixels inside the placed top rectangle
with relative NDWI > 0.15 (B03/B08; ring 250-700 m) x 400 m2, plus a sub-pixel estimate (linear NDWI mixing between
the dry ring median and the 95th-percentile NDWI of water pixels, clipped 0-1, summed over the rectangle + 1 px buffer),
and the min SWIR1 (B11) inside (open water < 0.08). Output: outputs/measured/s2_areas.csv"""
import glob, json
from pathlib import Path
import numpy as np, pandas as pd, rasterio
from scipy import ndimage
ROOT = Path(__file__).resolve().parents[1]; OD = ROOT / "outputs/measured"; R = json.load(open(OD / "rectangles.json"))
TOP = {"Boodhley": (100, 45), "Sabowanaag": (88, 88), "Bali_Case": (100, 100)}
rows = []
for S, (L, W) in TOP.items():
    if S not in R or not np.isfinite(R[S][2]): continue
    cx, cy, a = R[S]
    for fp in sorted(glob.glob(str(ROOT / f"data/sentinel2/{S}/*.tif"))):
        with rasterio.open(fp) as src:
            b = src.read().astype(float) / 1e4; tr = src.transform
        scl = b[6] * 1e4
        Rr, C = np.mgrid[:b.shape[1], :b.shape[2]]; X = tr.c + (C + .5) * tr.a; Y = tr.f + (Rr + .5) * tr.e
        u = (X - cx) * np.cos(a) + (Y - cy) * np.sin(a); v = -(X - cx) * np.sin(a) + (Y - cy) * np.cos(a)
        ins = (abs(u) <= L / 2) & (abs(v) <= W / 2); buf = (abs(u) <= L / 2 + 20) & (abs(v) <= W / 2 + 20)
        d = np.hypot(X - cx, Y - cy); ring = (d > 250) & (d < 700)
        if np.isin(scl[buf], [3, 8, 9, 10]).mean() > 0.2: continue   # cloud / shadow over the dam
        nd = (b[1] - b[3]) / (b[1] + b[3] + 1e-6); dry = np.median(nd[ring]); rel = nd - dry
        wet = ins & (rel > 0.15)
        frac = np.clip((nd - dry) / (max(0.25, np.percentile(nd[buf], 95)) - dry), 0, 1) if wet.any() else np.zeros_like(nd)
        rows.append(dict(site=S, date=pd.to_datetime(Path(fp).name[:8]), area_px_m2=float(wet.sum() * 400),
                         area_subpx_m2=float((frac * buf).sum() * 400) if wet.any() else 0.0,
                         swir1_min=float(b[4][ins].min()), n_px_inside=int(ins.sum())))
df = pd.DataFrame(rows); df.to_csv(OD / "s2_areas.csv", index=False); print(df.round(3).to_string(index=False))
