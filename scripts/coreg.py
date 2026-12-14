"""Per-scene co-registration of PlanetScope clips to a per-site reference.

PlanetScope geolocation is nominally < 10 m but individual scenes can be off by 100 m+ (seen at
Illinta 2023-09-22). For each site: reference = per-pixel median of the red-band gradient magnitude
over the first 40 clear scenes (robust to outliers); each scene's integer-pixel shift (dy, dx) is
found by phase correlation of its red-band gradient magnitude against the reference within a
900 m central window, then refined by the reference being rebuilt from shifted scenes (2 passes).
Output: data/planet/coreg_shifts.csv (site, scene, dy, dx, peak) — shift such that
np.roll(scene, (-dy, -dx)) aligns to the reference grid. Peak = correlation peak strength.
"""
import glob, os
from pathlib import Path
import numpy as np, pandas as pd, rasterio
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
H = 150  # half window, px (450 m)


def grad(fp, ctr):
    with rasterio.open(fp) as r:
        red = r.read(3).astype("float32")
    cy, cx = ctr
    w = red[cy - H:cy + H, cx - H:cx + H]
    w = np.where(w > 0, w, np.median(w[w > 0]) if (w > 0).any() else 0)
    g = np.hypot(ndimage.sobel(w, 0), ndimage.sobel(w, 1))
    g = (g - g.mean()) / (g.std() + 1e-6)
    return g * np.outer(np.hanning(2 * H), np.hanning(2 * H))


def phase_shift(a, ref):
    F = np.fft.fft2(a) * np.conj(np.fft.fft2(ref))
    c = np.real(np.fft.ifft2(F / (np.abs(F) + 1e-9)))
    k = np.unravel_index(np.argmax(c), c.shape)
    dy, dx = [int(v - s) if v > s // 2 else int(v) for v, s in zip(k, c.shape)]
    return dy, dx, float(c.max() / (c.std() + 1e-9))


rows = []
for site_dir in sorted(glob.glob(str(ROOT / "data/planet/*/"))):
    site_dir = site_dir.rstrip("/") + "/"; s = os.path.basename(site_dir.rstrip("/"))
    files = sorted(glob.glob(site_dir + "*_AnalyticMS_SR_clip.tif"))
    if not files:
        continue
    with rasterio.open(files[0]) as r:
        shp, tr = (r.height, r.width), r.transform
    files = [f for f in files if rasterio.open(f).transform == tr]
    ctr = (shp[0] // 2, shp[1] // 2)
    G = {f: grad(f, ctr) for f in files}
    ref = np.median(np.stack([G[f] for f in files[:40]]), 0)
    for _ in range(2):
        sh = {f: phase_shift(G[f], ref) for f in files}
        ok = [f for f in files if sh[f][2] > 8]
        ref = np.median(np.stack([np.roll(G[f], (-sh[f][0], -sh[f][1]), (0, 1)) for f in ok]), 0)
    for f in files:
        dy, dx, pk = sh[f]
        rows.append(dict(site=s, scene=os.path.basename(f).split("_3B_")[0], dy=dy, dx=dx, peak=round(pk, 1)))
    d = pd.DataFrame([r for r in rows if r["site"] == s])
    big = (np.hypot(d.dy, d.dx) * 3 > 15).sum()
    print(f"{s:16s} n={len(d)}  median |shift| {np.median(np.hypot(d.dy,d.dx))*3:.0f} m, "
          f">15 m: {big}, max {np.hypot(d.dy,d.dx).max()*3:.0f} m, weak peaks {(d.peak<8).sum()}", flush=True)
pd.DataFrame(rows).to_csv(ROOT / "data/planet/coreg_shifts.csv", index=False)
