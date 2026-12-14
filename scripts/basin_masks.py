"""Locate each hafir basin from the PlanetScope stack.

For every clear scene (UDM2 clear >= 90 % in a 600 m window), compute NDWI = (G - NIR)/(G + NIR).
Per pixel: wet frequency = fraction of scenes with NDWI > per-scene Otsu threshold (only if the
scene is clearly bimodal) or NDWI > 0.
[v2] Wet = relative NDWI (pixel NDWI minus median NDWI of a 250-700 m soil ring) > 0.15,
because turbid hafir water has NDWI ~0 (not > 0) but is ~0.35-0.45 above local soil. The basin = connected component of (wet frequency >= 5 %)
nearest the GPS point (within 700 m), filled and dilated by 2 px.
Outputs per site (outputs/basins/): <site>_basin.tif (1 = basin), <site>_wetfreq.tif,
and basins.csv with the basin centroid (lat/lon), area and distance from the GPS point.
Grid: all clips of one site share the same 3 m grid (checked).
"""
import glob, json, os
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform as warp_xy
from scipy import ndimage
import sys; sys.path.insert(0, str(Path(__file__).parent)); from hafirlib import load_aligned

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/basins"; OUT.mkdir(parents=True, exist_ok=True)
DTHR = 0.15  # relative-NDWI threshold (water minus local soil); see notes
SITES = {f["properties"]["name"]: f["properties"] for f in json.load(open(ROOT / "planet_aoi/all_sites.geojson"))["features"]}


def otsu(x, bins=128):
    h, e = np.histogram(x, bins=bins); c = (e[:-1] + e[1:]) / 2; w = h / h.sum()
    w0 = np.cumsum(w); m = np.cumsum(w * c); mt = m[-1]
    s = (mt * w0 - m) ** 2 / (w0 * (1 - w0) + 1e-12)
    return c[np.nanargmax(s)]


rows = []
for site, info in SITES.items():
    files = sorted(glob.glob(str(ROOT / f"data/planet/{site}/*_AnalyticMS_SR_clip.tif")))
    with rasterio.open(files[0]) as r0:
        prof, tr, crs, shape = r0.profile, r0.transform, r0.crs, (r0.height, r0.width)
    xs, ys = warp_xy("EPSG:4326", crs, [info["lon"]], [info["lat"]])
    c0, r0_ = ~tr * (xs[0], ys[0])
    rr, cc = np.mgrid[0:shape[0], 0:shape[1]]
    dist = np.hypot((cc + .5 - c0) * tr.a, (rr + .5 - r0_) * tr.e)
    win = dist <= 700
    ring = (dist > 250) & (dist < 700)
    wet = np.zeros(shape, float); n = 0
    for fp in files:
        with rasterio.open(fp) as r:
            if (r.height, r.width) != shape or r.transform != tr:
                continue
        im, clear, _ = load_aligned(site, fp)   # co-registered (coreg.py)
        valid = (im > 0).all(0)
        if (clear & valid)[win].mean() < 0.9:
            continue
        nd = (im[1] - im[3]) / (im[1] + im[3] + 1e-6)
        dnd = nd - np.median(nd[ring & valid])          # relative NDWI vs local soil
        wet += (dnd > DTHR) & valid; n += 1
    freq = wet / max(n, 1)
    lab, k = ndimage.label((freq >= 0.05) & (dist <= 450))
    if k:
        sizes = ndimage.sum(np.ones_like(lab), lab, range(1, k + 1))
        dmin = ndimage.minimum(dist, lab, range(1, k + 1))
        cand = [(d, -s, i + 1) for i, (d, s) in enumerate(zip(dmin, sizes)) if s >= 50]  # >= 450 m2
        best = sorted(cand)[0][2] if cand else 0
    else:
        best = 0
    basin = ndimage.binary_fill_holes(lab == best) if best else np.zeros(shape, bool)
    # remove the inlet silt trap / inlet reservoir (narrow appendages, ~15-25 m wide): morphological
    # opening with a disc of radius 8 px (24 m) removes features narrower than ~48 m; then restore the
    # basin corners the opening rounded off (original mask within 3 px of the opened basin)
    if basin.any():
        disc = np.hypot(*np.mgrid[-8:9, -8:9]) <= 8
        op = ndimage.binary_opening(basin, structure=disc)
        lab2, k2 = ndimage.label(op)
        if k2:
            op = lab2 == (np.argmax(ndimage.sum(op, lab2, range(1, k2 + 1))) + 1)
            basin = basin & ndimage.binary_dilation(op, iterations=3)
    basin = ndimage.binary_dilation(basin, iterations=2)
    p = prof.copy(); p.update(count=1, dtype="float32", nodata=None, compress="lzw")
    with rasterio.open(OUT / f"{site}_wetfreq.tif", "w", **p) as d: d.write(freq.astype("float32"), 1)
    p.update(dtype="uint8")
    with rasterio.open(OUT / f"{site}_basin.tif", "w", **p) as d: d.write(basin.astype("uint8"), 1)
    if basin.any():
        cy, cx = ndimage.center_of_mass(basin)
        X, Y = tr * (cx + .5, cy + .5)
        lon, lat = warp_xy(crs, "EPSG:4326", [X], [Y])
        off = float(np.hypot((cx + .5 - c0) * tr.a, (cy + .5 - r0_) * tr.e))
    else:
        lat, lon, off = [np.nan], [np.nan], np.nan
    rows.append(dict(site=site, scenes_used=n, basin_area_m2=float(basin.sum() * 9), centroid_lat=lat[0],
                     centroid_lon=lon[0], offset_from_gps_m=round(off, 1), max_wetfreq=float(freq[basin].max()) if basin.any() else 0))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(OUT / "basins.csv", index=False)
