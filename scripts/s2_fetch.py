"""Fetch small Sentinel-2 L2A clips (B02,B03,B04,B08 10 m; B11,B12 20 m; SCL) around a hafir from the
Microsoft Planetary Computer STAC (public; anonymous SAS token). Only a ~1.2 km window is read from each
cloud-optimised GeoTIFF, so only those bytes are downloaded. Only the dam's public coordinates are sent.
Usage: python s2_fetch.py <site> <start YYYY-MM-DD> <end YYYY-MM-DD>
Tiles whose window extends past the tile edge are skipped (a clipped read would be mis-registered;
Shansha-cade 38PPQ clips fetched before this check must not be used).
Output: data/sentinel2/<site>/<date>_<tile>.tif (7 bands, 20 m grid, reflectance x1e4 with L2A offset removed)."""
import json, sys
from pathlib import Path
import numpy as np, requests, rasterio
from rasterio.windows import from_bounds
from rasterio.warp import transform_bounds
from rasterio.enums import Resampling
ROOT = Path(__file__).resolve().parents[1]
site, t0, t1 = sys.argv[1], sys.argv[2], sys.argv[3]
p = json.load(open(ROOT / f"planet_aoi/{site}.geojson"))["features"][0]["properties"]; lat, lon = p["lat"], p["lon"]
d = 0.0055   # ~600 m half-width
bbox = [lon - d, lat - d, lon + d, lat + d]
API = "https://planetarycomputer.microsoft.com/api"
items, body = [], {"collections": ["sentinel-2-l2a"], "bbox": bbox, "datetime": f"{t0}T00:00:00Z/{t1}T23:59:59Z", "limit": 100}
r = requests.post(f"{API}/stac/v1/search", json=body, timeout=60).json(); items += r["features"]
while any(l["rel"] == "next" for l in r.get("links", [])):
    nxt = [l for l in r["links"] if l["rel"] == "next"][0]; r = requests.post(nxt["href"], json=nxt.get("body", body), timeout=60).json(); items += r["features"]
tok = requests.get(f"{API}/sas/v1/token/sentinel-2-l2a", timeout=60).json()["token"]
print(f"{len(items)} scenes {t0}..{t1}", flush=True)
od = ROOT / f"data/sentinel2/{site}"; od.mkdir(parents=True, exist_ok=True)
BANDS = ["B02", "B03", "B04", "B08", "B11", "B12", "SCL"]
def fetch_one(it, date, tile, out, tok):
    off = -1000 if float(it["properties"].get("s2:processing_baseline", "0")) >= 4.0 else 0   # L2A BOA_ADD_OFFSET since baseline 04.00
    arrs = []
    with rasterio.open(f"/vsicurl/{it['assets']['B11']['href']}?{tok}") as ref:   # 20 m reference grid
        b = transform_bounds("EPSG:4326", ref.crs, *bbox); win = from_bounds(*b, ref.transform).round_offsets().round_lengths()
        if win.col_off < 0 or win.row_off < 0 or win.col_off + win.width > ref.width or win.row_off + win.height > ref.height:
            print(f"{date} {tile} skipped: window extends past the tile edge", flush=True); return
        prof = dict(driver="GTiff", height=int(win.height), width=int(win.width), count=len(BANDS), dtype="int16",
                    crs=ref.crs, transform=ref.window_transform(win), compress="deflate")
    for bn in BANDS:
        with rasterio.open(f"/vsicurl/{it['assets'][bn]['href']}?{tok}") as s:
            w = from_bounds(*b, s.transform)
            a = s.read(1, window=w, out_shape=(prof["height"], prof["width"]),
                       resampling=Resampling.average if bn != "SCL" else Resampling.nearest).astype("int32")
            if bn != "SCL": a = np.where(a > 0, a + off, -9999)
            arrs.append(a.astype("int16"))
    scl = arrs[-1]; cloudy = np.isin(scl, [3, 8, 9, 10]).mean()
    with rasterio.open(out, "w", **prof) as o: o.write(np.stack(arrs)); o.descriptions = tuple(BANDS)
    print(f"{date} {tile} cloud/shadow {cloudy:.0%}", flush=True)

for it in sorted(items, key=lambda i: i["properties"]["datetime"]):
    date = it["properties"]["datetime"][:10].replace("-", ""); tile = it["properties"].get("s2:mgrs_tile", it["id"].split("_")[4])
    out = od / f"{date}_{tile}.tif"
    if out.exists(): continue
    tok = requests.get(f"{API}/sas/v1/token/sentinel-2-l2a", timeout=60).json()["token"]   # renew (tokens expire ~1 h)
    try:
        fetch_one(it, date, tile, out, tok)
    except Exception as e:
        print(f"{date} {tile} FAILED ({type(e).__name__}); skipped", flush=True)
    continue
