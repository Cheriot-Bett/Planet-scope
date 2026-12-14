"""Search PlanetScope (PSScene) over each AOI; no ordering, no quota used.

Filters: 2023-07-01 .. 2026-11-30, cloud_cover <= 0.10, AOI fully covered by scene,
assets ortho_analytic_4b_sr + ortho_udm2 available and permitted for this key.
Key is read from ~/.planet_api_key (never printed).
Output: data/planet_search.csv (one row per site x scene)
"""
import json, base64, urllib.request
from pathlib import Path
import pandas as pd
from shapely.geometry import shape

ROOT = Path(__file__).resolve().parents[1]
KEY = (Path.home() / ".planet_api_key").read_text().strip()
AUTH = "Basic " + base64.b64encode(f"{KEY}:".encode()).decode()
URL = "https://api.planet.com/data/v1/quick-search"
DATE0, DATE1 = "2023-07-01T00:00:00Z", "2026-11-30T23:59:59Z"


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Authorization": AUTH, "Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req))


def get(url):
    return json.load(urllib.request.urlopen(urllib.request.Request(url, headers={"Authorization": AUTH})))


rows = []
aois = json.load(open(ROOT / "planet_aoi/all_sites.geojson"))["features"]
for f in aois:
    name, geom = f["properties"]["name"], f["geometry"]
    body = {"item_types": ["PSScene"], "filter": {"type": "AndFilter", "config": [
        {"type": "GeometryFilter", "field_name": "geometry", "config": geom},
        {"type": "DateRangeFilter", "field_name": "acquired", "config": {"gte": DATE0, "lte": DATE1}},
        {"type": "RangeFilter", "field_name": "cloud_cover", "config": {"lte": 0.10}},
        {"type": "AssetFilter", "config": ["ortho_analytic_4b_sr"]},
        {"type": "AssetFilter", "config": ["ortho_udm2"]},
        {"type": "PermissionFilter", "config": ["assets:download"]},
    ]}}
    res = post(URL + "?_page_size=250", body)
    feats = res["features"]
    while res["_links"].get("_next"):
        res = get(res["_links"]["_next"]); feats += res["features"]
    aoi = shape(geom)
    for it in feats:
        p = it["properties"]
        cov = shape(it["geometry"]).intersection(aoi).area / aoi.area
        rows.append(dict(site=name, id=it["id"], acquired=p["acquired"], cloud=p.get("cloud_cover"),
                         clear=p.get("clear_percent"), instrument=p.get("instrument"),
                         gsd=p.get("gsd"), aoi_coverage=round(cov, 3)))
    print(f"{name:16s} {len(feats)} scenes", flush=True)

df = pd.DataFrame(rows)
df.to_csv(ROOT / "data/planet_search.csv", index=False)
