"""Download SWOT L2 HR PIXC (version D) granules covering the SWOT demo dams,
keep only pixels within BOX_M of each dam, and delete the full granule.

Output: data/swot_extract/<granule_id>.parquet  (one row per pixel, column `dam`)
Re-runnable: granules already extracted are skipped.
Auth: NASA Earthdata via ~/.netrc (urs.earthdata.nasa.gov).
"""
import json, os, subprocess, sys, urllib.parse, urllib.request
from pathlib import Path
import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "swot_pixc"
OUT = ROOT / "data" / "swot_extract"
RAW.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
COOKIES = RAW / ".cookies"
COLL = "C3233944986-POCLOUD"  # SWOT_L2_HR_PIXC_D
BOX_M = 400
sys.path.insert(0, str(Path(__file__).parent)); from hafirlib import site_coords
DAMS = {k: tuple(v) for k, v in site_coords()["swot_dams"].items()}  # (lat, lon); Site_ID in the Pharo inventory
VARS = ["latitude", "longitude", "height", "geoid", "solid_earth_tide", "load_tide_fes",
        "pole_tide", "height_cor_xover", "classification", "classification_qual",
        "geolocation_qual", "water_frac", "pixel_area", "cross_track", "phase_noise_std",
        "dheight_dphase", "sig0", "prior_water_prob", "layover_impact", "illumination_time"]


def granules():
    lats = [v[0] for v in DAMS.values()]; lons = [v[1] for v in DAMS.values()]
    bbox = f"{min(lons)-0.01},{min(lats)-0.01},{max(lons)+0.01},{max(lats)+0.01}"
    q = urllib.parse.urlencode({"collection_concept_id": COLL, "bounding_box": bbox, "page_size": 500})
    feed = json.load(urllib.request.urlopen("https://cmr.earthdata.nasa.gov/search/granules.json?" + q))
    out = []
    for e in feed["feed"]["entry"]:
        url = next(l["href"] for l in e["links"] if l["href"].startswith("https") and l["href"].endswith(".nc"))
        out.append((e["producer_granule_id"].removesuffix(".nc"), url))
    return sorted(out)


def extract(nc: Path) -> pd.DataFrame:
    with h5py.File(nc, "r") as f:
        pc = f["pixel_cloud"]
        lat, lon = pc["latitude"][:], pc["longitude"][:]
        parts = []
        for dam, (la, lo) in DAMS.items():
            dy = (lat - la) * 110574.0
            dx = (lon - lo) * 111320.0 * np.cos(np.radians(la))
            idx = np.where((np.abs(dx) < BOX_M) & (np.abs(dy) < BOX_M))[0]
            if idx.size == 0:
                continue
            d = {v: pc[v][:][idx] for v in VARS}
            d["x_m"], d["y_m"] = dx[idx], dy[idx]
            df = pd.DataFrame(d); df["dam"] = dam
            parts.append(df)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame({"dam": []})


def main():
    gl = granules()
    print(f"{len(gl)} granules", flush=True)
    for i, (gid, url) in enumerate(gl, 1):
        out = OUT / f"{gid}.parquet"
        if out.exists():
            continue
        nc = RAW / f"{gid}.nc"
        if not nc.exists():
            tmp = nc.with_suffix(".part")
            r = subprocess.run(["curl", "-sS", "-L", "-n", "-c", str(COOKIES), "-b", str(COOKIES),
                                "--retry", "3", "-o", str(tmp), url])
            if r.returncode != 0:
                print(f"[{i}/{len(gl)}] FAILED download {gid}", flush=True); tmp.unlink(missing_ok=True); continue
            tmp.rename(nc)
        try:
            df = extract(nc)
        except Exception as ex:  # corrupt/HTML error page etc.
            print(f"[{i}/{len(gl)}] FAILED read {gid}: {ex}", flush=True); nc.unlink(missing_ok=True); continue
        df["granule"] = gid
        df.to_parquet(out)
        nc.unlink()
        print(f"[{i}/{len(gl)}] {gid}: " + ", ".join(f"{k}={v}" for k, v in df["dam"].value_counts().items()), flush=True)
    COOKIES.unlink(missing_ok=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
