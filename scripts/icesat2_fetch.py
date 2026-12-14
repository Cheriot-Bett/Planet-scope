"""Fetch ICESat-2 ATL03 v007 photons in a 660 m box around each dam (basin centroid +/- 0.003 deg) through NASA
Harmony's trajectory subsetter (auth: ~/.netrc). Saves data/icesat2/<site>/*.h5 (subset files)."""
import json, time, sys, requests
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
C = json.load(open(sys.argv[1]))
s = requests.Session(); D = 0.003; jobs = {}
for site, (lat, lon, _) in C.items():
    url = (f"https://harmony.earthdata.nasa.gov/C3326974349-NSIDC_CPRD/ogc-api-coverages/1.0.0/collections/all/coverage/rangeset"
           f"?subset=lat({lat-D}:{lat+D})&subset=lon({lon-D}:{lon+D})")
    r = s.get(url, timeout=300).json(); jobs[site] = r["jobID"]; print(site, r["jobID"], r.get("message", "")[:90], flush=True)
done = set()
while len(done) < len(jobs):
    time.sleep(30)
    for site, jid in jobs.items():
        if site in done: continue
        j = s.get(f"https://harmony.earthdata.nasa.gov/jobs/{jid}", timeout=120).json()
        if j["status"] in ("successful", "complete_with_errors", "failed", "canceled"):
            od = ROOT / "data/icesat2" / site; od.mkdir(parents=True, exist_ok=True); n = 0
            links = [l for l in j.get("links", []) if l.get("rel") == "data"]
            page = 2
            while j.get("links") and any(l.get("rel") == "next" for l in j["links"]):
                nxt = [l["href"] for l in j["links"] if l.get("rel") == "next"][0]; j = s.get(nxt, timeout=120).json()
                links += [l for l in j.get("links", []) if l.get("rel") == "data"]
            for l in links:
                fn = od / l["href"].split("/")[-1].split("?")[0]
                if fn.exists(): continue
                rr = s.get(l["href"], timeout=600)
                if rr.ok: fn.write_bytes(rr.content); n += 1
                else: print(site, "download failed", rr.status_code, flush=True)
            print(f"{site}: {j['status']}, {n} files", (j.get("errors") or "")[:200] if isinstance(j.get("errors"), str) else "", flush=True); done.add(site)
