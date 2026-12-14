"""Which of the 1,024 inventory dams did ICESat-2 cross, and when?
ATL08 v007 (land segments, 100 m along track per beam) is subset by NASA Harmony to the inventory bounding box; each file
is streamed, reduced to the beam segments within 1 km of a dam, and deleted. A dam is treated as a circle with its
polygon area (Shape_Area) centred on its listed coordinates; a beam 'crosses' a dam when the beam line (consecutive
segments <= 150 m apart, so cloud gaps are not bridged) passes within that radius of the centre.
Outputs: outputs/icesat2/inventory_segments_near_dams.parquet, inventory_crossings.csv, inventory_summary.txt"""
import os, re, sys, time, json, threading, queue
from pathlib import Path
import numpy as np, pandas as pd, h5py, requests
from pyproj import Transformer
from scipy.spatial import cKDTree
ROOT = Path(__file__).resolve().parents[1]; OD = ROOT / "outputs/icesat2"; OD.mkdir(parents=True, exist_ok=True)
TMP = Path(sys.argv[1]); TMP.mkdir(parents=True, exist_ok=True)
d = pd.read_csv(ROOT / "data/inventory_dams.csv")
d = d[["OID", "Site_Name", "Latitude", "Longitude", "Shape_Area"]].reset_index(drop=True)
T = Transformer.from_crs("EPSG:4326", "EPSG:32638", always_xy=True)
dx, dy = T.transform(d.Longitude.values, d.Latitude.values); d["r_m"] = np.sqrt(d.Shape_Area / np.pi)
tree = cKDTree(np.c_[dx, dy])
CID = "C3565574177-NSIDC_CPRD"; s = requests.Session()
url = f"https://harmony.earthdata.nasa.gov/{CID}/ogc-api-coverages/1.0.0/collections/all/coverage/rangeset"
bb = (d.Latitude.min() - .01, d.Latitude.max() + .01, d.Longitude.min() - .01, d.Longitude.max() + .01)
jf = OD / "inventory_harmony_job.txt"
if jf.exists(): jid = jf.read_text().strip()
else:
    j = s.get(url, params=dict(subset=[f"lat({bb[0]:.3f}:{bb[1]:.3f})", f"lon({bb[2]:.3f}:{bb[3]:.3f})"], maxResults=5000), timeout=300).json()
    jid = j["jobID"]; jf.write_text(jid); print("job", jid, j.get("message"), flush=True)
segf = OD / "inventory_segments_near_dams.parquet"; donef = OD / "inventory_done.txt"
done = set(donef.read_text().split()) if donef.exists() else set()
parts, lock = [], threading.Lock()
def process(fp):
    m = re.search(r"ATL08_(\d{8})\d+_(\d{4})", fp.name); date, rgt = m.group(1), m.group(2); out = []
    with h5py.File(fp, "r") as f:
        for g in [k for k in f if k.startswith("gt") and "land_segments" in f[k]]:
            ls = f[g]["land_segments"]; la = ls["latitude"][:]; lo = ls["longitude"][:]
            if len(la) == 0: continue
            x, y = T.transform(lo, la); near = tree.query(np.c_[x, y], distance_upper_bound=1000)[0] < 1000
            if not near.any(): continue
            h = ls["terrain/h_te_best_fit"][:] if "terrain/h_te_best_fit" in ls else np.full(len(la), np.nan)
            st = f[g].attrs.get("atlas_beam_type", b""); st = st.decode() if isinstance(st, bytes) else str(st)
            idx = np.nonzero(near)[0]; lo_i, hi_i = max(idx.min() - 2, 0), min(idx.max() + 3, len(la))
            out.append(pd.DataFrame(dict(date=date, rgt=rgt, beam=g, beam_type=st, i=np.arange(lo_i, hi_i), x=x[lo_i:hi_i], y=y[lo_i:hi_i],
                                         lat=la[lo_i:hi_i], lon=lo[lo_i:hi_i], h_te=h[lo_i:hi_i])))
    return pd.concat(out) if out else None
q = queue.Queue()
def worker():
    while True:
        href = q.get()
        if href is None: break
        name = href.split("/")[-1].split("?")[0]; fp = TMP / name
        try:
            for k in range(3):
                r = s.get(href, timeout=900)
                if r.ok: break
                time.sleep(10)
            fp.write_bytes(r.content); res = process(fp)
            with lock:
                if res is not None: parts.append(res)
                done.add(name)
                with open(donef, "a") as fh: fh.write(name + "\n")
        except Exception as e: print("ERR", name, e, flush=True)
        finally:
            if fp.exists(): fp.unlink()
            q.task_done()
ths = [threading.Thread(target=worker, daemon=True) for _ in range(6)]; [t.start() for t in ths]
seen = set(done); last = time.time()
while True:
    j = s.get(f"https://harmony.earthdata.nasa.gov/jobs/{jid}?page=1&limit=2000", timeout=300).json()
    links = [l["href"] for l in j.get("links", []) if l.get("rel") == "data"]
    for h in links:
        n = h.split("/")[-1].split("?")[0]
        if n not in seen: seen.add(n); q.put(h)
    if time.time() - last > 120:
        print(f"{time.strftime('%H:%M')} harmony {j['status']} {j.get('progress')}%, links {len(links)}, processed {len(done)}", flush=True); last = time.time()
        with lock:
            if parts: pd.concat(parts).to_parquet(segf.with_suffix(".partial.parquet"))
    if j["status"] not in ("running", "accepted", "previewing", "paused", "running_with_errors") : break
    time.sleep(30)
q.join(); [q.put(None) for _ in ths]
print("harmony final:", j["status"], j.get("message", "")[:300], flush=True)
old = pd.read_parquet(segf) if segf.exists() else None
S = pd.concat(([old] if old is not None else []) + parts).drop_duplicates(["date", "rgt", "beam", "i"]); S.to_parquet(segf)
# crossings
rows = []
for (date, rgt, beam), g in S.groupby(["date", "rgt", "beam"]):
    g = g.sort_values("i"); P = g[["x", "y"]].values; ii = g.i.values
    if len(P) < 2: continue
    ok = (np.diff(ii) == 1) & (np.hypot(*np.diff(P, axis=0).T) <= 150)
    A, B = P[:-1][ok], P[1:][ok]
    if not len(A): continue
    cand = set(j for lst in tree.query_ball_point((A + B) / 2, 1000) for j in lst)
    for k in cand:
        c = np.array([dx[k], dy[k]]); AB = B - A; t = np.clip(((c - A) * AB).sum(1) / (AB ** 2).sum(1), 0, 1)
        dist = np.hypot(*(A + AB * t[:, None] - c).T); m = dist.argmin()
        if dist[m] <= d.r_m[k]:
            seg = g.iloc[np.nonzero(ok)[0][m]]
            rows.append(dict(OID=d.OID[k], site=d.Site_Name[k], lat=d.Latitude[k], lon=d.Longitude[k], area_m2=round(d.Shape_Area[k]),
                             r_m=round(d.r_m[k]), date=pd.to_datetime(date).date(), rgt=rgt, beam=beam, beam_type=seg.beam_type,
                             miss_m=round(dist[m], 1), h_te_nearest=seg.h_te))
X = pd.DataFrame(rows); X.to_csv(OD / "inventory_crossings.csv", index=False)
L = [f"ATL08 v007 granules processed: {len(done)}; beam segments within 1 km of a dam: {len(S)}",
     f"dams crossed at least once (2018-2026): {X.OID.nunique() if len(X) else 0} of {len(d)}"]
if len(X):
    X["date"] = pd.to_datetime(X.date); w = X[X.date >= "2023-07-01"]
    L += [f"dams crossed 2023-07 onward: {w.OID.nunique()}; crossings (dam x date) 2023-07 onward: {len(w.groupby(['OID','date']))}",
          f"crossings per year: {X.groupby(X.date.dt.year).OID.nunique().to_dict()}",
          f"crossed dams by area: median {X.drop_duplicates('OID').area_m2.median():.0f} m2 vs inventory median {d.Shape_Area.median():.0f}"]
(OD / "inventory_summary.txt").write_text("\n".join(L) + "\n"); print("\n".join(L))
