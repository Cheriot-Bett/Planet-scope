"""Field-measured dams (site visit 20-25 Jan 2026): compare depth and volume from
  (1) PlanetScope area + measured geometry (this paper's method),
  (2) ICESat-2 profile (water level or floor) + measured geometry,
  (3) Sentinel-2 10 m area + measured geometry,
  (4) the inventory rule V = 1.585 A.
Measured geometry (Dimensions/Final_merged_data with costs v8.xlsx, capacity formulas): rectangular frustum.
Water area: final method of the paper (blend of fine-tuned RiverScope and relative NDWI, turbid-water term, level fit);
the three fold models are averaged, none of which saw these dams. The reservoir outline is the measured top rectangle,
placed by a minimum-area rectangle fitted to the union of water masks (Boodhley, Sabowanaag) and checked visually.
Outputs: outputs/measured/areas.csv, crossings.csv, fig_measured_dams.png"""
import glob, os, re, sys, json
from pathlib import Path
import numpy as np, pandas as pd, rasterio, h5py, torch
from rasterio.warp import transform
from scipy import ndimage
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(Path(__file__).parent))
from levelfit import level_fit, model_from, prob
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OD = ROOT / "outputs/measured"; OD.mkdir(parents=True, exist_ok=True)
G = {  # bed L, bed W, top L, top W, depth (m); s = horizontal per vertical
    "Boodhley":   dict(Lb=84, Wb=29, Lt=100, Wt=45, D=4.0, cap=13662.5),
    "Sabowanaag": dict(Lb=78, Wb=78, Lt=88, Wt=88, D=3.0, cap=20692.0),
    "Bali_Case":  dict(Lb=88, Wb=88, Lt=100, Wt=100, D=3.0, cap=26544.0)}
from hafirlib import site_coords
for k, g in G.items(): g["lat"], g["lon"] = site_coords()["measured_dams"][k]
for g in G.values(): g["s"] = (g["Lt"] - g["Lb"]) / (2 * g["D"])

def h_from_area(g, A):
    s, Lb, Wb = g["s"], g["Lb"], g["Wb"]
    if A <= Lb * Wb: return 0.0
    a, b, c = 4 * s * s, 2 * s * (Lb + Wb), Lb * Wb - A
    return min((-b + np.sqrt(b * b - 4 * a * c)) / (2 * a), g["D"])

def vol(g, h):
    L, W = g["Lb"] + 2 * g["s"] * h, g["Wb"] + 2 * g["s"] * h
    return h / 6 * (g["Lb"] * g["Wb"] + L * W + (g["Lb"] + L) * (g["Wb"] + W))

def rect_mask(shape, tr, cx, cy, ang, L, W):
    R, C = np.mgrid[:shape[0], :shape[1]]; X = tr.c + (C + .5) * tr.a; Y = tr.f + (R + .5) * tr.e
    u = (X - cx) * np.cos(ang) + (Y - cy) * np.sin(ang); v = -(X - cx) * np.sin(ang) + (Y - cy) * np.cos(ang)
    return (abs(u) <= L / 2) & (abs(v) <= W / 2), u, v

def min_area_rect(xs, ys):
    best = None
    for a in np.radians(np.arange(0, 90, 0.5)):
        u = xs * np.cos(a) + ys * np.sin(a); v = -xs * np.sin(a) + ys * np.cos(a)
        ar = np.ptp(u) * np.ptp(v)
        if best is None or ar < best[0]: best = (ar, a, np.ptp(u), np.ptp(v))
    a = best[1] if best[2] >= best[3] else best[1] + np.pi / 2
    return a

dev_models = None
def models():
    global dev_models
    if dev_models is None:
        dev_models = [model_from(torch.load(ROOT / f"checkpoints/hafir_fold{f}_reviewed.pt", map_location="cpu")["state_dict"]) for f in "ABC"]
    return dev_models

# Bali Case was dry in the 2020-21 scenes: its top square was placed on the dark basin (median NIR), see bali_place.png
FIXED = {k: v for k, v in json.load(open(OD / "rectangles.json")).items() if k == "Bali_Case"}
rows, geomref = [], {}
for S, g in G.items():
    files = sorted(set(glob.glob(str(ROOT / f"data/planet_measured/{S}*/*/*AnalyticMS_SR_clip.tif")) + glob.glob(str(ROOT / f"data/planet_measured/*/{S}/*AnalyticMS_SR_clip.tif"))), key=lambda f: os.path.basename(f))
    # 1) place the top rectangle: union of relative-NDWI water near the listed centre, in map coordinates
    pts = []
    for fp in files:
        with rasterio.open(fp) as src:
            im = src.read().astype("float32") / 1e4; tr, crs = src.transform, src.crs
        x0, y0 = transform("EPSG:4326", crs, [g["lon"]], [g["lat"]]); x0, y0 = x0[0], y0[0]
        R, C = np.mgrid[:im.shape[1], :im.shape[2]]; X = tr.c + (C + .5) * tr.a; Y = tr.f + (R + .5) * tr.e
        d = np.hypot(X - x0, Y - y0); nd = (im[1] - im[3]) / (im[1] + im[3] + 1e-6)
        rel = nd - np.median(nd[(d > 250) & (d < 700) & (im[3] > 0)])
        w = ndimage.median_filter(rel > 0.15, size=3) & (d < 90)
        lab, n = ndimage.label(w)
        if n:
            k = np.argmax(ndimage.sum(w, lab, range(1, n + 1))) + 1
            if (lab == k).sum() * 9 > 1500: pts.append(np.c_[X[lab == k], Y[lab == k]])
    if S in FIXED:
        cx, cy, ang = FIXED[S]
    elif pts:
        P = np.vstack(pts); cx, cy = P[:, 0].mean(), P[:, 1].mean(); ang = min_area_rect(P[:, 0] - cx, P[:, 1] - cy)
    else:
        cx, cy, ang = x0, y0, np.nan
    geomref[S] = (cx, cy, ang, crs)
    if not np.isfinite(ang): print(S, "no water in any scene: rectangle not placed"); continue
    # 2) final method on every scene
    for fp in files:
        with rasterio.open(fp) as src:
            im = src.read().astype("float32") / 1e4; tr = src.transform
        with rasterio.open(fp.replace("_AnalyticMS_SR_clip.tif", "_udm2_clip.tif")) as u: clear = u.read(1) == 1
        res, uu, vv = rect_mask(im.shape[1:], tr, cx, cy, ang, g["Lt"], g["Wt"])
        if res.sum() == 0 or clear[res].mean() < 0.9: continue
        R, C = np.mgrid[:im.shape[1], :im.shape[2]]; X = tr.c + (C + .5) * tr.a; Y = tr.f + (R + .5) * tr.e
        d = np.hypot(X - cx, Y - cy); valid = (im > 0).all(0)
        nd = (im[1] - im[3]) / (im[1] + im[3] + 1e-6); rel = nd - np.median(nd[(d > 250) & (d < 700) & valid])
        p = np.mean([prob(m, im) for m in models()], axis=0)
        ndvi = (im[3] - im[2]) / (im[3] + im[2] + 1e-6)
        ST = np.maximum(0.5 * p + 0.5 * np.clip(rel / 0.3, 0, 1), np.clip(0.5 - ndvi / 0.2, 0, 1))
        rank = np.minimum(g["Lt"] / 2 - abs(uu), g["Wt"] / 2 - abs(vv))
        A = level_fit(ST, rank, res)
        h = h_from_area(g, A)
        rows.append(dict(site=S, date=pd.to_datetime(os.path.basename(fp)[:8]), area_m2=A, area_relndwi_m2=float(((rel > 0.15) & res).sum() * 9),
                         depth_m=h, vol_geom_m3=vol(g, h), vol_inventory_m3=1.585 * A, below_bed=A <= g["Lb"] * g["Wb"]))
    print(S, "scenes:", sum(r["site"] == S for r in rows), flush=True)
A = pd.DataFrame(rows).sort_values(["site", "date"]); A.to_csv(OD / "areas.csv", index=False)
print(A.round(2).to_string(index=False))

# 3) ICESat-2 crossings
def clip_len(p0, dvec, L, W):
    t0, t1 = -1e9, 1e9
    for pc, dc, half in ((p0[0], dvec[0], L / 2), (p0[1], dvec[1], W / 2)):
        if abs(dc) < 1e-12:
            if abs(pc) > half: return 0.0
            continue
        a, b = (-half - pc) / dc, (half - pc) / dc; t0, t1 = max(t0, min(a, b)), min(t1, max(a, b))
    return max(0.0, t1 - t0)

X2 = []; prof = {}
for S, g in G.items():
    cx, cy, ang, crs = geomref[S]
    for fp in sorted((ROOT / "data/icesat2" / S).glob("*.h5")):
        date = re.search(r"ATL03_(\d{8})", fp.name).group(1)
        with h5py.File(fp) as f:
            for b in [k for k in f if k.startswith("gt") and "heights" in f[k]]:
                hh = f[b]["heights/h_ph"][:]
                if not len(hh): continue
                cf = f[b]["heights/signal_conf_ph"][:]; k = np.maximum(cf[:, 0], cf[:, 4]) >= 3
                la, lo, hh = f[b]["heights/lat_ph"][:][k], f[b]["heights/lon_ph"][:][k], hh[k]
                x, y = transform("EPSG:4326", crs, lo.tolist(), la.tolist()); x, y = np.array(x), np.array(y)
                near = np.hypot(x - cx, y - cy) < 200
                if near.sum() < 30: continue
                x, y, hh = x[near], y[near], hh[near]
                a_ = 0 if not np.isfinite(ang) else ang
                u = (x - cx) * np.cos(a_) + (y - cy) * np.sin(a_); v = -(x - cx) * np.sin(a_) + (y - cy) * np.cos(a_)
                inside = (abs(u) <= g["Lt"] / 2 - 6) & (abs(v) <= g["Wt"] / 2 - 6)
                if inside.sum() < 15: continue
                # along-track coordinate
                c = np.polyfit(y, x, 1); dirv = np.array([c[0], 1.0]); dirv /= np.hypot(*dirv)
                t = (x - cx) * dirv[0] + (y - cy) * dirv[1]; o = np.argsort(t); t, hh, u, v, inside = t[o], hh[o], u[o], v[o], inside[o]
                hist, edges = np.histogram(hh[inside], bins=np.arange(hh[inside].min(), hh[inside].max() + 0.2, 0.1))
                surf = float(np.median(hh[inside][(hh[inside] >= edges[hist.argmax()] - 0.15) & (hh[inside] <= edges[hist.argmax()] + 0.25)]))
                flat = (abs(hh - surf) < 0.25) & (abs(u) <= g["Lt"] / 2 + 10) & (abs(v) <= g["Wt"] / 2 + 10)
                width = float(np.percentile(t[flat], 98) - np.percentile(t[flat], 2)) if flat.sum() > 10 else np.nan
                outer = ((abs(u) > g["Lt"] / 2 + 3) | (abs(v) > g["Wt"] / 2 + 3)) & (abs(u) <= g["Lt"] / 2 + 25) & (abs(v) <= g["Wt"] / 2 + 25)
                tin = t[inside]; left, right = outer & (t < tin.min()), outer & (t > tin.max())
                rimL = float(np.median(hh[left])) if left.sum() > 5 else np.nan; rimR = float(np.median(hh[right])) if right.sum() > 5 else np.nan
                rim = np.nanmean([rimL, rimR])
                # depth that makes the beam's chord through the water rectangle equal the flat width
                p0 = np.array([((0 - cx) * 0), 0.0])
                ud = np.array([dirv[0] * np.cos(a_) + dirv[1] * np.sin(a_), -dirv[0] * np.sin(a_) + dirv[1] * np.cos(a_)])
                tmid = 0.5 * (np.percentile(t[flat], 98) + np.percentile(t[flat], 2)) if flat.sum() > 10 else 0
                i_mid = np.argmin(abs(t - tmid)); pc = np.array([u[i_mid], v[i_mid]])
                hs = np.arange(0, g["D"] + 0.001, 0.01)
                chords = [clip_len(pc, ud, g["Lb"] + 2 * g["s"] * h_, g["Wb"] + 2 * g["s"] * h_) for h_ in hs]
                h_w = float(hs[np.argmin(abs(np.array(chords) - width))]) if np.isfinite(width) else np.nan
                st = f[b].attrs.get("atlas_beam_type", b""); st = st.decode() if isinstance(st, bytes) else str(st)
                X2.append(dict(site=S, date=pd.to_datetime(date).date(), beam=b, beam_type=st, n_inside=int(inside.sum()),
                               surface_m=surf, sd_inside=float(np.std(hh[inside][abs(hh[inside] - surf) < 0.5])),
                               rim_left_m=rimL, rim_right_m=rimR, rim_minus_surface_m=rim - surf, flat_width_m=width,
                               depth_from_width_m=h_w, chord_top_m=clip_len(pc, ud, g["Lt"], g["Wt"])))
                prof[(S, date, b)] = (t, hh, inside, surf, rimL, rimR, g)
X2 = pd.DataFrame(X2); X2.to_csv(OD / "crossings.csv", index=False); print(X2.round(2).to_string(index=False))
json.dump({k: [float(v[0]), float(v[1]), float(v[2])] for k, v in geomref.items()}, open(OD / "rectangles.json", "w"))
import pickle; pickle.dump(prof, open(OD / "profiles.pkl", "wb"))
