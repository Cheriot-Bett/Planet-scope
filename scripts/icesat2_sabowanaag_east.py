"""ICESat-2 ATL03 across the eastern Sabowanaag dam (inventory OID 744; polygon 4,989 m2, treated as a circle of that
area, r = 40 m). Signal photons (land or inland-water confidence >= 3); basin interior = within r of the centre;
ground = 60-150 m from the centre. Output: outputs/icesat2/sabowanaag_east_profiles.csv,
outputs/figures/fig_icesat2_sabowanaag_east.png"""
import re
from pathlib import Path
import numpy as np, pandas as pd, h5py
from pyproj import Transformer
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]; T = Transformer.from_crs("EPSG:4326", "EPSG:32638", always_xy=True)
import sys; sys.path.insert(0, str(Path(__file__).parent)); from hafirlib import site_coords
lat, lon, area = site_coords()["sabowanaag_east"]
cx, cy = T.transform(lon, lat); r = np.sqrt(area / np.pi); rows = []
for fp in sorted((ROOT / "data/icesat2/Sabowanaag_east").glob("*.h5")):
    date = re.search(r"ATL03_(\d{8})", fp.name).group(1)
    with h5py.File(fp) as f:
        for g in [k for k in f if k.startswith("gt") and "heights" in f[k]]:
            h = f[g]["heights/h_ph"][:]
            if not len(h): continue
            la, lo = f[g]["heights/lat_ph"][:], f[g]["heights/lon_ph"][:]
            cf = f[g]["heights/signal_conf_ph"][:]; k = np.maximum(cf[:, 0], cf[:, 4]) >= 3
            x, y = T.transform(lo[k], la[k]); x, y = np.asarray(x), np.asarray(y); d = np.hypot(x - cx, y - cy)
            near = d < 250
            if near.sum() < 20 or d.min() > r + 40: continue
            st = f[g].attrs.get("atlas_beam_type", b""); st = st.decode() if isinstance(st, bytes) else str(st)
            xs, ys, hs, ds = x[near], y[near], h[k][near], d[near]
            i0 = np.argmin(ds); along = np.sign(ys - ys[i0]) * np.hypot(xs - xs[i0], ys - ys[i0])
            rows.append(pd.DataFrame(dict(date=date, beam=g, beam_type=st, along_m=along, h=hs, dist=ds, miss_m=ds.min())))
P = pd.concat(rows); P.to_csv(ROOT / "outputs/icesat2/sabowanaag_east_profiles.csv", index=False)
G = list(P.groupby(["date", "beam"]))
fig, axs = plt.subplots(1, len(G), figsize=(5.2 * len(G), 3.6), squeeze=False)
for ax, ((d, b), g) in zip(axs.flat, G):
    inn = g.dist <= r; ring = (g.dist > 60) & (g.dist < 150)
    gr = np.median(g.h[ring]) if ring.sum() > 5 else np.nan; bi = np.median(g.h[inn]) if inn.sum() > 5 else np.nan
    bmin = np.percentile(g.h[inn], 10) if inn.sum() > 5 else np.nan
    print(f"{d} {b} {g.beam_type.iloc[0]:6s} miss {g.miss_m.iloc[0]:5.1f} m | n_in {inn.sum():4d} | ground {gr:8.2f} | basin median {bi:8.2f} (p10 {bmin:8.2f}) | depth {gr-bi:5.2f} m (to p10 {gr-bmin:5.2f})")
    ax.plot(g.along_m[~inn], g.h[~inn], ".", ms=2, color="0.5", label="outside basin")
    ax.plot(g.along_m[inn], g.h[inn], ".", ms=2, color="tab:blue", label="inside (r = 40 m)")
    if np.isfinite(gr): ax.axhline(gr, color="0.3", lw=1); ax.text(-245, gr + 0.1, f"ground {gr:,.1f} m", fontsize=8)
    lo_, hi_ = np.percentile(g.h, [1, 99]); ax.set_ylim(lo_ - 1, hi_ + 1); ax.set_xlim(-250, 250)
    ax.set_title(f"Sabowanaag east, {d[:4]}-{d[4:6]}-{d[6:]}, {b} ({g.beam_type.iloc[0]})\npasses {g.miss_m.iloc[0]:.0f} m from centre", fontsize=9)
    ax.set_xlabel("along track (m)"); ax.set_ylabel("height above WGS84 ellipsoid (m)"); ax.grid(alpha=.3)
axs.flat[0].legend(fontsize=7, markerscale=4)
fig.tight_layout(); fig.savefig(ROOT / "outputs/figures/fig_icesat2_sabowanaag_east.png", dpi=130)
