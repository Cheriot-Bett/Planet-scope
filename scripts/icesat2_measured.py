"""ICESat-2 ATL03 profiles across the three field-measured inventory dams (Boodhley, Sabowanaag, Bali Case).
Without a mapped outline yet, a dam is a circle of its inventory polygon area around its listed centre; every beam
passing within that radius + 40 m is kept. Heights: WGS84 ellipsoid, signal photons (land or inland water conf >= 3).
Outputs: outputs/icesat2/measured_profiles.csv (photons within 250 m), outputs/figures/fig_icesat2_measured.png"""
import json, re, os, sys
from pathlib import Path
import numpy as np, pandas as pd, h5py
from pyproj import Transformer
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
C = json.load(open(sys.argv[1])); T = Transformer.from_crs("EPSG:4326", "EPSG:32638", always_xy=True)
rows = []
for S, (lat, lon, area) in C.items():
    cx, cy = T.transform(lon, lat); r = np.sqrt(area / np.pi)
    for fp in sorted((ROOT / "data/icesat2" / S).glob("*.h5")):
        date = re.search(r"ATL03_(\d{8})", fp.name).group(1)
        with h5py.File(fp) as f:
            for g in [k for k in f if k.startswith("gt") and "heights" in f[k]]:
                h = f[g]["heights/h_ph"][:]
                if not len(h): continue
                la, lo = f[g]["heights/lat_ph"][:], f[g]["heights/lon_ph"][:]
                cf = f[g]["heights/signal_conf_ph"][:]; k = np.maximum(cf[:, 0], cf[:, 4]) >= 3
                x, y = T.transform(lo[k], la[k]); x, y = np.asarray(x), np.asarray(y); dist = np.hypot(x - cx, y - cy)
                near = dist < 250
                if near.sum() < 20 or dist.min() > r + 40: continue
                st = f[g].attrs.get("atlas_beam_type", b""); st = st.decode() if isinstance(st, bytes) else str(st)
                xs, ys, hs, ds = x[near], y[near], h[k][near], dist[near]
                i0 = np.argmin(ds); along = np.sign((ys - ys[i0]) * (1 if ys[-1] > ys[0] else -1)) * np.hypot(xs - xs[i0], ys - ys[i0])
                rows.append(pd.DataFrame(dict(site=S, date=date, beam=g, beam_type=st, along_m=along, h=hs, dist_centre=ds, r_m=r, miss_m=ds.min())))
P = pd.concat(rows); P.to_csv(ROOT / "outputs/icesat2/measured_profiles.csv", index=False)
G = list(P.groupby(["site", "date", "beam"])); n = len(G); nc = 3; nr = int(np.ceil(n / nc))
fig, axs = plt.subplots(nr, nc, figsize=(15, 3.1 * nr), squeeze=False)
for ax, ((S, d, b), g) in zip(axs.flat, G):
    inn = g.dist_centre <= g.r_m
    ax.plot(g.along_m[~inn], g.h[~inn], ".", ms=2, color="0.5"); ax.plot(g.along_m[inn], g.h[inn], ".", ms=2, color="tab:blue")
    lo_, hi_ = np.percentile(g.h, [1, 99]); ax.set_ylim(lo_ - 1, hi_ + 1)
    ax.set_title(f"{S} {d[:4]}-{d[4:6]}-{d[6:]} {b} ({g.beam_type.iloc[0]}), passes {g.miss_m.iloc[0]:.0f} m from centre", fontsize=8)
    ax.grid(alpha=.3); ax.tick_params(labelsize=7); ax.set_xlabel("along track from closest point (m)", fontsize=7); ax.set_ylabel("ellipsoid height (m)", fontsize=7)
for ax in list(axs.flat)[n:]: ax.axis("off")
fig.tight_layout(); fig.savefig(ROOT / "outputs/figures/fig_icesat2_measured.png", dpi=120)
print(P.groupby(["site", "date", "beam", "beam_type"]).agg(n=("h", "size"), miss=("miss_m", "first"), r=("r_m", "first"),
      h_in_med=("h", lambda s: np.nan), ).round(1).to_string())
