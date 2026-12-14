"""Quick-look of PlanetScope scenes at a measured dam: true colour and relative NDWI (soil ring 250-700 m) in a
300 m window, with ICESat-2 crossing beams overlaid. Usage: measured_quicklook.py SITE lat lon"""
import sys, glob, re
from pathlib import Path
import numpy as np, rasterio, h5py
from rasterio.warp import transform
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]; S, lat, lon = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
files = sorted(glob.glob(str(ROOT / f"data/planet_measured/{S}*/*/*AnalyticMS_SR_clip.tif")))
tracks = []
for fp in sorted((ROOT / "data/icesat2" / S).glob("*.h5")):
    with h5py.File(fp) as f:
        for g in [k for k in f if k.startswith("gt") and "heights" in f[k]]:
            la, lo = f[g]["heights/lat_ph"][:], f[g]["heights/lon_ph"][:]
            k = (abs(la - lat) < .003) & (abs(lo - lon) < .003)
            if k.sum() > 20: tracks.append((re.search(r"ATL03_(\d{8})", fp.name).group(1), g, lo[k][::20], la[k][::20]))
n = len(files); fig, axs = plt.subplots(2, n, figsize=(2.6 * n, 5.4), squeeze=False)
for i, fp in enumerate(files):
    with rasterio.open(fp) as src:
        x, y = transform("EPSG:4326", src.crs, [lon], [lat]); r, c = src.index(x[0], y[0]); w = 50
        a = src.read().astype(float) / 10000; g_, re_, b_, n_ = a[1], a[2], a[0], a[3]
        nd = (g_ - n_) / (g_ + n_ + 1e-6); yy, xx = np.mgrid[:nd.shape[0], :nd.shape[1]]; dd = np.hypot(yy - r, xx - c) * 3
        rel = nd - np.nanmedian(nd[(dd > 250) & (dd < 700) & (n_ > 0)])
        sl = np.s_[max(r - w, 0):r + w, max(c - w, 0):c + w]
        rgb = np.dstack([re_[sl], g_[sl], b_[sl]]); rgb = np.clip(rgb / np.nanpercentile(rgb, 98), 0, 1)
        d = Path(fp).name[:8]; axs[0, i].imshow(rgb); axs[0, i].set_title(f"{d[:4]}-{d[4:6]}-{d[6:]}", fontsize=8)
        axs[1, i].imshow(rel[sl] > 0.15, cmap="Blues", vmin=0, vmax=1.3)
        axs[1, i].set_title(f"water px (rel NDWI>0.15): {(rel[sl] > 0.15).sum()*9:.0f} m²", fontsize=7)
        for (td, g, tlo, tla) in tracks:
            tx, ty = transform("EPSG:4326", src.crs, tlo.tolist(), tla.tolist())
            rr = [src.index(a_, b2)[0] - sl[0].start for a_, b2 in zip(tx, ty)]; cc = [src.index(a_, b2)[1] - sl[1].start for a_, b2 in zip(tx, ty)]
            for ax in axs[:, i]: ax.plot(cc, rr, "-", lw=.8, color="red" if abs(int(td) - int(d)) < 60 else "orange", alpha=.8)
    for ax in axs[:, i]: ax.set_xticks([]); ax.set_yticks([]); ax.set_xlim(0, 2 * w); ax.set_ylim(2 * w, 0)
fig.suptitle(f"{S}: PlanetScope true colour (top) and relative-NDWI water (bottom), 300 m window; lines: ICESat-2 beams ({', '.join(sorted({t[0] for t in tracks}))})", fontsize=9)
fig.tight_layout(); fig.savefig(ROOT / f"outputs/figures/quicklook_{S}.png", dpi=110); print(len(files), "scenes,", len(tracks), "beams")
