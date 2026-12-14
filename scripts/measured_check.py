"""Diagnostic: placed top rectangle + ICESat-2 beam over the PlanetScope scene nearest the crossing, and the profile."""
import json, pickle, glob
from pathlib import Path
import numpy as np, rasterio, h5py
from rasterio.warp import transform
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]; OD = ROOT / "outputs/measured"
R = json.load(open(OD / "rectangles.json")); P = pickle.load(open(OD / "profiles.pkl", "rb"))
G = {"Boodhley": (100, 45, "20200408"), "Sabowanaag": (88, 88, "20260716")}
fig, ax = plt.subplots(2, 2, figsize=(11, 9))
for i, (S, (L, W, sd)) in enumerate(G.items()):
    cx, cy, a = R[S]; fp = glob.glob(str(ROOT / f"data/planet_measured/{S}*/*/{sd}*SR_clip.tif"))[0]
    with rasterio.open(fp) as src:
        im = src.read([3, 2, 1]).astype(float) / 1e4; tr = src.transform; crs = src.crs
    r0, c0 = ~tr * (cx, cy); w = 45
    rgb = np.clip(np.moveaxis(im, 0, -1) / np.percentile(im, 98), 0, 1)
    ax[0, i].imshow(rgb[int(c0 * 0 + r0) - w:int(r0) + w, int(c0) - w:int(c0) + w], extent=[-w * 3, w * 3, -w * 3, w * 3])
    cs = np.array([[-L / 2, -W / 2], [L / 2, -W / 2], [L / 2, W / 2], [-L / 2, W / 2], [-L / 2, -W / 2]])
    xy = np.c_[cs[:, 0] * np.cos(a) - cs[:, 1] * np.sin(a), cs[:, 0] * np.sin(a) + cs[:, 1] * np.cos(a)]
    ax[0, i].plot(xy[:, 0], xy[:, 1], "c-")
    for k, (t, hh, inside, surf, rl, rr, g) in P.items():
        if k[0] != S: continue
        with h5py.File(next((ROOT / "data/icesat2" / S).glob(f"*{k[1]}*.h5"))) as f:
            la, lo = f[k[2]]["heights/lat_ph"][::5], f[k[2]]["heights/lon_ph"][::5]
        x, y = transform("EPSG:4326", crs, lo.tolist(), la.tolist()); x, y = np.array(x) - cx, np.array(y) - cy
        m = (abs(x) < w * 3) & (abs(y) < w * 3); ax[0, i].plot(x[m], y[m], "r.", ms=1)
        ax[1, i].plot(t, hh, ".", ms=2, c="0.5"); ax[1, i].plot(t[inside], hh[inside], ".", ms=2, c="b")
        ax[1, i].axhline(surf, c="b", lw=.6); ax[1, i].set_ylim(surf - 3, surf + 5)
        ax[1, i].set_title(f"{S} {k[1]} {k[2]}  (blue = inside placed top rectangle)", fontsize=9)
    ax[0, i].set_title(f"{S} PlanetScope {sd}, placed {L}x{W} m top", fontsize=9)
fig.tight_layout(); fig.savefig(OD / "check.png", dpi=90)
