"""Figure 8: ICESat-2 at the three field-measured hafirs.
Top: PlanetScope scene nearest each crossing, measured top rectangle (cyan) and beam track (red).
Bottom: signal photon heights along the beam (blue inside the top rectangle, grey outside), the median ground 3-60 m
outside the rectangle (solid grey) and the measured bed (ground - measured depth, dashed).
Dimensions: cost workbook v8. Rectangles: outputs/measured/rectangles.json (measured_compare.py; Bali placed on the dark
basin floor). Output: outputs/figures/fig8_measured_icesat2.png"""
import json, glob, re
from pathlib import Path
import numpy as np, h5py, rasterio
from pyproj import Transformer
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]; R = json.load(open(ROOT / "outputs/measured/rectangles.json"))
PANELS = [  # site, title, top L, top W, depth, planet date, [(atl03 date, beam, min conf, label)]
    ("Boodhley", "(a) Boodhley, 28 Apr 2020: water", 100, 45, 4.0, "20200408", [("20200428", "gt3r", 3, "strong beam")]),
    ("Sabowanaag", "(b) Sabowanaag 2, 16 Jul 2026: near-empty floor", 88, 88, 3.0, "20260716", [("20260716", "gt1l", 3, "strong beam")]),
    ("Bali_Case", "(c) Bali Case, 4 Nov 2020: dry floor, corner", 100, 100, 3.0, "20201104",
     [("20201104", "gt2r", 2, "weak beam, low-conf. incl.")])]
INK, GRID, BLUE, BLUE2, RED, CYAN = "#333333", "#d9d9d9", "#2a6fb0", "#7fb2e0", "#d1495b", "#17becf"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#999999", "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
fig, axs = plt.subplots(2, 3, figsize=(13, 8.2), gridspec_kw=dict(height_ratios=[1, 0.85]))
W = 110  # image half-width (m)
for j, (S, title, L, Wd, D, pdate, beams) in enumerate(PANELS):
    cx, cy, a = R[S]
    fp = sorted(glob.glob(str(ROOT / f"data/planet_measured/*/*/{pdate}*AnalyticMS_SR_clip.tif")) +
                glob.glob(str(ROOT / f"data/planet_measured/{S}*/*/{pdate}*AnalyticMS_SR_clip.tif")))[0]
    with rasterio.open(fp) as src:
        im = src.read([3, 2, 1]).astype(float); tr = src.transform; crs = src.crs
    T = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    c0, r0 = ~tr * (cx, cy); n = int(W / 3)
    pad = np.full((3, im.shape[1] + 2 * n, im.shape[2] + 2 * n), np.nan); pad[:, n:-n, n:-n] = im
    sub = np.moveaxis(pad[:, int(r0):int(r0) + 2 * n, int(c0):int(c0) + 2 * n], 0, -1)
    sub = np.nan_to_num(sub / np.nanpercentile(sub, 99), nan=1.0)
    ax = axs[0, j]; ax.imshow(np.clip(sub, 0, 1), extent=[-W, W, -W, W])
    cs = np.array([[-L / 2, -Wd / 2], [L / 2, -Wd / 2], [L / 2, Wd / 2], [-L / 2, Wd / 2], [-L / 2, -Wd / 2]])
    ax.plot(cs[:, 0] * np.cos(a) - cs[:, 1] * np.sin(a), cs[:, 0] * np.sin(a) + cs[:, 1] * np.cos(a), color=CYAN, lw=1.5)
    ax.set_title(title, loc="left", fontsize=10, color=INK); ax.set_xticks([]); ax.set_yticks([])
    ax.text(-W + 6, -W + 8, f"PlanetScope {pdate[:4]}-{pdate[4:6]}-{pdate[6:]}", color="w", fontsize=8)
    ax.plot([W - 60, W - 10], [-W + 10] * 2, "w-", lw=2); ax.text(W - 35, -W + 15, "50 m", color="w", ha="center", fontsize=8)
    bx = axs[1, j]; grounds = []
    for k, (d, b, cmin, lab) in enumerate(beams):
        H, X, Y = [], [], []
        for h5 in (ROOT / "data/icesat2" / S).glob(f"ATL03_{d}*.h5"):   # a date can have more than one granule
            with h5py.File(h5) as f:
                if b not in f or "heights" not in f[b]: continue
                cf = f[b]["heights/signal_conf_ph"][:]
                if not len(cf): continue
                m = np.maximum(cf[:, 0], cf[:, 4]) >= cmin
                xx, yy = T.transform(f[b]["heights/lon_ph"][:][m], f[b]["heights/lat_ph"][:][m])
                H.append(f[b]["heights/h_ph"][:][m]); X.append(np.asarray(xx)); Y.append(np.asarray(yy))
        h, x, y = np.concatenate(H), np.concatenate(X) - cx, np.concatenate(Y) - cy
        near = np.hypot(x, y) < 200; x, y, h = x[near], y[near], h[near]
        u = x * np.cos(a) + y * np.sin(a); v = -x * np.sin(a) + y * np.cos(a); dout = np.maximum(abs(u) - L / 2, abs(v) - Wd / 2)
        p = np.polyfit(y, x, 1); dv = np.array([p[0], 1.0]); dv /= np.hypot(*dv); t = x * dv[0] + y * dv[1]
        ins = dout < 0; ring = (dout > 3) & (dout < 60); g = np.median(h[ring]); grounds.append(g)
        kk = (abs(x) < W) & (abs(y) < W); ax.plot(x[kk][::3], y[kk][::3], ".", color=RED if k == 0 else "#f4a259", ms=1)
        if k == 0: flat = float(np.median(h[dout < -5]))
        mk = "." if k == 0 else "x"
        bx.plot(t[~ins], h[~ins], mk, ms=2.5 if k == 0 else 3, color="#9a9a9a", mew=.6)
        bx.plot(t[ins], h[ins], mk, ms=2.5 if k == 0 else 3, color=BLUE if k == 0 else BLUE2, mew=.6,
                label=f"inside top rectangle ({lab})")
        if k == 0: bx.plot([], [], ".", ms=2.5, color="#9a9a9a", label="outside")
    g = float(np.median(grounds)); lo = g - D
    bx.axhline(g, color="#777777", lw=1); bx.text(bx.get_xlim()[0] if False else -195, g + .15, f"ground {g:,.1f} m", fontsize=8, color=INK)
    bx.axhline(lo, color=INK, lw=1, ls="--"); bx.text(-195, lo - .45, f"measured bed (ground − {D:.0f} m)", fontsize=8, color=INK)
    bx.text(60, flat - .45, f"{'water surface' if S == 'Boodhley' else 'floor'} {flat:,.1f} m", fontsize=8, color=BLUE)
    ax.set_xlim(-W, W); ax.set_ylim(-W, W)
    bx.set_xlim(-200, 200); bx.set_ylim(lo - 2, g + 4); bx.grid(axis="y", color=GRID, lw=.6); bx.set_axisbelow(True)
    bx.spines[["top", "right"]].set_visible(False); bx.set_xlabel("distance along beam (m)")
    if j == 0: bx.set_ylabel("height above WGS84 ellipsoid (m)")
    bx.legend(loc="upper right", fontsize=7.5, frameon=True, framealpha=.9, edgecolor="none", markerscale=3)
fig.tight_layout(); out = ROOT / "outputs/figures/fig8_measured_icesat2.png"; fig.savefig(out, dpi=200); print(out)
