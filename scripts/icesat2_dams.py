"""Which ICESat-2 beams cross each dam, and what they measure.
For each subset file (data/icesat2/<site>/*.h5) and beam: signal photons (medium/high confidence for land or inland
water) are placed on the basin grid; a beam 'crosses' when >= 30 signal photons fall inside the basin outline.
For each crossing: heights (WGS84 ellipsoid; the geoid is ~constant over 600 m, so differences are exact) of the
basin interior (outline eroded by 15 m, i.e. away from the side slopes), of the ground within 15-60 m outside the
outline, the spread of interior heights (flat water << 0.1 m), and PlanetScope area on the nearest date (+/- 5 days).
Outputs: outputs/icesat2/crossings.csv, outputs/figures/fig_icesat2_profiles.png"""
import glob, os, re
from pathlib import Path
import numpy as np, pandas as pd, h5py, rasterio
from rasterio.warp import transform
from scipy import ndimage
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]; OD = ROOT / "outputs/icesat2"; OD.mkdir(exist_ok=True)
A = pd.read_csv(ROOT / "outputs/areas/areas_all.csv", parse_dates=["date"])
rows, prof = [], []
for sd in sorted((ROOT / "data/icesat2").glob("*")):
    S = sd.name
    if not (ROOT / f"outputs/basins/{S}_basin.tif").exists(): continue  # field-measured dams are handled in measured_icesat2
    with rasterio.open(ROOT / f"outputs/basins/{S}_basin.tif") as b: basin = b.read(1) > 0; tr, crs = b.transform, b.crs
    px = abs(tr.a); inner = ndimage.binary_erosion(basin, iterations=int(15 / px))
    ring = ndimage.binary_dilation(basin, iterations=int(60 / px)) & ~ndimage.binary_dilation(basin, iterations=int(15 / px))
    pl = A[A.site == S].set_index("date").area_main_m2.sort_index()
    for fp in sorted(sd.glob("*.h5")):
        m = re.search(r"ATL03_(\d{8})", os.path.basename(fp)); date = pd.to_datetime(m.group(1)) if m else None
        with h5py.File(fp, "r") as f:
            for g in [k for k in f.keys() if k.startswith("gt")]:
                if "heights/h_ph" not in f[g] or f[g]["heights/h_ph"].shape[0] == 0: continue
                h = f[g]["heights/h_ph"][:]; la = f[g]["heights/lat_ph"][:]; lo = f[g]["heights/lon_ph"][:]
                conf = f[g]["heights/signal_conf_ph"][:]; conf = np.maximum(conf[:, 0], conf[:, 4])
                k = conf >= 3
                if k.sum() < 10: continue
                h, la, lo = h[k], la[k], lo[k]
                x, y = transform("EPSG:4326", crs, lo.tolist(), la.tolist()); x, y = np.array(x), np.array(y)
                r, c = rasterio.transform.rowcol(tr, x, y); r, c = np.array(r), np.array(c)
                ok = (r >= 0) & (r < basin.shape[0]) & (c >= 0) & (c < basin.shape[1])
                inb = np.zeros_like(ok); inn = np.zeros_like(ok); inr = np.zeros_like(ok)
                inb[ok] = basin[r[ok], c[ok]]; inn[ok] = inner[r[ok], c[ok]]; inr[ok] = ring[r[ok], c[ok]]
                if inb.sum() < 30: continue
                strong = "strong" if f[g].attrs.get("atlas_beam_type", b"").decode() == "strong" else "weak"
                near = pl.iloc[np.argmin(abs(pl.index - date))] if len(pl) else np.nan
                dd = int(min(abs(pl.index - date)).days) if len(pl) else 999
                hi = h[inn]
                rows.append(dict(site=S, date=date.date(), beam=g, beam_type=strong, n_basin=int(inb.sum()), n_interior=int(inn.sum()),
                                 interior_med=np.median(hi) if len(hi) else np.nan, interior_p10=np.percentile(hi, 10) if len(hi) else np.nan,
                                 interior_sd=np.std(hi) if len(hi) > 5 else np.nan,
                                 interior_iqr=np.subtract(*np.percentile(hi, [75, 25])) if len(hi) > 5 else np.nan,
                                 ring_med=np.median(h[inr]) if inr.any() else np.nan, n_ring=int(inr.sum()),
                                 planet_area_m2=near if dd <= 5 else np.nan, planet_dt_days=dd, file=os.path.basename(fp)))
                xs = (x - x.mean()) * (x[-1] - x[0] > 0 or -1) ; s_al = np.hypot(x - x.min(), y - y[np.argmin(x)])
                prof.append((S, date.date(), g, strong, s_al, h, inb, inn))
t = pd.DataFrame(rows); t.to_csv(OD / "crossings.csv", index=False)
print(t.round(2).to_string(index=False) if len(t) else "no crossings")
if len(prof):
    n = len(prof); nc = 3; nr = int(np.ceil(n / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(15, 3.2 * nr), squeeze=False)
    for ax, (S, d, g, st, s_al, h, inb, inn) in zip(axs.flat, prof):
        ax.plot(s_al[~inb], h[~inb], ".", ms=2, color="0.5", label="outside basin")
        ax.plot(s_al[inb], h[inb], ".", ms=2, color="tab:blue", label="inside basin outline")
        row = t[(t.site == S) & (t.date == d) & (t.beam == g)].iloc[0]
        pa = f"PlanetScope area {row.planet_area_m2:.0f} m² (±{row.planet_dt_days} d)" if row.planet_dt_days <= 5 else "before the PlanetScope record"
        ax.set_title(f"{S.replace('_', ' #')}, {d}, beam {g} ({st})\n{pa}", fontsize=9)
        if S == "Qolujeed_4":
            ax.axhline(1574.5 - 13.97, color="tab:red", ls="--", lw=1.2); ax.text(s_al.min(), 1574.5 - 13.97 + 0.15, "SWOT water level, dam full (2024)", color="tab:red", fontsize=8)
        lo_, hi_ = np.percentile(h, [1, 99]); ax.set_ylim(lo_ - 1, hi_ + 1); ax.set_xlabel("along-track distance (m)", fontsize=8); ax.set_ylabel("ellipsoid height (m)", fontsize=8)
        ax.grid(alpha=.3); ax.tick_params(labelsize=8)
    for ax in list(axs.flat)[n:]: ax.axis("off")
    axs.flat[0].legend(fontsize=7, markerscale=4)
    fig.tight_layout(); fig.savefig(ROOT / "outputs/figures/fig_icesat2_profiles.png", dpi=130)
