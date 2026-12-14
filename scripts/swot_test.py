"""SWOT test at Qolujeed #4 and Dam #9: does SWOT water surface elevation (WSE) track the water level?
Per overpass: water pixels (class 3-7) within R of the dam; WSE = height - geoid - tides (as swot_timeseries.py);
robust median after 3*MAD clipping. Quality: 'good' = classification_qual == 0 and geolocation_qual == 0.
Pairs each overpass with the nearest clear PlanetScope scene (final method area) within +/-2 days.
Test: WSE must rise with PlanetScope area. Scatter about a monotonic (isotonic) fit = WSE noise (m).
Outputs: outputs/swot/swot_pairs.csv, swot_test_summary.txt, outputs/figures/fig_swot_test.png"""
from pathlib import Path
import glob
import numpy as np, pandas as pd
from scipy import stats

class IsotonicRegression:
    """Minimal increasing isotonic fit (pool-adjacent-violators); predict by interpolation."""
    def fit(self, x, y):
        o = np.argsort(np.asarray(x, float)); xs = np.asarray(x, float)[o]; ys = np.asarray(y, float)[o]
        v, w, n = [], [], []
        for yi in ys:
            v.append(yi); w.append(1.0); n.append(1)
            while len(v) > 1 and v[-2] > v[-1]:
                tw = w[-2] + w[-1]; v[-2] = (v[-2] * w[-2] + v[-1] * w[-1]) / tw; w[-2] = tw; n[-2] += n[-1]; v.pop(); w.pop(); n.pop()
        self.x_, self.y_ = xs, np.repeat(v, n); return self
    def predict(self, x): return np.interp(np.asarray(x, float), self.x_, self.y_)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.dates as mdates
ROOT = Path(__file__).resolve().parents[1]; OD = ROOT / "outputs/swot"; OD.mkdir(exist_ok=True)
R_M = {"Qolujeed_4": 90.0, "Dam_9": 85.0}
d = pd.concat([pd.read_parquet(f) for f in glob.glob(str(ROOT / "data/swot_extract/*.parquet"))], ignore_index=True)
d = d[d.dam.isin(R_M)].copy()
d["date"] = pd.to_datetime(d.granule.str.split("_").str[7].str[:8])
d["pass"] = d.granule.str.split("_").str[5]
d["wse"] = d.height - d.geoid - d.solid_earth_tide - d.load_tide_fes - d.pole_tide
d["r"] = np.hypot(d.x_m, d.y_m)
d["good"] = (d.classification_qual == 0) & (d.geolocation_qual == 0)
d["sig_h"] = (d.phase_noise_std * d.dheight_dphase).abs()
def robust(h):
    med = np.median(h); mad = 1.4826 * np.median(np.abs(h - med)); k = np.abs(h - med) <= max(3 * mad, 0.25)
    return float(np.median(h[k])), float(mad), int(k.sum())
rows = []
for (dam, date, gran), g in d.groupby(["dam", "date", "granule"]):
    w = g[(g.r <= R_M[dam]) & g.classification.isin([3, 4, 5, 6, 7])]
    row = dict(dam=dam, date=date, granule=gran, pass_=g["pass"].iloc[0], n_water=len(w), n_good=int(w.good.sum()),
               cross_track_km=float(g.cross_track.mean() / 1000))
    if len(w):
        wf = w.water_frac.clip(0, 1)
        row["swot_area_m2"] = float(np.where(w.classification.isin([4, 7]), w.pixel_area, w.pixel_area * wf).sum())
        row["wse_m"], row["wse_mad_m"], row["n_used"] = robust(w.wse.values)
        row["sig_h_med_m"] = float(np.median(w.sig_h))
        if w.good.sum() >= 3: row["wse_good_m"], row["wse_good_mad_m"], _ = robust(w[w.good].wse.values)
    else: row["swot_area_m2"] = 0.0
    rows.append(row)
ts = pd.DataFrame(rows).sort_values("granule").groupby(["dam", "date"]).tail(1).sort_values(["dam", "date"])   # latest reprocessing
pl = pd.read_csv(ROOT / "outputs/areas/areas_all.csv", parse_dates=["date"])
pl = pl[pl.site.isin(R_M)][["site", "date", "area_main_m2"]].rename(columns={"site": "dam", "date": "pdate"}).sort_values("pdate")
p = pd.merge_asof(ts.sort_values("date"), pl, left_on="date", right_on="pdate", by="dam", direction="nearest", tolerance=pd.Timedelta("2D"))
p.to_csv(OD / "swot_pairs.csv", index=False)
out = []
def say(s): print(s); out.append(s)
for dam in R_M:
    t = p[p.dam == dam]; say(f"\n== {dam}: {len(t)} overpasses, passes {sorted(t.pass_.unique())}, cross-track {t.cross_track_km.abs().min():.0f}-{t.cross_track_km.abs().max():.0f} km")
    say(f"  overpasses with >=5 water pixels: {(t.n_water >= 5).sum()}; median water pixels {t.n_water[t.n_water > 0].median():.0f}; "
        f"median within-overpass WSE spread (MAD) {t.wse_mad_m.median():.2f} m; median per-pixel height noise {t.sig_h_med_m.median():.2f} m")
    a = t.dropna(subset=["area_main_m2"]); a = a[a.n_water >= 5]
    say(f"  pairs with PlanetScope (+/-2 d, >=5 water px): {len(a)}")
    if len(a) >= 5:
        r = stats.pearsonr(a.swot_area_m2, a.area_main_m2)[0]; b = (a.swot_area_m2 - a.area_main_m2)
        say(f"  AREA: SWOT vs PlanetScope r = {r:.2f}, bias {b.mean():+.0f} m2, RMSE {np.sqrt((b**2).mean()):.0f} m2, mean Planet area {a.area_main_m2.mean():.0f} m2")
        rho = stats.spearmanr(a.area_main_m2, a.wse_m)
        iso = IsotonicRegression().fit(a.area_main_m2, a.wse_m); res = a.wse_m - iso.predict(a.area_main_m2)
        lin = stats.linregress(a.area_main_m2, a.wse_m)
        say(f"  LEVEL: Spearman(PlanetScope area, SWOT WSE) = {rho.correlation:.2f} (p = {rho.pvalue:.3f}); slope {lin.slope*1000:.2f} m per 1000 m2")
        say(f"         WSE range {a.wse_m.min():.2f}-{a.wse_m.max():.2f} m ({a.wse_m.max()-a.wse_m.min():.2f} m); "
            f"scatter about monotonic fit: robust SD {1.4826*np.median(np.abs(res-np.median(res))):.2f} m, RMSE {np.sqrt((res**2).mean()):.2f} m")
        for nmin in [20, 50]:
            s = a[a.n_water >= nmin]
            if len(s) >= 5:
                rr = stats.spearmanr(s.area_main_m2, s.wse_m).correlation
                rs = s.wse_m - IsotonicRegression().fit(s.area_main_m2, s.wse_m).predict(s.area_main_m2)
                say(f"         only overpasses with >= {nmin} water px (n={len(s)}): Spearman {rr:.2f}, scatter RMSE {np.sqrt((rs**2).mean()):.2f} m")
        g = a.dropna(subset=["wse_good_m"]) if "wse_good_m" in a else a.iloc[:0]
        say(f"         overpasses with >=3 pixels passing both SWOT quality flags: {len(g)}")
        if len(g) >= 5:
            rs = g.wse_good_m - IsotonicRegression().fit(g.area_main_m2, g.wse_good_m).predict(g.area_main_m2)
            say(f"         quality-flag-clean pixels only (n={len(g)}): Spearman {stats.spearmanr(g.area_main_m2, g.wse_good_m).correlation:.2f}, scatter RMSE {np.sqrt((rs**2).mean()):.2f} m")
        for pas, s in a.groupby("pass_"):
            if len(s) >= 4: say(f"         pass {pas} (n={len(s)}): median WSE {s.wse_m.median():.2f} m, Spearman {stats.spearmanr(s.area_main_m2, s.wse_m).correlation:.2f}")
open(OD / "swot_test_summary.txt", "w").write("\n".join(out) + "\n")
# figure
fig, ax = plt.subplots(2, 3, figsize=(15, 8))
for i, dam in enumerate(R_M):
    t = p[p.dam == dam]; ok = t.n_water >= 5; a = t[ok].dropna(subset=["area_main_m2"])
    plq = pl[pl.dam == dam]
    ax[i, 0].plot(plq.pdate, plq.area_main_m2, "-", color="#2a6fb0", lw=1, label="PlanetScope area")
    ax2 = ax[i, 0].twinx()
    for pas, mk in zip(sorted(t.pass_.unique()), ["o", "s"]):
        s = t[ok & (t.pass_ == pas)]; ax2.errorbar(s.date, s.wse_m, yerr=s.wse_mad_m, fmt=mk, ms=3.5, color="#c0392b", lw=.7, capsize=2, label=f"SWOT WSE, pass {pas}")
    ax[i, 0].xaxis.set_major_locator(mdates.YearLocator()); ax[i, 0].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax[i, 0].set_ylabel("PlanetScope water area (m²)", color="#2a6fb0"); ax2.set_ylabel("SWOT WSE (m)", color="#c0392b")
    ax[i, 0].set_title(f"{dam.replace('_', ' #')}: time series", loc="left"); ax2.legend(loc="upper left", fontsize=8, frameon=False)
    m = max(a.swot_area_m2.max(), a.area_main_m2.max()) * 1.05 if len(a) else 1
    ax[i, 1].plot([0, m], [0, m], "k--", lw=.7); ax[i, 1].scatter(a.area_main_m2, a.swot_area_m2, s=14, color="#2a6fb0")
    ax[i, 1].set_xlabel("PlanetScope area (m²)"); ax[i, 1].set_ylabel("SWOT area (m²)"); ax[i, 1].set_title("SWOT vs PlanetScope area", loc="left")
    sc = ax[i, 2].scatter(a.area_main_m2, a.wse_m, c=a.n_water, s=16, cmap="viridis")
    if len(a) >= 5:
        xs = np.sort(a.area_main_m2.values); ax[i, 2].plot(xs, IsotonicRegression().fit(a.area_main_m2, a.wse_m).predict(xs), "-", color="0.4", lw=1)
    ax[i, 2].set_xlabel("PlanetScope area (m²)"); ax[i, 2].set_ylabel("SWOT WSE (m)"); ax[i, 2].set_title("SWOT level vs PlanetScope area", loc="left")
    plt.colorbar(sc, ax=ax[i, 2], label="SWOT water pixels")
fig.tight_layout(); fig.savefig(ROOT / "outputs/figures/fig_swot_test.png", dpi=160)
