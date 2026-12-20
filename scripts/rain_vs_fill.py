"""Do hafir fill events line up with rain? CHIRPS daily rainfall (UCSB-CHG/CHIRPS/DAILY, ~5 km) at each basin centroid
from Earth Engine, against the PlanetScope water-area record (outputs/areas/areas_all.csv, area_main_m2).

Fill event: the 3-scene running median of water area rises by more than max(10% of basin area, 500 m2) between two
consecutive scenes. For each event: rain between the two scenes (plus 3 days before the earlier one, to allow runoff
lag); compared with the same sum over every other scene interval at that dam.
usage: rain_vs_fill.py <gcloud project>   (needs earthengine-api; e.g. ../Assn six/.venv/bin/python)
Outputs: data/chirps_daily.csv (cached; re-fetched when a project is given), outputs/rain/rain_fill_events.csv, fig_rain_vs_area.png
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/rain"; OUT.mkdir(parents=True, exist_ok=True)
START, END = "2023-06-01", "2026-12-01"
LAG = 3

def fetch(project):
    import ee
    ee.Initialize(project=project)
    b = pd.read_csv(ROOT / "outputs/basins/basins.csv")
    col = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY").filterDate(START, END).select("precipitation")
    frames = []
    for _, r in b.iterrows():
        rows = col.getRegion(ee.Geometry.Point([r.centroid_lon, r.centroid_lat]), 5566).getInfo()
        d = pd.DataFrame(rows[1:], columns=rows[0])
        frames.append(pd.DataFrame({"site": r.site, "date": pd.to_datetime(d.time, unit="ms").dt.normalize(),
                                    "rain_mm": d.precipitation.astype(float)}))
    out = pd.concat(frames).drop_duplicates(["site", "date"]).sort_values(["site", "date"])
    out.to_csv(ROOT / "data/chirps_daily.csv", index=False)
    return out

def intervals(a, rain, site, basin_m2):
    d = a[a.site == site].sort_values("date").drop_duplicates("date").reset_index(drop=True)
    d["sm"] = d.area_main_m2.rolling(3, center=True, min_periods=1).median()
    r = rain[rain.site == site].set_index("date").rain_mm
    rows = []
    for i in range(1, len(d)):
        t0, t1 = d.date[i - 1], d.date[i]
        rows.append(dict(site=site, t0=t0.date(), t1=t1.date(), days=(t1 - t0).days,
                         d_area=d.sm[i] - d.sm[i - 1], rain_mm=r[t0 - pd.Timedelta(days=LAG):t1].sum(),
                         rain_max_day=r[t0 - pd.Timedelta(days=LAG):t1].max()))
    iv = pd.DataFrame(rows)
    iv["fill"] = iv.d_area > max(0.1 * basin_m2, 500)
    return d, r, iv

if __name__ == "__main__":
    f = ROOT / "data/chirps_daily.csv"
    rain = pd.read_csv(f, parse_dates=["date"]) if f.exists() and len(sys.argv) < 2 else fetch(sys.argv[1])
    a = pd.read_csv(ROOT / "outputs/areas/areas_all.csv", parse_dates=["date"])
    basins = pd.read_csv(ROOT / "outputs/basins/basins.csv").set_index("site")
    sites = list(basins.index)
    fig, axs = plt.subplots(len(sites), 1, figsize=(9, 1.7 * len(sites)), sharex=True)
    allv = []
    for ax, s in zip(axs, sites):
        d, r, iv = intervals(a, rain, s, basins.loc[s, "basin_area_m2"]); allv.append(iv)
        ax2 = ax.twinx()
        ax2.bar(r.index, r.values, width=1, color="tab:blue", alpha=.6); ax2.set_ylim(r.max() * 2.2 if r.max() > 0 else 1, 0)
        ax2.set_ylabel("rain\n(mm/d)", fontsize=7, color="tab:blue"); ax2.tick_params(labelsize=7, colors="tab:blue")
        ax.plot(d.date, d.sm, color="k", lw=1); ax.set_ylim(0, d.sm.max() * 1.6 + 1)
        for _, e in iv[iv.fill].iterrows(): ax.axvspan(pd.Timestamp(e.t0), pd.Timestamp(e.t1), color="orange", alpha=.35, lw=0)
        ax.set_ylabel("area (m²)", fontsize=7); ax.tick_params(labelsize=7)
        ax.set_title(s.replace("_", " #"), fontsize=8, loc="left")
    fig.suptitle("Water area (black), CHIRPS daily rain (blue, hanging), fill events (orange)", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "fig_rain_vs_area.png", dpi=200)
    iv = pd.concat(allv); iv.to_csv(OUT / "rain_fill_events.csv", index=False)
    ev, other = iv[iv.fill], iv[~iv.fill]
    print(f"{len(ev)} fill events at {ev.site.nunique()} dams; rain over the event interval (+{LAG} d before):")
    print(ev[["site", "t0", "t1", "days", "d_area", "rain_mm", "rain_max_day"]].round(0).to_string(index=False))
    print(f"\nevents with >= 10 mm: {(ev.rain_mm >= 10).mean():.0%};  other intervals with >= 10 mm: {(other.rain_mm >= 10).mean():.0%}")
    print(f"median rain per day of interval: events {np.median(ev.rain_mm / (ev.days + LAG)):.2f} mm/d, "
          f"other {np.median(other.rain_mm / (other.days + LAG)):.2f} mm/d")
    print(f"share of all rain falling in event intervals: {ev.rain_mm.sum() / iv.rain_mm.sum():.0%} "
          f"(event intervals are {ev.days.sum() / iv.days.sum():.0%} of the days)")
