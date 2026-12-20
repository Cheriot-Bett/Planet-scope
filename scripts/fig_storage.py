"""Figure + summary: stored volume time series for the 7 Pharo hafirs (probability-blend area -> volume)
and water area at Qolujeed #4 and Dam #9 (no design geometry). Illinta uses the field-calibrated
curve V = 2.582e-4 A^2.08 (fitted on Jan-Jun 2023 field pairs, before the imagery); others use design geometry.
Volumes are capped at design capacity (the Illinta curve was fitted on areas up to 5,480 m2).
Shaded band: +/- area uncertainty propagated to volume. Points: single scenes; line: 3-scene running median.
Grey bars hanging from the top: CHIRPS daily rainfall at the basin (data/chirps_daily.csv, from scripts/rain_vs_fill.py)."""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 9.5})
ROOT = Path(__file__).resolve().parents[1]
v = pd.read_csv(ROOT / "outputs/volumes/volumes_all.csv", parse_dates=["date"]).sort_values("date")
a = pd.read_csv(ROOT / "outputs/areas/areas_all.csv", parse_dates=["date"]).sort_values("date")
k, b = 2.582e-4, 2.08
il = v.site == "Illinta"
for c, ac in [("volume_m3", "area_main_m2")]:
    v.loc[il, "volume_m3"] = k * v.loc[il, "area_main_m2"] ** b
    v.loc[il, "volume_lo_m3"] = k * (v.loc[il, "area_main_m2"] - v.loc[il, "sigma_area_m2"]).clip(lower=0) ** b
    v.loc[il, "volume_hi_m3"] = k * (v.loc[il, "area_main_m2"] + v.loc[il, "sigma_area_m2"]) ** b
for c in ["volume_m3", "volume_lo_m3", "volume_hi_m3"]:          # physical bound: 0 .. design capacity
    v[c] = v[c].clip(lower=0, upper=v.capacity_m3)
v.to_csv(ROOT / "outputs/volumes/volumes_all.csv", index=False)
rain = pd.read_csv(ROOT / "data/chirps_daily.csv", parse_dates=["date"])
RMAX = 40   # mm/d at the top of every rain axis (same scale in all panels; larger days are clipped)
def add_rain(ax, site, right_label):
    r = rain[rain.site == site]
    rx = ax.twinx(); rx.bar(r.date, r.rain_mm.clip(upper=RMAX), width=1.5, color="0.35", alpha=.55, lw=0)
    rx.set_ylim(RMAX * 2.6, 0); rx.set_yticks([0, 20, 40]); rx.tick_params(labelsize=7.5, colors="0.35")
    if right_label: rx.set_ylabel("rain (mm/d)", fontsize=8.5, color="0.35")
    ymax = ax.get_ylim()[1]; ticks = [v for v in ax.get_yticks() if 0 <= v <= ymax]; ax.set_ylim(0, ymax * 1.55); ax.set_yticks(ticks)          # headroom so rain and storage do not overlap
f = pd.read_csv(ROOT / "data/illinta_field.csv", parse_dates=["date"]).iloc[1:]
sites = ["Illinta", "Ijaara", "Wado-makahil", "Shansha-cade", "Biyo-fadhiisiga", "Higlada", "Taalo-Buur"]
fig, axs = plt.subplots(5, 2, figsize=(7.5, 10.5), sharex=True); axs = axs.ravel(); rows = []
for ax, s in zip(axs, sites):
    d = v[v.site == s]; cap = d.capacity_m3.iloc[0]
    ax.fill_between(d.date, d.volume_lo_m3 / 1e3, d.volume_hi_m3 / 1e3, color="tab:blue", alpha=.15, lw=0)
    ax.plot(d.date, d.volume_m3 / 1e3, ".", ms=3, color="tab:blue", alpha=.6)
    ax.plot(d.date, d.volume_m3.rolling(3, center=True, min_periods=1).median() / 1e3, "-", color="tab:blue", lw=1.3)
    ax.axhline(cap / 1e3, color="k", ls=":", lw=1)
    if s == "Illinta":
        ff = f.sort_values("date").reset_index(drop=True); ff.loc[ff.date.diff().dt.days > 20, "volume_m3"] = np.nan   # no line across gaps
        ax.plot(ff.date, ff.volume_m3 / 1e3, "k-", lw=1.5, label="field record"); ax.plot(f.date.iloc[-1:], f.volume_m3.iloc[-1:] / 1e3, "ks", ms=3)
    ax.set_title(s, fontsize=10.5, pad=3); ax.set_ylabel("volume (10³ m³)"); ax.grid(alpha=.3); ax.set_ylim(0, cap / 1e3 * 1.05); add_rain(ax, s, sites.index(s) % 2 == 1)
    sm = d.set_index("date").volume_m3.rolling(3, center=True, min_periods=1).median()
    rows.append(dict(site=s, scenes=len(d), first=d.date.min().date(), capacity_m3=round(cap), median_m3=round(d.volume_m3.median()),
                     p90_m3=round(d.volume_m3.quantile(.9)), max_smoothed_m3=round(sm.max()), date_max=sm.idxmax().date(),
                     frac_dates_dry=round((d.volume_m3 < 0.05 * cap).mean(), 2), median_fill_pct=round(100 * d.volume_m3.median() / cap)))
for ax, s in zip(axs[7:9], ["Qolujeed_4", "Dam_9"]):
    d = a[a.site == s]
    ax.plot(d.date, d.area_main_m2, ".", ms=3, color="tab:green", alpha=.6)
    ax.plot(d.date, d.area_main_m2.rolling(3, center=True, min_periods=1).median(), "-", color="tab:green", lw=1.3)
    ax.set_title(f"{s.replace('_', ' #')} (area only)", fontsize=10.5, pad=3); ax.set_ylabel("area (m²)"); ax.grid(alpha=.3); ax.set_ylim(0, d.area_main_m2.max() * 1.05); add_rain(ax, s, s == "Qolujeed_4")
axs[9].axis("off")
axs[7].tick_params(axis="x", labelbottom=True)   # dates under the right column too
from matplotlib.lines import Line2D; from matplotlib.patches import Patch
key = [Line2D([], [], ls="", marker=".", ms=8, color="tab:blue", alpha=.6, label="one PlanetScope image"),
       Line2D([], [], color="tab:blue", lw=1.5, label="volume, 3-image running median"),
       Patch(color="tab:blue", alpha=.15, label="± area error (uncertainty)"),
       Line2D([], [], color="k", ls=":", lw=1, label="design capacity (full)"),
       Line2D([], [], color="tab:green", lw=1.5, marker=".", ms=6, label="water area (no design drawings)"),
       Line2D([], [], color="k", lw=1.5, label="field record (Illinta)"),
       Patch(color="0.35", alpha=.55, label="daily rain, CHIRPS (right axis)")]
fig.legend(handles=key, loc="upper center", ncol=2, fontsize=8.5, handlelength=1.6, columnspacing=1.2, frameon=True, bbox_to_anchor=(0.5, 1.0))
import matplotlib.dates as mdates
for ax in axs[:9]:
    ax.xaxis.set_major_locator(mdates.YearLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=7)); ax.grid(alpha=.3, which="both")
fig.tight_layout(rect=(0, 0, 1, 0.92), h_pad=0.6, w_pad=0.4); fig.savefig(ROOT / "outputs/figures/fig_storage_timeseries.png", dpi=300)
summ = pd.DataFrame(rows); summ.to_csv(ROOT / "outputs/volumes/storage_summary.csv", index=False); print(summ.to_string(index=False))
