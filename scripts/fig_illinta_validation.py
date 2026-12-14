"""Figure: Illinta validation, Jul 2023 - Jun 2024. (a) water-surface area: field record vs the final method and its
components; (b) stored volume: field record vs final method through the design geometry (band: +/- area error)
and through the area-volume curve fitted to the 2023 field record."""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.dates as mdates
ROOT = Path(__file__).resolve().parents[1]
import sys; sys.path.insert(0, str(ROOT / "scripts")); from volumes import depth, volume, GEOM
def gapbreak(d, col, days=20):
    """Insert NaN rows where readings are more than `days` apart, so the field line is not drawn across gaps."""
    d = d.sort_values("date").reset_index(drop=True); gap = d.date.diff().dt.days > days
    br = d.loc[gap, ["date"]].copy(); br["date"] -= pd.Timedelta(days=1); br[col] = np.nan
    return pd.concat([d, br]).sort_values("date")
a = pd.read_csv(ROOT / "outputs/areas/areas_all.csv", parse_dates=["date"]); a = a[a.site == "Illinta"]
f = pd.read_csv(ROOT / "data/illinta_field.csv", parse_dates=["date"]).iloc[1:].groupby("date", as_index=False).mean(numeric_only=True)
v = pd.read_csv(ROOT / "outputs/volumes/volumes_all.csv", parse_dates=["date"]); v = v[v.site == "Illinta"]
t0, t1 = pd.Timestamp("2023-06-20"), pd.Timestamp("2024-07-01")
a = a[(a.date >= t0) & (a.date <= t1)]; v = v[(v.date >= t0) & (v.date <= t1)]; f = f[(f.date >= t0) & (f.date <= t1)]
fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
fa = gapbreak(f, "area_top_m2"); ax[0].plot(fa.date, fa.area_top_m2, "k-", lw=2, label="field record")
ax[0].plot(f.date.iloc[-1:], f.area_top_m2.iloc[-1:], "ks", ms=5)
for c, col, ms, lab in [("area_offshelf_m2", "#bbbbbb", 3, "RiverScope off the shelf"), ("area_finetuned_m2", "#e8a0a0", 3, "fine-tuned RiverScope"),
                        ("area_relndwi_m2", "#9ec3e6", 3, "relative NDWI"), ("area_main_m2", "#1f4e9c", 5, "final method")]:
    ax[0].plot(a.date, a[c], "o", ms=ms, color=col, label=lab, zorder=3 if c == "area_main_m2" else 2)
ax[0].set_ylabel("Water surface area (m²)"); ax[0].legend(frameon=False, ncol=3, fontsize=9, loc="lower left")
ax[0].text(0.01, 0.97, "(a)", transform=ax[0].transAxes, va="top", fontweight="bold")
fv = gapbreak(f, "volume_m3"); ax[1].plot(fv.date, fv.volume_m3, "k-", lw=2, label="field record")
ax[1].plot(f.date.iloc[-1:], f.volume_m3.iloc[-1:], "ks", ms=5)
g = GEOM["Illinta"]; A = v.area_main_m2.values; sg = v.sigma_area_m2.values   # design geometry, recomputed here
v["volume_m3"] = volume(depth(A, g), g); v["volume_lo_m3"] = volume(depth(A - sg, g), g); v["volume_hi_m3"] = volume(depth(A + sg, g), g)
v["volume_curve_m3"] = (2.582e-4 * v.area_main_m2 ** 2.08).clip(upper=v.capacity_m3)   # curve fitted to Jan-Jun 2023 field pairs (fig_storage.py)
ax[1].fill_between(v.date, v.volume_lo_m3, v.volume_hi_m3, color="#1f4e9c", alpha=.15, lw=0)
ax[1].plot(v.date, v.volume_m3, "o-", ms=4, lw=.8, color="#1f4e9c", label="final method, design geometry (band: ± area error)")
if True:
    ax[1].plot(v.date, v.volume_curve_m3, "s", ms=3.5, color="tab:orange", label="final method, fitted area–volume curve")
ax[1].axhline(v.capacity_m3.iloc[0], ls=":", color="0.4", lw=1); ax[1].text(t1, v.capacity_m3.iloc[0], "design capacity ", va="bottom", ha="right", fontsize=8, color="0.3")
ax[1].set_ylabel("Stored volume (m³)"); ax[1].legend(frameon=False, fontsize=9, loc="lower left")
ax[1].text(0.01, 0.97, "(b)", transform=ax[1].transAxes, va="top", fontweight="bold")
for x in ax: x.grid(alpha=.3); x.spines[["top", "right"]].set_visible(False)
ax[1].set_xlim(t0, t1); ax[1].xaxis.set_major_locator(mdates.MonthLocator(interval=2)); ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
fig.tight_layout(); fig.savefig(ROOT / "outputs/figures/fig_illinta_validation.png", dpi=200)
