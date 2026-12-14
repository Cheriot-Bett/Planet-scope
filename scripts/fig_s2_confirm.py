"""Figure: PlanetScope water area (main method, % of reservoir) with independent Sentinel-2 SWIR evidence.
Filled marker: at least one 20 m pixel inside the reservoir with SWIR1 (B11) < 0.08 = open water confirmed.
Open marker: no such pixel (dry, OR water hidden by glint/turbidity; Jun-Sep shaded, when Sentinel-2 saw
Illinta's field-confirmed water on only 9 % of dates). Input: outputs/sentinel2/swir_pixels_all.csv."""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
t = pd.read_csv(ROOT / "outputs/sentinel2/swir_pixels_all.csv", parse_dates=["date"])
pl = pd.read_csv(ROOT / "outputs/areas/areas_all.csv", parse_dates=["date"])
order = ["Illinta", "Ijaara", "Wado-makahil", "Biyo-fadhiisiga", "Higlada", "Taalo-Buur", "Shansha-cade"]
fig, ax = plt.subplots(len(order), 1, figsize=(11, 13), sharex=True)
x0, x1 = pd.Timestamp("2023-06-15"), pd.Timestamp("2026-12-10")
for a, S in zip(ax, order):
    r = t[t.site == S]; res = r.reservoir_m2.iloc[0]
    p = pl[pl.site == S].sort_values("date")
    for y in range(2023, 2027): a.axvspan(pd.Timestamp(f"{y}-06-01"), pd.Timestamp(f"{y}-09-30"), color="0.92", lw=0)
    a.plot(p.date, 100 * p.area_main_m2 / res, "-", color="#2a6fb0", lw=1, label="PlanetScope water area")
    w, d = r[r.sw1_min < 0.08], r[r.sw1_min >= 0.08]
    a.plot(d.date, np.full(len(d), 108), "o", mfc="none", mec="0.45", ms=3.5, mew=.8, label="Sentinel-2: no open-water pixel")
    a.plot(w.date, np.full(len(w), 108), "o", color="#1b3f6b", ms=3.5, label="Sentinel-2: open water confirmed")
    a.set_ylim(-5, 118); a.set_yticks([0, 50, 100]); a.set_ylabel("%", fontsize=9)
    a.text(0.005, 0.80, S, transform=a.transAxes, fontsize=10, fontweight="bold", va="top")
    a.spines[["top", "right"]].set_visible(False); a.set_xlim(x0, x1)
ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.55), ncol=3, frameon=False, fontsize=9)
fig.text(0.01, 0.5, "Water area, % of reservoir outline", rotation=90, va="center", fontsize=10)
fig.tight_layout(rect=(0.025, 0, 1, 0.985)); out = ROOT / "outputs/figures/fig_s2_confirm.png"; fig.savefig(out, dpi=170); print(out)
