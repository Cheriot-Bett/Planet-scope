"""Fill events, inflow and drawdown at Qolujeed #4 from PlanetScope water area (final method).
No design drawings exist, and SWOT shows the level changing only ~1 m while area goes from ~2,000 to 17,000 m2,
so the basin is treated as a bowl in which depth rises linearly with area: h = b*A, V = b*A^2/2.
b is fitted to SWOT WSE vs PlanetScope area on overpasses with >= 20 SWOT water pixels (bootstrap 16-84% range).
Upper bracket: the Pharo inventory rule V = 1.585*A. Area-only quantities (m2/day) need no shape assumption.
Fill event: rise of > 3,000 m2 between consecutive clear scenes <= 16 days apart (rises within 10 days merged).
Inflow = dV / dt between the last scene before the rise and the peak; a lower bound on the peak rate, since the
fill may have taken less time than the scene gap. Area uncertainty: 750 m2 (RMSE vs 6 hand-labelled Qolujeed scenes).
Drawdown: linear fit of V against time from the peak to the next fill or to the first dry scene.
Outputs: outputs/qolujeed/events.csv, summary.txt, outputs/figures/fig_qolujeed_events.png"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.dates as mdates
ROOT = Path(__file__).resolve().parents[1]; OD = ROOT / "outputs/qolujeed"; OD.mkdir(exist_ok=True)
SIG_A = 750.0   # RMSE of area_main_m2 vs the 6 hand-labelled Qolujeed scenes (bias -630 m2)
a = pd.read_csv(ROOT / "outputs/areas/areas_all.csv", parse_dates=["date"])
q = a[a.site == "Qolujeed_4"].sort_values("date")[["date", "area_main_m2"]].rename(columns={"area_main_m2": "A"}).reset_index(drop=True)
# bowl slope from SWOT
p = pd.read_csv(ROOT / "outputs/swot/swot_pairs.csv", parse_dates=["date"])
s = p[(p.dam == "Qolujeed_4") & (p.n_water >= 20)].dropna(subset=["area_main_m2"])
x, y = s.area_main_m2.values, s.wse_m.values; rng = np.random.default_rng(0)
B0 = np.polyfit(x, y, 1)[0]
bs = np.array([np.polyfit(x[i], y[i], 1)[0] for i in (rng.integers(0, len(x), len(x)) for _ in range(4000))])
BLO, BHI = np.percentile(bs, [16, 84])
Vb = lambda A, b=B0: b * np.asarray(A, float) ** 2 / 2
Vi = lambda A: 1.585 * np.asarray(A, float)
# events
rise = (q.A.diff() > 3000) & (q.date.diff().dt.days <= 16)
idx = list(q.index[rise]); groups = []
for i in idx:
    if groups and (q.date[i] - q.date[groups[-1][-1]]).days <= 10: groups[-1].append(i)
    else: groups.append([i])
rows = []
for g in groups:
    i0 = g[0] - 1; ipk = q.loc[g[0]:g[-1] + 3].A.idxmax()   # peak within 3 scenes of the last rise
    d0, d1 = q.date[i0], q.date[g[-1]]; A0, A1 = q.A[i0], q.A[g[-1]]; dt = max((d1 - d0).days, 1)   # the rise itself
    nxt = q.index[(q.index > ipk) & (rise | (q.A < 200))]; iend = nxt[0] if len(nxt) else q.index[-1]
    dd = q.loc[ipk:iend]; dd = dd[dd.A > 0] if (dd.A > 0).sum() >= 3 else dd
    days = (dd.date - dd.date.iloc[0]).dt.days.values
    rate = lambda V: -np.polyfit(days, V, 1)[0] if len(dd) >= 3 else np.nan
    rows.append(dict(event=f"{d1:%b %Y}", before=d0.date(), after=d1.date(), gap_days=dt, A_before=A0, A_after=A1, dA=A1 - A0, peak_date=q.date[ipk].date(), A_peak=q.A[ipk],
                     dA_per_day=(A1 - A0) / dt,
                     dV_bowl=float(Vb(A1) - Vb(A0)), dV_bowl_lo=float(Vb(A1, BLO) - Vb(A0, BLO)), dV_bowl_hi=float(Vb(A1, BHI) - Vb(A0, BHI)),
                     dV_inv=float(Vi(A1) - Vi(A0)), dV_sig_bowl=float(np.hypot(B0 * A1 * SIG_A, B0 * A0 * SIG_A)),
                     dV_sig_inv=float(1.585 * SIG_A * np.sqrt(2)),
                     drawdown_until=q.date[iend].date(), drawdown_days=int(days[-1]) if len(days) else 0,
                     loss_A_per_day=rate(dd.A.values), loss_V_bowl_per_day=rate(Vb(dd.A.values)), loss_V_inv_per_day=rate(Vi(dd.A.values)),
                     level_drop_bowl_mm_per_day=1000 * B0 * rate(dd.A.values),
                     level_drop_inv_mm_per_day=1000 * rate(Vi(dd.A.values)) / dd.A.mean()))
ev = pd.DataFrame(rows); ev["inflow_bowl_m3_per_day"] = ev.dV_bowl / ev.gap_days; ev["inflow_inv_m3_per_day"] = ev.dV_inv / ev.gap_days
ev.round(1).to_csv(OD / "events.csv", index=False)
L = [f"Bowl slope from SWOT (n={len(s)} overpasses with >=20 water px): b = {B0*1000:.3f} m per 1000 m2 (16-84%: {BLO*1000:.3f}-{BHI*1000:.3f})",
     f"Implied centre depth at the largest mapped area ({q.A.max():.0f} m2): {B0*q.A.max():.2f} m ({BLO*q.A.max():.2f}-{BHI*q.A.max():.2f}); "
     f"stored volume {Vb(q.A.max()):.0f} m3 ({Vb(q.A.max(), BLO):.0f}-{Vb(q.A.max(), BHI):.0f}); inventory rule {Vi(q.A.max()):.0f} m3", ""]
for r in ev.itertuples():
    L.append(f"{r.event}: {r.before} -> {r.after} ({r.gap_days} d): area {r.A_before:.0f} -> {r.A_after:.0f} m2 (peak {r.A_peak:.0f} on {r.peak_date}) (+{r.dA_per_day:.0f} m2/day); "
             f"dV bowl {r.dV_bowl:.0f} m3 ({r.dV_bowl_lo:.0f}-{r.dV_bowl_hi:.0f}), inventory {r.dV_inv:.0f} m3; inflow >= {r.inflow_bowl_m3_per_day:.0f}-{r.inflow_inv_m3_per_day:.0f} m3/day; "
             f"drawdown {r.drawdown_days} d to {r.drawdown_until}: -{r.loss_A_per_day:.0f} m2/day, -{r.loss_V_bowl_per_day:.0f} to -{r.loss_V_inv_per_day:.0f} m3/day, level -{r.level_drop_bowl_mm_per_day:.0f} mm/day (bowl) vs -{r.level_drop_inv_mm_per_day:.0f} (inventory)")
open(OD / "summary.txt", "w").write("\n".join(L) + "\n"); print("\n".join(L))
# figure
fig, ax = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True, gridspec_kw=dict(height_ratios=[1, 1]))
ax[0].plot(q.date, q.A, ".-", color="#2a6fb0", lw=.8, ms=3); ax[0].set_ylabel("Water area (m²)")
ax[1].fill_between(q.date, Vb(q.A, BLO), Vb(q.A, BHI), color="#2a6fb0", alpha=.25, lw=0)
ax[1].plot(q.date, Vb(q.A), "-", color="#2a6fb0", lw=1, label="bowl fitted to SWOT (band: 16–84%)")
ax[1].plot(q.date, Vi(q.A), "--", color="0.35", lw=1, label="inventory rule, 1.585 × area")
ax[1].set_ylabel("Stored volume (m³)"); ax[1].legend(frameon=False, fontsize=9, loc="upper left")
for r in ev.itertuples():
    for a_ in ax: a_.axvspan(pd.Timestamp(r.before), pd.Timestamp(r.after), color="tab:orange", alpha=.3, lw=0)
    ax[0].annotate(r.event, (pd.Timestamp(r.peak_date), r.A_peak), textcoords="offset points", xytext=(3, 4), fontsize=8)
for a_ in ax: a_.spines[["top", "right"]].set_visible(False); a_.grid(alpha=.3)
ax[1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7])); ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
fig.tight_layout(); fig.savefig(ROOT / "outputs/figures/fig_qolujeed_events.png", dpi=170)
