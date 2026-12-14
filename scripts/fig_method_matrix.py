"""Figure 10: every area-source x depth-source pairing at the three field-measured hafirs, on the dates the sources coincide.
(a) Boodhley 28 Apr 2020, the one date with water, ICESat-2, PlanetScope and Sentinel-2. (b) The two dry ICESat-2 crossings: the water area a
level at the ICESat-2 surface would cover, against same-day PlanetScope water and the bed. (c-e) November 2024 field visit.
Ranges: PlanetScope +/- half a 3 m pixel on each shore (and the spread of November scenes); Sentinel-2 sub-pixel to whole-pixel area;
ICESat-2 floor offset 0-0.6 m from the dry crossings. Also writes outputs/measured/method_matrix.csv (table values)."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
G = {"Boodhley": dict(Lb=84, Wb=29, Lt=100, Wt=45, D=4.0), "Sabowanaag": dict(Lb=78, Wb=78, Lt=88, Wt=88, D=3.0),
     "Bali_Case": dict(Lb=88, Wb=88, Lt=100, Wt=100, D=3.0)}
for g in G.values(): g["s"] = (g["Lt"] - g["Lb"]) / (2 * g["D"]); g["Ab"] = g["Lb"] * g["Wb"]
def h_area(g, A):
    if A <= g["Ab"]: return 0.0
    s = g["s"]; a, b, c = 4 * s * s, 2 * s * (g["Lb"] + g["Wb"]), g["Ab"] - A
    return min((-b + np.sqrt(b * b - 4 * a * c)) / (2 * a), g["D"])
def dims(g, h): return g["Lb"] + 2 * g["s"] * h, g["Wb"] + 2 * g["s"] * h
def area_h(g, h): L, W = dims(g, h); return L * W
def vol(g, h):
    L, W = dims(g, h); return h / 6 * (g["Lb"] * g["Wb"] + L * W + (g["Lb"] + L) * (g["Wb"] + W))
def vA(g, A): return vol(g, h_area(g, A))
def hyb(g, A, h): return h / 3 * (g["Ab"] + A + np.sqrt(g["Ab"] * A)) if A > g["Ab"] else np.nan
def band(g, A):   # +/- half a pixel (1.5 m) on every shore
    h = h_area(g, A)
    L, W = (dims(g, h) if h > 0 else (np.sqrt(A * g["Lb"] / g["Wb"]), np.sqrt(A * g["Wb"] / g["Lb"])))
    return max((L - 3) * (W - 3), 0), (L + 3) * (W + 3)
P = pd.read_csv(ROOT / "outputs/measured/areas.csv", parse_dates=["date"]); S = pd.read_csv(ROOT / "outputs/measured/s2_areas.csv", parse_dates=["date"])
def p_at(site, d):
    q = P[P.site == site].set_index("date").area_m2; return float(np.interp(pd.Timestamp(d).value, q.index.astype("int64"), q.values))
R = {}   # event -> pairing -> (lo, mid, hi) volume m3 ; plus depth
def rng(f, xs): v = [f(x) for x in xs]; return (np.nanmin(v), np.nanmax(v))
# (a) Boodhley 28 Apr 2020
g = G["Boodhley"]; AP = p_at("Boodhley", "2020-04-28"); s22 = S[(S.site == "Boodhley") & (S.date == "2020-04-22")].iloc[0]
AS = (s22.area_subpx_m2, s22.area_px_m2); Pb = band(g, AP); hI = 4.0 - (1117.18 - 1115.29); HI = (hI - 0.6, hI)
R["a"] = {"PlanetScope + geometry": (*rng(lambda A: vA(g, A), Pb), vA(g, AP)), "Sentinel-2 + geometry": (*rng(lambda A: vA(g, A), AS), None),
          "PlanetScope + inventory rule": (1.585 * Pb[0], 1.585 * Pb[1], 1.585 * AP), "Sentinel-2 + inventory rule": (1.585 * AS[0], 1.585 * AS[1], None),
          "ICESat-2 + geometry": (vol(g, HI[0]), vol(g, HI[1]), None),
          "PlanetScope area + ICESat-2 depth": (hyb(g, AP, HI[0]), hyb(g, AP, HI[1]), None),
          "Sentinel-2 area + ICESat-2 depth": (min(hyb(g, a, h) for a in AS for h in HI), max(hyb(g, a, h) for a in AS for h in HI), None)}
DEP = {"P": h_area(g, AP), "Pband": [h_area(g, a) for a in Pb], "S": [h_area(g, a) for a in AS], "I": HI, "AP": AP, "AS": AS, "AI": [area_h(g, h) for h in HI]}
# (b) dry crossings: area a water level at the ICESat-2 surface would cover
DRY = []
for site, lab, below, d in [("Sabowanaag", "Sabowanaag 2\n16 Jul 2026", (2.48, 3.0), "2026-07-16"), ("Bali_Case", "Bali Case\n4 Nov 2020", (2.4, 2.4), "2020-11-04")]:
    g = G[site]; DRY.append(dict(lab=lab, bed=g["Ab"], if_water=[area_h(g, g["D"] - b) for b in below], planet=p_at(site, d), off=[g["D"] - b for b in below]))
# (c-e) November 2024
FIELD = {"Boodhley": 0.0, "Sabowanaag": 8960.0, "Bali_Case": 3881.0}
NOV = {}
for site in ["Boodhley", "Sabowanaag", "Bali_Case"]:
    g = G[site]; pp = P[(P.site == site) & (P.date.dt.strftime("%Y-%m") == "2024-11")].area_m2.values
    ss = S[(S.site == site) & (S.date.dt.strftime("%Y-%m") == "2024-11")]
    # Sabowanaag 2: 5 m of slope per side (< 2 pixels), so mapped water within 1-2 pixels of the bed edge fits any depth; volume not determined

    Pall = [b for a in pp for b in band(g, a)]; Sall = list(ss.area_subpx_m2) + list(ss.area_px_m2)
    NOV[site] = {"PlanetScope + geometry": (*rng(lambda A: vA(g, A), Pall), None), "Sentinel-2 + geometry": (*rng(lambda A: vA(g, A), Sall), None),
                 "PlanetScope + inventory rule": (1.585 * min(Pall), 1.585 * max(Pall), None), "Sentinel-2 + inventory rule": (1.585 * min(Sall), 1.585 * max(Sall), None),
                 **({"PlanetScope + geometry": "ND", "Sentinel-2 + geometry": "ND"} if site == "Sabowanaag" else {}),
                 "_areas": (min(pp), max(pp), min(ss.area_subpx_m2), max(ss.area_px_m2), ss.swir1_min.min(), ss.swir1_max() if False else ss.swir1_min.max())}
ROWS = ["PlanetScope + geometry", "Sentinel-2 + geometry", "PlanetScope + inventory rule", "Sentinel-2 + inventory rule",
        "ICESat-2 + geometry", "PlanetScope area + ICESat-2 depth", "Sentinel-2 area + ICESat-2 depth"]
BLUE, GREEN, ORANGE, INK, MUTED = "#2a6fb0", "#1a9e77", "#d95f02", "#333333", "#8c8c8c"
STY = {"PlanetScope + geometry": (BLUE, "o", True), "Sentinel-2 + geometry": (GREEN, "o", True), "PlanetScope + inventory rule": (BLUE, "s", False),
       "Sentinel-2 + inventory rule": (GREEN, "s", False), "ICESat-2 + geometry": (ORANGE, "o", True),
       "PlanetScope area + ICESat-2 depth": (BLUE, "D", True), "Sentinel-2 area + ICESat-2 depth": (GREEN, "D", True)}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
def interval_panel(ax, data, title, field=None, xmax=None):
    y = np.arange(len(ROWS))[::-1]
    for yi, r in zip(y, ROWS):
        c, m, filled = STY[r]
        if r not in data: ax.text(0.62, yi, "no ICESat-2 crossing", transform=ax.get_yaxis_transform(), va="center", fontsize=7.5, color=MUTED, style="italic"); continue
        if data[r] == "ND":
            ax.barh(yi, vol(G["Sabowanaag"], G["Sabowanaag"]["D"]), height=.42, left=0, color="none", edgecolor=c, hatch="////", lw=1)
            ax.text(0.5, yi + .36, "not determined: 0 to capacity", transform=ax.get_yaxis_transform(), ha="center", va="bottom", fontsize=7, color=c)
            continue
        lo, hi, mid = data[r]
        ax.plot([lo, hi], [yi, yi], color=c, lw=2.2, solid_capstyle="round", alpha=.85 if filled else .55)
        for x in ([mid] if mid is not None else [lo, hi] if hi - lo > 1 else [lo]):
            ax.plot(x, yi, m, ms=6.5, mfc=c if filled else "white", mec=c, mew=1.6, zorder=3)
    if field is not None:
        ax.axvline(field, color=INK, ls="--", lw=1.3); ax.text(field, len(ROWS) - 0.35, f" field {field:,.0f} m³", fontsize=8, color=INK, va="bottom", ha="left" if field < (xmax or 1e9) * .6 else "right")
    ax.set_yticks(y); ax.set_ylim(-0.6, len(ROWS) - 0.1); ax.set_title(title, fontsize=9.5, loc="left", fontweight="bold")
    ax.set_xlabel("Volume (m³)"); ax.grid(axis="x", color="#e5e5e5", lw=.6); ax.set_axisbelow(True)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    if xmax: ax.set_xlim(-0.03 * xmax, xmax); ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(xmax / 4))
fig = plt.figure(figsize=(12, 8.2)); gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=.45, wspace=.25, width_ratios=[1, 1, 1])
axa = fig.add_subplot(gs[0, 0:2]); interval_panel(axa, R["a"], "(a) Boodhley, 28 April 2020: water, ICESat-2, PlanetScope and Sentinel-2", xmax=8000)
axa.set_yticklabels(ROWS); axa.set_ylim(-0.6, len(ROWS) + 0.5)
axa.text(0.99, 0.99, "Depth: PlanetScope %.1f m (%.1f–%.1f), Sentinel-2 %.1f–%.1f m,\nICESat-2 %.1f–%.1f m (floor offset 0–0.6 m)" %
         (DEP["P"], *DEP["Pband"], *DEP["S"], *DEP["I"]), transform=axa.transAxes, ha="right", va="top", fontsize=8, color=INK, bbox=dict(fc="white", ec="none", alpha=.9))
axb = fig.add_subplot(gs[0, 2]); xb = np.arange(len(DRY)); w = .26
for i, d in enumerate(DRY):
    axb.bar(i - w, d["bed"], w, color="#d9d4ca", edgecolor="white", lw=2); axb.bar(i, max(d["if_water"]), w, color=ORANGE, edgecolor="white", lw=2)
    if d["if_water"][0] != d["if_water"][1]: axb.plot([i, i], d["if_water"], color=INK, lw=1)
    axb.bar(i + w, d["planet"], w, color=BLUE, edgecolor="white", lw=2)
    if d["planet"] == 0: axb.text(i + w, 150, "0\n(dry)", ha="center", va="bottom", fontsize=7.5, color=BLUE)
axb.set_xticks(xb); axb.set_xticklabels([d["lab"] for d in DRY], fontsize=8.5); axb.set_ylabel("Area (m²)")
axb.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}")); axb.grid(axis="y", color="#e5e5e5", lw=.6); axb.set_axisbelow(True)
axb.set_title("(b) Dry crossings: floor or water?", fontsize=9.5, loc="left", fontweight="bold")
from matplotlib.patches import Patch
axb.legend([Patch(color="#d9d4ca"), Patch(color=ORANGE), Patch(color=BLUE)], ["measured bed", "if the ICESat-2\nsurface were water", "PlanetScope water,\nsame day"],
           fontsize=7.5, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.0))
axb.set_ylim(0, 11000)
for j, (site, lab, xm) in enumerate([("Boodhley", "(c) Boodhley, Nov 2024", 8000), ("Sabowanaag", "(d) Sabowanaag 2, Nov 2024", 24000), ("Bali_Case", "(e) Bali Case, Nov 2024", 20000)]):
    ax = fig.add_subplot(gs[1, j]); interval_panel(ax, NOV[site], lab, field=FIELD[site], xmax=xm)
    ax.set_yticklabels(ROWS if j == 0 else [])
from matplotlib.lines import Line2D
H = [Line2D([], [], color=BLUE, lw=2.2, marker="o", ms=6), Line2D([], [], color=GREEN, lw=2.2, marker="o", ms=6), Line2D([], [], color=ORANGE, lw=2.2, marker="o", ms=6),
     Line2D([], [], color=MUTED, lw=0, marker="o", ms=6, mfc=MUTED), Line2D([], [], color=MUTED, lw=0, marker="s", ms=6, mfc="white", mew=1.6),
     Line2D([], [], color=MUTED, lw=0, marker="D", ms=6, mfc=MUTED), Line2D([], [], color=INK, ls="--", lw=1.3)]
fig.legend(H, ["PlanetScope area", "Sentinel-2 area", "ICESat-2 level", "geometry", "inventory rule (1.585 × area)", "area + ICESat-2 depth", "field record"],
           loc="lower center", ncol=7, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.01))
out = ROOT / "outputs/figures/fig10_method_matrix.png"; fig.savefig(out, dpi=200, bbox_inches="tight"); print(out)
# print values for the table
pd.set_option("display.width", 200)
print("a:", {k: tuple(round(x) if x is not None and not np.isnan(x) else x for x in v) for k, v in R["a"].items()}); print("DEP", DEP)
print("DRY", DRY)
for s, v in NOV.items(): print(s, {k: (vv if isinstance(vv, str) else tuple(round(x, 2) if x is not None else x for x in vv)) for k, vv in v.items()})
