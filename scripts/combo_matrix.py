"""Every area-source x depth-source combination at the three field-measured dams, on the dates when the sources coincide.
Area: PlanetScope final method (P, areas.csv), Sentinel-2 sub-pixel area (S, s2_areas.csv; counted only if SWIR1 min < 0.08 confirms water).
Depth: basin geometry from area (G), ICESat-2 level (I, crossings + figure values), field record (F). Volume: geometry or inventory rule (1.585 x area).
Hybrid P+I / S+I: frustum between the bed and the observed water area with the ICESat-2 depth, V = h/3 (A1 + A2 + sqrt(A1 A2)).
Check I->A / F->A: water area the geometry predicts for the ICESat-2 or field depth, to compare with P and S.
Output: outputs/measured/combo_matrix.csv"""
import sys; from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
G = {"Boodhley": dict(Lb=84, Wb=29, Lt=100, Wt=45, D=4.0), "Sabowanaag": dict(Lb=78, Wb=78, Lt=88, Wt=88, D=3.0),
     "Bali_Case": dict(Lb=88, Wb=88, Lt=100, Wt=100, D=3.0)}
for g in G.values(): g["s"] = (g["Lt"] - g["Lb"]) / (2 * g["D"]); g["Ab"] = g["Lb"] * g["Wb"]
def h_area(g, A):
    if A <= g["Ab"]: return 0.0
    s = g["s"]; a, b, c = 4 * s * s, 2 * s * (g["Lb"] + g["Wb"]), g["Ab"] - A
    return min((-b + np.sqrt(b * b - 4 * a * c)) / (2 * a), g["D"])
def area_h(g, h): return (g["Lb"] + 2 * g["s"] * h) * (g["Wb"] + 2 * g["s"] * h)
def vol(g, h):
    L, W = g["Lb"] + 2 * g["s"] * h, g["Wb"] + 2 * g["s"] * h
    return h / 6 * (g["Lb"] * g["Wb"] + L * W + (g["Lb"] + L) * (g["Wb"] + W))
def h_vol(g, V): return next(h for h in np.arange(0, g["D"] + 1e-9, 0.005) if vol(g, h) >= V)
def hyb(g, A, h): return h / 3 * (g["Ab"] + A + np.sqrt(g["Ab"] * A)) if A > 0 else 0.0
P = pd.read_csv(ROOT / "outputs/measured/areas.csv", parse_dates=["date"]); S = pd.read_csv(ROOT / "outputs/measured/s2_areas.csv", parse_dates=["date"])
def p_at(site, d):
    q = P[P.site == site].set_index("date").area_m2; d = pd.Timestamp(d)
    return float(np.interp(d.value, q.index.astype("int64"), q.values))
def s_at(site, d):
    r = S[(S.site == site) & (S.date == pd.Timestamp(d))].iloc[0]; return r.area_subpx_m2, r.swir1_min
rows = []
def add(event, site, src, A=None, h=None, V=None, note=""):
    rows.append(dict(event=event, site=site, combo=src, area_m2=A, depth_m=h, vol_m3=V, note=note))
def block(event, site, A_P, A_S, h_I=None, h_F=None, V_F=None, pnote="", snote=""):
    g = G[site]
    for lab, A, nt in [("P", A_P, pnote), ("S", A_S, snote)]:
        if A is None: continue
        h = h_area(g, A); add(event, site, f"{lab}+geometry", A, h, vol(g, h), nt + (" (area below bed)" if 0 < A <= g["Ab"] else ""))
        add(event, site, f"{lab}+inventory rule", A, None, 1.585 * A, nt)
        if h_I is not None: add(event, site, f"{lab}+ICESat-2 depth", A, h_I, hyb(g, A, h_I) if A > g["Ab"] else None, "inconsistent: area below bed" if A <= g["Ab"] else nt)
    if h_I is not None: add(event, site, "ICESat-2+geometry", area_h(g, h_I), h_I, vol(g, h_I), "area = what geometry predicts for this depth")
    if h_F is not None or V_F is not None:
        h = h_F if h_F is not None else h_vol(g, V_F); add(event, site, "Field", area_h(g, h) if h > 0 else 0, h, vol(g, h) if V_F is None else V_F, "area = what geometry predicts")
# 1 Boodhley, 28 Apr 2020: ICESat-2 over water (surface 1,115.29 m, ground 1,117.18 m, depth 4 m from ground) ; crest offset sensitivity
hI = 4.0 - (1117.18 - 1115.29)
block("Boodhley 28 Apr 2020 (ICESat-2 over water)", "Boodhley", p_at("Boodhley", "2020-04-28"), s_at("Boodhley", "2020-04-22")[0], h_I=hI,
      pnote="P interpolated 8 Apr-12 May", snote="S on 22 Apr")
block("Boodhley 28 Apr 2020, crest 0.55 m above ground", "Boodhley", p_at("Boodhley", "2020-04-28"), s_at("Boodhley", "2020-04-22")[0], h_I=hI - 0.55)
# 2 Sabowanaag 16 Jul 2026: ICESat-2 flat surface 2.48 m below the rim (design depth 3 m) -> 0.52 m above the design bed
block("Sabowanaag 2 16 Jul 2026 (ICESat-2 over floor)", "Sabowanaag", p_at("Sabowanaag", "2026-07-16"), s_at("Sabowanaag", "2026-07-15")[0], h_I=3.0 - 2.48,
      pnote="P same day", snote="S 15 Jul, SWIR not water")
# 3 Bali Case 4 Nov 2020: ICESat-2 weak beam, floor 2.4 m below ground
block("Bali Case 4 Nov 2020 (ICESat-2 over floor)", "Bali_Case", p_at("Bali_Case", "2020-11-04"), s_at("Bali_Case", "2020-11-03")[0], h_I=3.0 - 2.4,
      pnote="P same day", snote="S 3 Nov, SWIR not water")
# 4 November 2024 field visit (no ICESat-2): ranges over November scenes
for site, VF, hF in [("Boodhley", 0.0, 0.0), ("Sabowanaag", 8960.0, None), ("Bali_Case", 3881.0, None)]:
    pp = P[(P.site == site) & (P.date.dt.strftime("%Y-%m") == "2024-11")].area_m2
    ss = S[(S.site == site) & (S.date.dt.strftime("%Y-%m") == "2024-11")]; print(site, "S2 Nov SWIR", ss.swir1_min.round(3).tolist()); ss = ss.area_subpx_m2
    for tag, f in [("min", np.min), ("max", np.max)]:
        block(f"Nov 2024 visit ({tag} of November scenes)", site, float(f(pp)), float(f(ss)) if len(ss) else None, h_F=hF, V_F=VF)
M = pd.DataFrame(rows); M.to_csv(ROOT / "outputs/measured/combo_matrix.csv", index=False)
pd.set_option("display.width", 250); print(M.round(2).to_string(index=False))
