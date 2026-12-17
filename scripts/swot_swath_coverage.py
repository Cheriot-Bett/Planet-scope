"""SWOT science orbit over Somaliland: where SWOT flies, and where it collects high-resolution (HR) land data.
Inputs (AVISO, data/swot_orbit/dl/): full swaths sph_science_swath (2 x 50 km per pass, nadir gap excluded),
HR acquisition swaths swot_science_hr_Aug2021-v05 and swot_science_hr_Nov2024-v09-seasonal (Dec-Feb).
Each inventory dam is classed: inside an HR swath (PIXC water data exist), inside a swath but outside the HR mask
(low-resolution ocean-mode data only), or in a gap (diamond-shaped gaps between swaths and the 20 km nadir gaps).
Outputs: outputs/swot_orbit/dams_swot_passes.csv, outputs/figures/fig_swot_swaths_somaliland.png"""
from pathlib import Path
import geopandas as gpd, pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from shapely.geometry import box
ROOT = Path(__file__).resolve().parents[1]; D = ROOT / "data/swot_orbit/dl"
W, E, S, N = 42.4, 49.3, 7.8, 11.7
clip = lambda g: g.cx[W - 3:E + 3, S - 3:N + 3].dissolve("ID_PASS").reset_index()[["ID_PASS", "geometry"]]
full = clip(gpd.read_file(D / "sph_science_swath/swot_science_orbit_sept2015-v2_swath.shp"))
hr21 = clip(gpd.read_file(D / "swot_science_hr_Aug2021-v05_shapefile_swath/swot_science_hr_2.0s_4.0s_Aug2021-v5_swath.shp"))
hr24 = clip(gpd.read_file(D / "swot_science_hr_Nov2024-v09-seasonal_swath_shapefile/swot_science_hr_Nov2024-v09-seasonal_swath.shp"))
ne = gpd.read_file(ROOT / "data/basemap/ne_admin0/ne_10m_admin_0_countries.shp"); sl = ne[ne.ADMIN == "Somaliland"]
inv = pd.read_csv(ROOT / "data/inventory_dams.csv")
dams = gpd.GeoDataFrame(inv[["OID", "Dam_Name", "Latitude", "Longitude"]], geometry=gpd.points_from_xy(inv.Longitude, inv.Latitude), crs=4326)


from shapely.geometry import LineString
def nadir_line(mp, lats):
    """Ground track of a pass: midline of the 20 km gap between its left and right swath polygons."""
    parts = list(getattr(mp, "geoms", [mp])); pts = []
    for la in lats:
        xs = []
        for q in parts:
            g = q.intersection(LineString([(-180, la), (180, la)]))
            if not g.is_empty: b = g.bounds; xs.append((b[0], b[2]))
        if len(xs) == 2:
            (a0, a1), (b0, b1) = sorted(xs); pts.append(((a1 + b0) / 2, la))
    return LineString(pts) if len(pts) > 1 else None

def passes(layer):
    j = gpd.sjoin(dams, layer, how="left", predicate="within")
    return dams.OID.map(j.groupby("OID").ID_PASS.apply(lambda s: ";".join(str(int(p)) for p in sorted(s.dropna().unique())))).replace("", np.nan)
dams["swath_passes"] = passes(full); dams["hr_passes_2021"] = passes(hr21); dams["hr_passes_2024"] = passes(hr24)
hr_any = dams.hr_passes_2021.notna() | dams.hr_passes_2024.notna()
dams["class"] = np.where(hr_any, "HR swath", np.where(dams.swath_passes.notna(), "swath, no HR data", "gap"))
dams.drop(columns="geometry").to_csv(ROOT / "outputs/swot_orbit/dams_swot_passes.csv", index=False)

slm = sl.to_crs(32638).union_all()
frac = lambda L: L.to_crs(32638).union_all().intersection(slm).area / slm.area
print("passes with a swath over the map:", sorted(full.ID_PASS.astype(int)))
print(f"Somaliland inside a swath: {frac(full):.1%}; inside HR mask 2021: {frac(hr21):.1%}; 2024 seasonal: {frac(hr24):.1%}")
print(dams["class"].value_counts().to_string()); print(dams[hr_any][["OID", "Dam_Name", "hr_passes_2021", "hr_passes_2024"]].to_string(index=False))
sw_passes = dams[dams["class"] != "gap"].swath_passes.str.split(";").explode().value_counts(); print("dams per pass (full swath):\n" + sw_passes.to_string())

BLUE, HRC, INK = "#4a7fb5", "#d95f02", "#2b2b2b"; HALO = [pe.withStroke(linewidth=2.5, foreground="white")]
fig, ax = plt.subplots(figsize=(11, 6.8)); ax.set_facecolor("#dbe7f0")
ne.plot(ax=ax, color="#f2f0eb", edgecolor="#b5b0a8", lw=.4); sl.plot(ax=ax, color="#e8e3d8", edgecolor="#6f6a62", lw=1.1, zorder=1)
full.plot(ax=ax, color=BLUE, alpha=.13, edgecolor=BLUE, lw=.7, zorder=2)
hr24.plot(ax=ax, color=HRC, alpha=.45, edgecolor=HRC, lw=.6, zorder=3)
lats = np.arange(S - 1, N + 1, 0.05)
lines = [nadir_line(g, lats) for g in full.geometry]
nad = gpd.GeoDataFrame({"ID_PASS": [p for p, l in zip(full.ID_PASS, lines) if l is not None]}, geometry=[l for l in lines if l is not None], crs=4326)
ref = gpd.read_file(D / "swot_science_hr_Aug2021-v05_shapefile_nadir/swot_science_hr_2.0s_4.0s_Aug2021-v5_nadir.shp")
for pnum in (234, 415, 109, 512):   # check the computed ground track against AVISO's nadir file where that file has the pass
    r = ref[ref.ID_PASS == pnum].union_all(); a = nad[nad.ID_PASS == pnum].geometry.iloc[0]; d = []
    for la in np.arange(S, N, 0.25):
        L = LineString([(-180, la), (180, la)]); x1, x2 = r.intersection(L), a.intersection(L)
        if not x1.is_empty and not x2.is_empty: d.append(abs(x1.bounds[0] - x2.bounds[0]) * 111.32 * np.cos(np.radians(la)))
    if d: print(f"pass {pnum}: computed vs AVISO ground track, max offset {max(d):.2f} km over {len(d)} latitudes")
for g in nad.geometry:
    x, y = g.xy; ax.plot(x, y, color="#1f3b57", lw=.7, ls=(0, (5, 3)), zorder=4)
hr21.plot(ax=ax, facecolor="none", edgecolor=HRC, lw=.8, ls=":", zorder=3)
c = {"gap": "#9a9a9a", "swath, no HR data": BLUE, "HR swath": "#c51b1b"}
for k, s, z in [("gap", 4, 4), ("swath, no HR data", 9, 5), ("HR swath", 26, 6)]:
    d = dams[dams["class"] == k]; ax.scatter(d.Longitude, d.Latitude, s=s, color=c[k], lw=.3 if k != "gap" else 0, edgecolor="white", zorder=z)
top, bot = box(W, N - .16, E, N - .02), box(W, S + .02, E, S + .16)
for _, r in full.iterrows():
    for band in (top, bot):
        g = r.geometry.intersection(band)
        if not g.is_empty:
            p = g.centroid; ax.text(p.x, p.y, str(int(r.ID_PASS)), fontsize=8, weight="bold", color=BLUE, ha="center", va="center", zorder=9, path_effects=HALO)
for city, (x, y) in {"Hargeisa": (44.065, 9.56), "Burco": (45.534, 9.522), "Berbera": (45.014, 10.439), "Borama": (43.183, 9.936), "Erigavo": (47.367, 10.617), "Las Anod": (47.356, 8.476)}.items():
    ax.plot(x, y, "s", ms=3.5, color=INK, zorder=7); ax.text(x + .05, y - .1, city, fontsize=8, style="italic", color=INK, zorder=7, path_effects=HALO)
ax.set_xlim(W, E); ax.set_ylim(S, N); ax.set_aspect(1 / np.cos(np.radians(9.7)))
ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)")
n = dams["class"].value_counts()
h = [Patch(fc=BLUE, alpha=.25, ec=BLUE, label="SWOT swath (2 × 50 km either side of the ground track; numbers = pass)"),
     Patch(fc=HRC, alpha=.5, ec=HRC, label="high-resolution (HR) land mode, 2024 mask"),
     Line2D([], [], color="#1f3b57", lw=.8, ls=(0, (5, 3)), label="ground track (centre of the 20 km nadir gap, not imaged)"),
     Line2D([], [], color=HRC, ls=":", label="HR land mode, 2021 mask"),
     Line2D([], [], marker="o", ls="", color=c["HR swath"], ms=6, label=f"dam with HR (PIXC) data ({n.get('HR swath', 0)})"),
     Line2D([], [], marker="o", ls="", color=c["swath, no HR data"], ms=4, label=f"dam in a swath, no HR data ({n.get('swath, no HR data', 0)})"),
     Line2D([], [], marker="o", ls="", color=c["gap"], ms=3, label=f"dam in a gap between swaths ({n.get('gap', 0)})")]
ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=8, frameon=False)
ax.set_title("SWOT science orbit (21-day repeat) over Somaliland: swaths, diamond-shaped gaps and HR coverage", fontsize=10.5)
out = ROOT / "outputs/figures/fig_swot_swaths_somaliland.png"; fig.savefig(out, dpi=200, bbox_inches="tight"); print(out)
