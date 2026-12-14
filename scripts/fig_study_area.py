"""Figure 1: study area. Somaliland with the 1,024 inventory dams (grey), the seven Pharo hafirs (blue circles), the two
SWOT dams (green triangles) and the three field-measured dams (orange squares); inset: Horn of Africa.
Boundaries: Natural Earth 1:10m Admin 0 (public domain), data/basemap/ne_admin0. Dam coordinates: Pharo inventory and
planet_aoi/*.geojson. Output: outputs/figures/fig1_study_area.png"""
import json
from pathlib import Path
import pandas as pd, geopandas as gpd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.patheffects as pe
ROOT = Path(__file__).resolve().parents[1]
ne = gpd.read_file(ROOT / "data/basemap/ne_admin0/ne_10m_admin_0_countries.shp")
inv = pd.read_csv(ROOT / "data/inventory_dams.csv")
def pt(name):
    q = json.load(open(ROOT / f"planet_aoi/{name}.geojson"))["features"][0]["properties"]; return q["lon"], q["lat"]
PHARO = ["Illinta", "Ijaara", "Wado-makahil", "Shansha-cade", "Biyo-fadhiisiga", "Higlada", "Taalo-Buur"]
SWOT = ["Qolujeed_4", "Dam_9"]; MEAS = {"Boodhley": "Boodhley", "Sabowanaag": "Sabowanaag 2", "Bali_Case": "Bali Case"}
LBL = {"Illinta": (0.08, 0.03, "left"), "Ijaara": (0.08, -0.02, "left"), "Wado-makahil": (-0.08, -0.06, "right"),
       "Shansha-cade": (0.08, 0.06, "left"), "Taalo-Buur": (0.08, -0.08, "left"), "Biyo-fadhiisiga": (0.0, -0.11, "center"),
       "Higlada": (0.08, -0.06, "left"), "Boodhley": (0.08, 0.04, "left"), "Sabowanaag": (0.08, 0.05, "left"),
       "Bali_Case": (0.0, -0.17, "center")}
CITIES = {"Hargeisa": (44.065, 9.56), "Burco": (45.534, 9.522), "Berbera": (45.014, 10.439), "Borama": (43.183, 9.936),
          "Erigavo": (47.368, 10.617), "Las Anod": (47.356, 8.477)}
INK, BLUE, GREEN, ORANGE = "#333333", "#2a6fb0", "#1a9e77", "#d95f02"
plt.rcParams.update({"font.size": 9})
HALO = [pe.withStroke(linewidth=2.5, foreground="white")]
fig, ax = plt.subplots(figsize=(10, 6.2))
ne.plot(ax=ax, color="#f2f0eb", edgecolor="#b5b0a8", lw=0.6)
ne[ne.ADMIN == "Somaliland"].plot(ax=ax, color="#e8e3d8", edgecolor="#6f6a62", lw=1.0)
ax.set_facecolor("#dbe7f0")
ax.scatter(inv.Longitude, inv.Latitude, s=3, color="#8c8c8c", alpha=.6, lw=0, label=f"Inventory dams (n = {len(inv):,})", zorder=3)
for c, (x, y) in CITIES.items():
    ax.plot(x, y, "s", ms=3, color=INK, zorder=4); ax.annotate(c, (x, y), xytext=(4, -9), textcoords="offset points", fontsize=7.5, color=INK, style="italic")
for i, s in enumerate(PHARO):
    x, y = pt(s); ax.plot(x, y, "o", ms=7, mfc=BLUE, mec="white", mew=1, zorder=6, label="Pharo hafirs (design geometry)" if i == 0 else None)
    dx, dy, ha = LBL[s]; ax.text(x + dx, y + dy, s, fontsize=8, ha=ha, va="center", color=INK, zorder=7, path_effects=HALO)
for i, s in enumerate(SWOT):
    x, y = pt(s); ax.plot(x, y, "^", ms=8, mfc=GREEN, mec="white", mew=1, zorder=6, label="Inventory dams in the SWOT swath" if i == 0 else None)
x, y = pt("Qolujeed_4"); ax.text(x + 0.08, y + 0.09, "Qolujeed #4, Dam #9", fontsize=8, color=INK, zorder=7, path_effects=HALO)
for i, (s, n) in enumerate(MEAS.items()):
    x, y = pt(s); ax.plot(x, y, "s", ms=7, mfc=ORANGE, mec="white", mew=1, zorder=6, label="Field-measured dams (ICESat-2 crossings)" if i == 0 else None)
    dx, dy, ha = LBL[s]; ax.text(x + dx, y + dy, n, fontsize=8, ha=ha, va="center", color=INK, zorder=7, path_effects=HALO)
ax.set_xlim(42.55, 49.2); ax.set_ylim(7.9, 11.6); ax.set_aspect("equal")
ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)")
ax.text(46.2, 11.25, "Gulf of Aden", fontsize=9, color="#4a6a85", style="italic")
ax.text(44.3, 8.2, "ETHIOPIA", fontsize=8, color="#8a857c"); ax.text(42.6, 11.35, "DJIBOUTI", fontsize=8, color="#8a857c")
ax.text(48.55, 8.6, "SOMALIA", fontsize=8, color="#8a857c")
ax.plot([48.2, 48.2 + 100 / 109.5], [8.1, 8.1], "-", color=INK, lw=2); ax.text(48.2 + 50 / 109.5, 8.17, "100 km", ha="center", fontsize=7.5)
ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.93), fontsize=8, frameon=True, framealpha=.95, edgecolor="none", markerscale=1)
ins = ax.inset_axes([0.005, 0.005, 0.17, 0.27])
ne.plot(ax=ins, color="#f2f0eb", edgecolor="#b5b0a8", lw=.3); ne[ne.ADMIN == "Somaliland"].plot(ax=ins, color=ORANGE, alpha=.5, edgecolor="none")
ins.plot([42.55, 49.2, 49.2, 42.55, 42.55], [7.9, 7.9, 11.6, 11.6, 7.9], color=INK, lw=.8)
ins.set_xlim(32, 52); ins.set_ylim(-2, 16); ins.set_xticks([]); ins.set_yticks([]); ins.set_facecolor("#dbe7f0")
ins.text(39, 9, "Horn of\nAfrica", fontsize=7, ha="center", color="#6f6a62")
for a in (ax,): a.spines[["top", "right"]].set_visible(True)
out = ROOT / "outputs/figures/fig1_study_area.png"; fig.savefig(out, dpi=200, bbox_inches="tight"); print(out)
