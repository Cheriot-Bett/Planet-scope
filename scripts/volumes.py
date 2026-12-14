"""Water area -> depth -> volume for the Pharo hafirs (design geometry), with uncertainty.

Geometry (rectangular frustum; bed L x W, full depth D, side run per metre of depth sL, sW):
  water surface at depth h: L(h) = Lb + 2 sL h, W(h) = Wb + 2 sW h
  area A(h) = L(h) W(h)  -> solve the quadratic for h in [0, D]
  volume (exact prismoidal): V = h/6 (L Wb + Lb W + 2 (Lb Wb + L W))
  A below the bed area -> h = 0, V = 0 (puddles on the bed); A above the top area -> h = D.
Rounded corners are ignored (< 0.5 % of volume, see the corrected Pharo monitoring note).
Illinta is treated as a rectangular frustum (85 x 70 top, 66 x 45 bed, 4 m), as in the field sheet.
Area: main method area_main_m2 (blend + red>NIR + level fit), outputs/areas/areas_all.csv.
Uncertainty: area +/- sigma_A, with sigma_A = 830 m2 (Illinta RMSE of the blend) scaled by the
ratio of each basin's mid-depth perimeter to Illinta's; propagated to h and V.
Qolujeed_4 and Dam_9 have no design geometry: their volumes are not computed here.
Outputs: outputs/volumes/volumes_all.csv, outputs/volumes/illinta_volume_validation.csv (+ printed stats).
"""
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]

GEOM = {  # Lb, Wb, Lt, Wt, D
    "Wado-makahil": (108, 68, 132, 92, 6), "Ijaara": (108, 68, 132, 92, 6),
    "Shansha-cade": (116, 96, 136, 116, 5),
    "Taalo-Buur": (100, 65, 120, 85, 5), "Higlada": (100, 65, 120, 85, 5), "Biyo-fadhiisiga": (100, 65, 120, 85, 5),
    "Illinta": (66, 45, 85, 70, 4),
}


def depth(A, g):
    Lb, Wb, Lt, Wt, D = g; sL, sW = (Lt - Lb) / (2 * D), (Wt - Wb) / (2 * D)
    A = np.asarray(A, float)
    a, b, c = 4 * sL * sW, 2 * (sL * Wb + sW * Lb), Lb * Wb - A
    h = (-b + np.sqrt(np.maximum(b * b - 4 * a * c, 0))) / (2 * a)
    return np.clip(np.where(A <= Lb * Wb, 0, h), 0, D)


def volume(h, g):
    Lb, Wb, Lt, Wt, D = g; sL, sW = (Lt - Lb) / (2 * D), (Wt - Wb) / (2 * D)
    L, W = Lb + 2 * sL * h, Wb + 2 * sW * h
    return h / 6 * (L * Wb + Lb * W + 2 * (Lb * Wb + L * W))


def perim_mid(g):
    Lb, Wb, Lt, Wt, D = g; return 2 * ((Lb + Lt) / 2 + (Wb + Wt) / 2)


if __name__ == "__main__":
    for s, g in GEOM.items():   # sanity: full volume vs design capacity
        print(f"{s:16s} full V = {volume(g[4], g):8,.0f} m3   depth(top area) = {depth(g[2]*g[3], g):.2f} m")
    a = pd.read_csv(ROOT / "outputs/areas/areas_all.csv", parse_dates=["date"])
    out = []
    for s, g in GEOM.items():
        d = a[a.site == s].copy()
        sig = 830 * perim_mid(g) / perim_mid(GEOM["Illinta"])
        A = d.area_main_m2.values
        d["sigma_area_m2"] = round(sig)
        d["depth_m"] = depth(A, g); d["depth_lo_m"] = depth(A - sig, g); d["depth_hi_m"] = depth(A + sig, g)
        d["volume_m3"] = volume(d.depth_m, g); d["volume_lo_m3"] = volume(d.depth_lo_m, g); d["volume_hi_m3"] = volume(d.depth_hi_m, g)
        d["capacity_m3"] = volume(g[4], g)
        d["inventory_flat_m3"] = 1.585 * d.area_main_m2           # Pharo inventory formula applied to observed area
        out.append(d)
    v = pd.concat(out); od = ROOT / "outputs/volumes"; od.mkdir(parents=True, exist_ok=True)
    v.to_csv(od / "volumes_all.csv", index=False)

    # Illinta validation against field depth and volume (+/- 1 day)
    f = pd.read_csv(ROOT / "data/illinta_field.csv", parse_dates=["date"]).iloc[1:].groupby("date", as_index=False).mean(numeric_only=True)
    il = v[v.site == "Illinta"].sort_values("date")
    m = pd.merge_asof(il, f[["date", "area_top_m2", "depth_m", "volume_m3"]].rename(columns=lambda c: c if c == "date" else "field_" + c),
                      on="date", direction="nearest", tolerance=pd.Timedelta("1D")).dropna(subset=["field_volume_m3"])
    m["field_depth_from_area"] = depth(m.field_area_top_m2, GEOM["Illinta"])
    m.to_csv(od / "illinta_volume_validation.csv", index=False)
    for c, fc in [("depth_m", "field_depth_m"), ("volume_m3", "field_volume_m3"), ("inventory_flat_m3", "field_volume_m3")]:
        e = m[c] - m[fc]
        print(f"Illinta {c:18s} n={len(m)}  bias {e.mean():+8.2f}  RMSE {np.sqrt((e**2).mean()):8.2f}  "
              f"r {np.corrcoef(m[c], m[fc])[0,1]:.2f}  mean field {m[fc].mean():,.2f}  MAPE {100*np.mean(abs(e)/m[fc]):.0f}%")
    e = m.field_depth_from_area - m.field_depth_m
    print(f"check: geometry applied to FIELD area vs field depth: bias {e.mean():+.2f} m, RMSE {np.sqrt((e**2).mean()):.2f} m")
    inside = ((m.field_volume_m3 >= m.volume_lo_m3) & (m.field_volume_m3 <= m.volume_hi_m3)).mean()
    print(f"field volume inside the +/- band: {inside:.0%}")
