"""Test the turbid-water rule 'red > NIR' (NDVI < t) on the 56 reviewed labels.
Water in hafirs is often so sediment-laden that NDWI < 0, but it still absorbs NIR more than it
reflects red, so NDVI = (NIR - red)/(NIR + red) < 0; soil, vegetation and empty basins have NDVI > 0.
Rules scored inside the basin (raw label frame), each followed by 3x3 median + hole filling:
  relNDWI        rel > 0.15
  NDVI<t         for t in -0.10, -0.05, 0, +0.05
  relNDWI|NDVI<0 either
  blend          0.5 p_ft + 0.5 clip(rel/0.3,0,1) > 0.5   (current main method; held-out fold model)
  blend|NDVI<t   blend or NDVI < t
Wet labels (water > 0): IoU and absolute area error. Dry labels: false water area.
Caveat: the labels were drafted with relNDWI and then reviewed, so scores favour relNDWI-like masks.
Output: outputs/redNIR/label_scores.csv, summary printed."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent))
from levelfit import *
FOLD_OF = {s: f for f, ss in {"A": ["Illinta", "Shansha-cade", "Dam_9"], "B": ["Qolujeed_4", "Ijaara", "Taalo-Buur"],
                               "C": ["Wado-makahil", "Biyo-fadhiisiga", "Higlada"]}.items() for s in ss}
if __name__ == "__main__":
    M = {f: model_from(torch.load(ROOT / f"checkpoints/hafir_fold{f}_reviewed.pt", map_location="cpu")["state_dict"]) for f in "ABC"}
    lab = pd.read_csv(ROOT / "data/labels_reviewed/labels.csv"); rows = []
    for r in lab.itertuples():
        with rasterio.open(ROOT / f"outputs/basins/{r.site}_basin.tif") as b: basin_al = b.read(1).astype(bool)
        _, _, (dy, dx) = load_aligned(r.site, str(ROOT / r.img))
        basin = np.roll(basin_al, (dy, dx), (0, 1))            # basin in the raw (label) frame
        with rasterio.open(ROOT / r.img) as s: im = s.read().astype("float32") / 1e4
        with rasterio.open(ROOT / r.label) as s: L = s.read(1)
        valid = (im > 0).all(0); nd = (im[1] - im[3]) / (im[1] + im[3] + 1e-6); ndvi = (im[3] - im[2]) / (im[3] + im[2] + 1e-6)
        cy, cx = ndimage.center_of_mass(basin); R, C = np.mgrid[:basin.shape[0], :basin.shape[1]]; dd = np.hypot(C - cx, R - cy) * 3
        rel = nd - np.median(nd[(dd > 250) & (dd < 700) & valid])
        p = prob(M[FOLD_OF[r.site]], im); S = 0.5 * p + 0.5 * np.clip(rel / 0.3, 0, 1)
        clean = lambda w: ndimage.binary_fill_holes(ndimage.median_filter(w, size=3) & basin)
        masks = {"relNDWI": rel > 0.15, "blend": S > 0.5}
        for t in (-0.10, -0.05, 0.0, 0.05): masks[f"NDVI<{t:+.2f}"] = ndvi < t
        masks["relNDWI|NDVI<0"] = (rel > 0.15) | (ndvi < 0)
        for t in (-0.05, 0.0): masks[f"blend|NDVI<{t:+.2f}"] = (S > 0.5) | (ndvi < t)
        truth = (L == 1) & basin; known = (L != 255) & basin
        for k, w in masks.items():
            w = clean(w) & known
            inter, union = (w & truth).sum(), (w | truth).sum()
            rows.append(dict(num=r.num, site=r.site, date=r.date, cat=r.cat, rule=k, true_m2=truth.sum() * 9, pred_m2=w.sum() * 9,
                             iou=inter / union if union else np.nan, false_m2=(w & ~truth & known).sum() * 9, missed_m2=(truth & ~w).sum() * 9,
                             basin_ndvi=float(np.median(ndvi[truth])) if truth.any() else np.nan))
    d = pd.DataFrame(rows); od = ROOT / "outputs/redNIR"; od.mkdir(parents=True, exist_ok=True); d.to_csv(od / "label_scores.csv", index=False)
    wet, dry = d[d.true_m2 > 0], d[d.true_m2 == 0]
    s = pd.DataFrame({"wet IoU": wet.groupby("rule").iou.mean(), "wet missed m2": wet.groupby("rule").missed_m2.mean(),
                      "wet false m2": wet.groupby("rule").false_m2.mean(), "dry false m2": dry.groupby("rule").false_m2.mean(),
                      "dry scenes >1000": dry.groupby("rule").apply(lambda g: (g.false_m2 > 1000).sum())}).round(2)
    print(f"wet labels {wet.num.nunique()}, dry labels {dry.num.nunique()}"); print(s.to_string())
    print("\nmedian NDVI of labelled water per site:"); print(wet[wet.rule == "relNDWI"].groupby("site").basin_ndvi.median().round(2).to_string())
