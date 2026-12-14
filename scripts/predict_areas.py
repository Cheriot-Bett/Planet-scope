"""Hafir water-area time series from every PlanetScope scene.

For each site, the fine-tuned RiverScope model of the fold that HELD OUT that site
(checkpoints/hafir_fold<X>_reviewed.pt, threshold 0.3) is applied to every co-registered scene.
Water area = predicted water pixels inside the basin footprint x 9 m^2. Scenes need UDM2 clear
>= 0.9 inside the basin; Biyo/Higlada/Taalo-Buur only after completion.
MAIN METHOD (area_main_m2, from Dec 2026): score ST = max(S, clip(0.5 - NDVI/0.2, 0, 1)), i.e. the blend S
plus water wherever red > NIR (sediment-laden water, scripts/test_red_nir.py), converted to ONE water level per
scene by the level fit (scripts/levelfit.py): pixels ranked by distance from the reservoir rim (Pharo dams) or by
wet frequency (Qolujeed_4, Dam_9: shape unknown). Reservoir = basin minus the silt-trap inlet neck
(opening r = 12 px) for the six rectangular Pharo designs.
Previous main method (area_blend_m2): pixel probability blend, water where 0.5*p_finetuned + 0.5*clip(relNDWI/0.3, 0, 1) > 0.5
(3x3 median, holes filled, inside basin); chosen on the Illinta field record (scripts/hybrid_test.py).
Also reported per scene: off-the-shelf RiverScope area, relative-NDWI area (rel > 0.15) and
calibrated-rule area (rel > 0.15 and NDWI > -0.30), and the basin-median NDWI.
Run: python scripts/predict_areas.py   -> outputs/areas/areas_all.csv
"""
import glob, os, sys
from pathlib import Path
import numpy as np, pandas as pd, rasterio, torch
import torch.nn.functional as F
import torchvision.transforms as T
from scipy import ndimage
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent)); from hafirlib import load_aligned
from levelfit import level_fit
RS = Path(__import__("os").environ.get("RIVERSCOPE_DIR", ROOT.parent / "riverscope-models")); sys.path.insert(0, str(RS))
from models.get_model import get_model  # noqa: E402

FOLD_OF = {s: f for f, ss in {"A": ["Illinta", "Shansha-cade", "Dam_9"], "B": ["Qolujeed_4", "Ijaara", "Taalo-Buur"],
                               "C": ["Wado-makahil", "Biyo-fadhiisiga", "Higlada"]}.items() for s in ss}
RECT = {"Ijaara", "Wado-makahil", "Shansha-cade", "Biyo-fadhiisiga", "Higlada", "Taalo-Buur"}
START = {"Biyo-fadhiisiga": "20250115", "Higlada": "20250715", "Taalo-Buur": "20250815"}
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
ck = torch.load(RS / "checkpoints/fpn_rn50_imagenet.pth.tar", map_location="cpu", weights_only=False)


def model_from(state):
    m = get_model(ck["opt"], tasks_outputs={"water_mask": 1}, num_inp_feats=4, pretrained=False)
    m.load_state_dict(state); return m.to(dev).eval()


base = model_from({k.split("module.")[-1]: v for k, v in ck["state_dict"].items()})
fold_models = {f: model_from(torch.load(ROOT / f"checkpoints/hafir_fold{f}_reviewed.pt", map_location="cpu")["state_dict"])
               for f in "ABC"}


@torch.no_grad()
def prob(m, img):
    x = T.Resize((512, 512), antialias=True)(torch.from_numpy(img))
    if float(x.max() - x.min()) > 0:
        x = x - x.min(); x = x / torch.maximum(x.max(), torch.tensor(1.0))
    p = m(x[None].to(dev))["water_mask"][0, 0].cpu()
    return F.interpolate(p[None, None], size=img.shape[1:], mode="bilinear", align_corners=False)[0, 0].numpy()


rows = []
for s, f in FOLD_OF.items():
    with rasterio.open(ROOT / f"outputs/basins/{s}_basin.tif") as b:
        basin = b.read(1).astype(bool); tr = b.transform
    disc = lambda q: np.hypot(*np.mgrid[-q:q + 1, -q:q + 1]) <= q
    res = basin & ndimage.binary_dilation(ndimage.binary_opening(basin, disc(12)), disc(2)) if s in RECT else basin
    if s in ("Qolujeed_4", "Dam_9"):
        with rasterio.open(ROOT / f"outputs/basins/{s}_wetfreq.tif") as w: rank = np.nan_to_num(w.read(1).astype(float)) + ndimage.distance_transform_edt(res) * 3 / 1e4
    else:
        rank = ndimage.distance_transform_edt(res) * 3
    cy, cx = ndimage.center_of_mass(basin); R, C = np.mgrid[:basin.shape[0], :basin.shape[1]]
    dist = np.hypot(C - cx, R - cy) * 3; ring = (dist > 250) & (dist < 700)
    files = [p for p in sorted(glob.glob(str(ROOT / f"data/planet/{s}/*_AnalyticMS_SR_clip.tif")))
             if os.path.basename(p)[:8] >= START.get(s, "0")]
    n = 0
    for fp in files:
        with rasterio.open(fp) as r:
            if r.transform != tr: continue
        # raw (unaligned) image goes to the model, as in training; masks are shifted to the aligned grid
        with rasterio.open(fp) as r:
            raw = r.read().astype("float32") / 1e4
        im, clear, (dy, dx) = load_aligned(s, fp)
        cf = float(clear[basin].mean())
        if cf < 0.9: continue
        valid = (im > 0).all(0)
        nd = (im[1] - im[3]) / (im[1] + im[3] + 1e-6); rel = nd - np.median(nd[ring & valid])
        al = lambda p: np.roll(p, (-dy, -dx), (0, 1))
        pf, pb = al(prob(fold_models[f], raw)), al(prob(base, raw))
        ndvi = (im[3] - im[2]) / (im[3] + im[2] + 1e-6)
        ST = np.maximum(0.5 * pf + 0.5 * np.clip(rel / 0.3, 0, 1), np.clip(0.5 - ndvi / 0.2, 0, 1))
        rule = lambda t1, t2: ndimage.binary_fill_holes(ndimage.median_filter((rel > t1) & (nd > t2), size=3) & basin)
        rows.append(dict(site=s, scene=os.path.basename(fp).split("_3B_")[0], date=pd.to_datetime(os.path.basename(fp)[:8]),
                         clear_frac=round(cf, 3), area_finetuned_m2=float(((pf > 0.3) & basin).sum() * 9),
                         area_offshelf_m2=float(((pb > 0.3) & basin).sum() * 9),
                         area_relndwi_m2=float(rule(0.15, -9).sum() * 9), area_calrule_m2=float(rule(0.15, -0.30).sum() * 9),
                         area_blend_m2=float(ndimage.binary_fill_holes(ndimage.median_filter(0.5 * pf + 0.5 * np.clip(rel / 0.3, 0, 1) > 0.5, size=3) & basin).sum() * 9),
                         area_blendT_m2=float(ndimage.binary_fill_holes(ndimage.median_filter(ST > 0.5, size=3) & res).sum() * 9),
                         area_main_m2=level_fit(ST, rank, res), reservoir_m2=float(res.sum() * 9),
                         basin_ndwi=float(np.median(nd[basin])), basin_m2=float(basin.sum() * 9), fold=f))
        n += 1
    print(f"{s}: {n} scenes (fold {f} model)", flush=True)
out = ROOT / "outputs/areas"; out.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(out / "areas_all.csv", index=False)
