"""Level fit: turn a per-pixel water score into ONE water level per scene.

Water in a reservoir fills from the bottom up, so at any moment the water is the set of pixels
below some level. Instead of classifying pixels one by one, we rank the reservoir's pixels from
lowest to highest and choose, for each scene, the level whose water body best agrees with the score:
    choose k maximising  sum over {pixels with rank >= k} of (S - 0.5)
where S is the probability-blend score 0.5 p_finetuned + 0.5 clip(relNDWI/0.3, 0, 1).
Pixels the fit includes are those that are, on balance, more likely water than not, but the
result is always one connected 'bathtub' shape: holes and patches are filled, isolated blobs
that do not fit a level are dropped.

Two pixel rankings (works for any outline shape):
  geom : distance inward from the reservoir rim. For a basin with uniform side slopes and a flat
         bed, depth below the rim grows with distance from the rim, whatever the outline shape
         (rectangle, rounded Illinta, irregular), so this needs no design drawing.
  occ  : how often each pixel was wet over the whole record (wet frequency; ties broken by
         distance from the rim). Needs no slope assumption: suits natural or irregular basins.
Variant T: score ST = max(S, clip(0.5 - NDVI/0.2, 0, 1)), i.e. a pixel is also water where red > NIR
(sediment-laden water; scripts/test_red_nir.py).
Run for Illinta (field validation) and Shansha-cade (Oct 2026 fill).
Outputs: outputs/levelfit/<site>_levelfit.csv, printed validation tables."""
import glob, os, sys
from pathlib import Path
import numpy as np, pandas as pd, rasterio, torch, torch.nn.functional as F, torchvision.transforms as T
from scipy import ndimage
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(Path(__file__).parent)); from hafirlib import load_aligned
RS = Path(__import__("os").environ.get("RIVERSCOPE_DIR", ROOT.parent / "riverscope-models")); sys.path.insert(0, str(RS)); from models.get_model import get_model
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
ck = torch.load(RS / "checkpoints/fpn_rn50_imagenet.pth.tar", map_location="cpu", weights_only=False)
def model_from(sd):
    m = get_model(ck["opt"], tasks_outputs={"water_mask": 1}, num_inp_feats=4, pretrained=False); m.load_state_dict(sd); return m.to(dev).eval()
@torch.no_grad()
def prob(m, img):
    x = T.Resize((512, 512), antialias=True)(torch.from_numpy(img))
    if float(x.max() - x.min()) > 0: x = x - x.min(); x = x / torch.maximum(x.max(), torch.tensor(1.0))
    p = m(x[None].to(dev))["water_mask"][0, 0].cpu()
    return F.interpolate(p[None, None], size=img.shape[1:], mode="bilinear", align_corners=False)[0, 0].numpy()
disc = lambda q: np.hypot(*np.mgrid[-q:q + 1, -q:q + 1]) <= q

def level_fit(S, rank, mask):
    """Area (m2) of the best single-level water body. rank: higher = lower in the basin."""
    s, r = S[mask], rank[mask]; o = np.argsort(-r, kind="stable"); gain = np.cumsum(s[o] - 0.5)
    k = int(np.argmax(gain)); return 0.0 if gain[k] <= 0 else float((k + 1) * 9)

SITES = {"Illinta": dict(fold="A", silt_r=None), "Shansha-cade": dict(fold="A", silt_r=12)}
if __name__ == "__main__":
    od = ROOT / "outputs/levelfit"; od.mkdir(parents=True, exist_ok=True)
    for site, cfg in SITES.items():
        m = model_from(torch.load(ROOT / f"checkpoints/hafir_fold{cfg['fold']}_reviewed.pt", map_location="cpu")["state_dict"])
        with rasterio.open(ROOT / f"outputs/basins/{site}_basin.tif") as b: basin = b.read(1).astype(bool); tr = b.transform
        with rasterio.open(ROOT / f"outputs/basins/{site}_wetfreq.tif") as w: wf = w.read(1).astype(float)
        res = basin if cfg["silt_r"] is None else basin & ndimage.binary_dilation(ndimage.binary_opening(basin, disc(cfg["silt_r"])), disc(2))
        geom = ndimage.distance_transform_edt(res) * 3
        occ = np.nan_to_num(wf) + geom / 1e4
        cy, cx = ndimage.center_of_mass(res); R, C = np.mgrid[:res.shape[0], :res.shape[1]]
        ring = (np.hypot(C - cx, R - cy) * 3 > 250) & (np.hypot(C - cx, R - cy) * 3 < 700)
        rows = []
        for fp in sorted(glob.glob(str(ROOT / f"data/planet/{site}/*_AnalyticMS_SR_clip.tif"))):
            with rasterio.open(fp) as r:
                if r.transform != tr: continue
                raw = r.read().astype("float32") / 1e4
            im, clear, (dy, dx) = load_aligned(site, fp)
            if clear[res].mean() < 0.9: continue
            nd = (im[1] - im[3]) / (im[1] + im[3] + 1e-6); rel = nd - np.median(nd[ring & (im > 0).all(0)])
            p = np.roll(prob(m, raw), (-dy, -dx), (0, 1)); S = 0.5 * p + 0.5 * np.clip(rel / 0.3, 0, 1)
            blend = ndimage.binary_fill_holes(ndimage.median_filter(S > 0.5, size=3) & res)
            ndvi = (im[3] - im[2]) / (im[3] + im[2] + 1e-6)
            ST = np.maximum(S, np.clip(0.5 - ndvi / 0.2, 0, 1))   # turbid-water term: > 0.5 exactly where red > NIR
            blendT = ndimage.binary_fill_holes(ndimage.median_filter(ST > 0.5, size=3) & res)
            rows.append(dict(site=site, date=pd.to_datetime(os.path.basename(fp)[:8]), area_blend_m2=float(blend.sum() * 9),
                             area_level_geom_m2=level_fit(S, geom, res), area_level_occ_m2=level_fit(S, occ, res),
                             area_blendT_m2=float(blendT.sum() * 9), area_levelT_geom_m2=level_fit(ST, geom, res), area_levelT_occ_m2=level_fit(ST, occ, res)))
        d = pd.DataFrame(rows); d.to_csv(od / f"{site}_levelfit.csv", index=False); print(site, len(d), "scenes", flush=True)
