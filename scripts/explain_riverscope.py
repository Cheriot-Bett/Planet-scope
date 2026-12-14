"""What does RiverScope look at? Band-removal and occlusion tests at Shansha-cade (Oct 2026 fill).
Models: RiverScope off the shelf, and the fold-A fine-tuned model (never saw Shansha-cade).
Score = mean water probability inside the reservoir (silt trap excluded) and % of the full
water surface (15,776 m2) detected at p > 0.3.
1) Band removal: one band at a time replaced by its scene median (its information removed, brightness kept).
2) Targeted occlusion (raw image frame; reservoir mask shifted to it), regions filled with the DRY-soil
   spectrum of 19 Sep 2026 (on 19 Oct the surroundings were flooded):
   - embankment ring (6-36 m outside the reservoir) filled with dry soil
   - surroundings beyond 150 m from the reservoir filled with dry soil
   - inside the reservoir filled with dry soil (sanity check)
3) Occlusion map: a 24 m dry-soil patch slid across the image with 12 m steps; each
   location coloured by how much the reservoir mean probability drops when that patch is hidden.
Outputs: outputs/explain/*.csv, outputs/figures/fig_explain_bands.png, fig_explain_occlusion.png"""
import glob, sys, time
from pathlib import Path
import numpy as np, pandas as pd, rasterio, torch, torch.nn.functional as F, torchvision.transforms as T
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import ndimage
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(Path(__file__).parent)); from hafirlib import load_aligned
RS = Path(__import__("os").environ.get("RIVERSCOPE_DIR", ROOT.parent / "riverscope-models")); sys.path.insert(0, str(RS)); from models.get_model import get_model
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
ck = torch.load(RS / "checkpoints/fpn_rn50_imagenet.pth.tar", map_location="cpu", weights_only=False)
def model_from(sd):
    m = get_model(ck["opt"], tasks_outputs={"water_mask": 1}, num_inp_feats=4, pretrained=False); m.load_state_dict(sd); return m.to(dev).eval()
MODELS = {"off the shelf": model_from({k.split("module.")[-1]: v for k, v in ck["state_dict"].items()}),
          "fine-tuned": model_from(torch.load(ROOT / "checkpoints/hafir_foldA_reviewed.pt", map_location="cpu")["state_dict"])}
@torch.no_grad()
def prob_batch(m, imgs):   # imgs: (N,4,H,W) float32 numpy, same preprocessing as training
    H, W = imgs.shape[2:]; x = T.Resize((512, 512), antialias=True)(torch.from_numpy(imgs))
    mn = x.amin(dim=(1, 2, 3), keepdim=True); x = x - mn; mx = x.amax(dim=(1, 2, 3), keepdim=True); x = x / torch.maximum(mx, torch.tensor(1.0))
    p = m(x.to(dev))["water_mask"][:, :1].cpu()
    return F.interpolate(p, size=(H, W), mode="bilinear", align_corners=False)[:, 0].numpy()

S = "Shansha-cade"; FULL = 136 * 116
DATES = {"20260919": "19 Sep (empty)", "20261019": "19 Oct (full, flooded)", "20261102": "2 Nov (full, flood receding)"}
with rasterio.open(ROOT / f"outputs/basins/{S}_basin.tif") as b: basin = b.read(1).astype(bool)
disc = lambda q: np.hypot(*np.mgrid[-q:q + 1, -q:q + 1]) <= q
res_al = basin & ndimage.binary_dilation(ndimage.binary_opening(basin, disc(12)), disc(2))   # reservoir, aligned frame
BANDS = ["blue", "green", "red", "NIR"]
def load(d):
    fp = glob.glob(str(ROOT / f"data/planet/{S}/{d}_*_AnalyticMS_SR_clip.tif"))[0]
    with rasterio.open(fp) as r: raw = r.read().astype("float32") / 1e4
    _, _, (dy, dx) = load_aligned(S, fp)
    res = np.roll(res_al, (dy, dx), (0, 1))          # reservoir in the raw frame the model sees
    dist = ndimage.distance_transform_edt(~res) * 3
    soil = (dist > 250) & (dist < 700) & (raw > 0).all(0)
    fill = np.median(raw[:, soil], axis=1).astype("float32")   # surrounding-soil spectrum of this date
    return raw, res, dist, fill
DRY_FILL = None
def load(d, _load=load):
    # hide regions with DRY soil (19 Sep 2026 ring median): on 19 Oct the ring itself was flooded,
    # so a same-date 'soil' fill had almost the spectrum of the flood water and hid nothing
    global DRY_FILL
    raw, res, dist, fill = _load(d)
    if DRY_FILL is None: DRY_FILL = _load("20260919")[3]
    return raw, res, dist, DRY_FILL
def score(p, res): return float(p[res].mean()), 100 * float(((p > 0.3) & res).sum() * 9) / FULL

if __name__ == "__main__":
    od = ROOT / "outputs/explain"; od.mkdir(parents=True, exist_ok=True)
    data = {d: load(d) for d in DATES}
    t0 = time.time(); prob_batch(MODELS["fine-tuned"], np.repeat(data["20261102"][0][None], 8, 0)); print(f"8 runs: {time.time() - t0:.1f}s", flush=True)
    rows = []
    for d, (raw, res, dist, fill) in data.items():
        variants = {"original": raw}
        for i, bn in enumerate(BANDS):
            v = raw.copy(); v[i] = np.median(raw[i][(raw > 0).all(0)]); variants[f"no {bn}"] = v
        for name, region in [("hide embankments", (dist > 6) & (dist <= 36)), ("hide surroundings", dist > 150), ("hide water", res)]:
            v = raw.copy(); v[:, region] = fill[:, None]; variants[name] = v
        names = list(variants)
        for mn, m in MODELS.items():
            P = prob_batch(m, np.stack([variants[n] for n in names]))
            for n, p in zip(names, P):
                mp, pct = score(p, res); rows.append(dict(date=d, label=DATES[d], model=mn, test=n, mean_prob=round(mp, 3), pct_full=round(pct, 1)))
    t = pd.DataFrame(rows); t.to_csv(od / "band_and_region_tests.csv", index=False)
    print(t.pivot_table(index=["model", "test"], columns="label", values="pct_full", sort=False).round(0).to_string())
    print(t.pivot_table(index=["model", "test"], columns="label", values="mean_prob", sort=False).round(2).to_string(), flush=True)
