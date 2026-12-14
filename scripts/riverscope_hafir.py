"""Run RiverScope (FPN-ResNet50, Daroya et al. 2025; RiverScope checkpoint) on clipped
PlanetScope SR scenes and measure hafir water area per scene.

Preprocessing = RiverScope test pipeline: SR/10000 -> reflectance, resize to 512, per-image
min-max (subtract min, divide by max(max,1)), threshold 0.3; probability resized back to the
native 3 m grid.

Hafir water area: water pixels in the connected component(s) that intersect a disc of radius
R_CORE around the dam centre, restricted to a disc of R_MAX (excludes other ponds/rivers).
Cloud screening from UDM2 (band 1 = clear) inside R_MAX.

Run with the RiverScope environment (see README):
  python scripts/riverscope_hafir.py --site Qolujeed_4
Outputs: outputs/riverscope/<site>/masks/*.tif, outputs/riverscope/<site>_area.csv
"""
import argparse, glob, json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform as warp_xy
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
RS = Path(__import__("os").environ.get("RIVERSCOPE_DIR", ROOT.parent / "riverscope-models"))
sys.path.insert(0, str(RS))
from models.get_model import get_model  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--site", required=True)
ap.add_argument("--thresh", type=float, default=0.3)
ap.add_argument("--r-core", type=float, default=40.0, help="m; component must touch this disc")
ap.add_argument("--r-max", type=float, default=150.0, help="m; ignore water beyond this")
a = ap.parse_args()

site_info = {f["properties"]["name"]: f["properties"]
             for f in json.load(open(ROOT / "planet_aoi/all_sites.geojson"))["features"]}[a.site]
lat0, lon0 = site_info["lat"], site_info["lon"]

dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
ck = torch.load(RS / "checkpoints/fpn_rn50_imagenet.pth.tar", map_location="cpu", weights_only=False)
model = get_model(ck["opt"], tasks_outputs={"water_mask": 1}, num_inp_feats=4, pretrained=False)
model.load_state_dict({k.split("module.")[-1]: v for k, v in ck["state_dict"].items()}, strict=True)
model.to(dev).eval()
resize = T.Compose([T.ToTensor(), T.Resize(size=(ck["opt"].resize_size, ck["opt"].resize_size), antialias=True)])

out_dir = ROOT / "outputs/riverscope" / a.site / "masks"; out_dir.mkdir(parents=True, exist_ok=True)
rows = []
files = sorted(glob.glob(str(ROOT / "data/planet" / a.site / "*_AnalyticMS_SR_clip.tif")))
with torch.no_grad():
    for i, fp in enumerate(files):
        sid = os.path.basename(fp).split("_3B_")[0]
        with rasterio.open(fp) as src:
            img = src.read().astype("float32") / 10000.0          # B,G,R,NIR reflectance
            meta, tr, crs = src.meta.copy(), src.transform, src.crs
        nodata = (img == 0).all(0)
        x = resize(np.transpose(img, (1, 2, 0)))
        if float(x.max() - x.min()) > 0:
            x = x - x.min(); x = x / torch.maximum(x.max(), torch.tensor(1.0))
        prob = model(x[None].to(dev))["water_mask"][0, 0].cpu()
        prob = F.interpolate(prob[None, None], size=img.shape[1:], mode="bilinear", align_corners=False)[0, 0].numpy()
        water = (prob > a.thresh) & ~nodata

        # distance of each pixel from dam centre
        xs, ys = warp_xy("EPSG:4326", crs, [lon0], [lat0])
        col0, row0 = ~tr * (xs[0], ys[0])
        rr, cc = np.mgrid[0:img.shape[1], 0:img.shape[2]]
        dist = np.hypot((cc + 0.5 - col0) * tr.a, (rr + 0.5 - row0) * tr.e)
        within = dist <= a.r_max
        lab, n = ndimage.label(water & within)
        keep_ids = np.unique(lab[(dist <= a.r_core) & (lab > 0)])
        hafir = np.isin(lab, keep_ids) & (lab > 0)

        udm_fp = fp.replace("_AnalyticMS_SR_clip.tif", "_udm2_clip.tif")
        with rasterio.open(udm_fp) as u:
            clear = u.read(1) == 1
        clear_frac = float(clear[within & ~nodata].mean()) if (within & ~nodata).any() else 0.0

        meta.update(count=1, dtype="uint8", compress="lzw", nodata=255)
        m = np.where(nodata, 255, hafir.astype("uint8") + water.astype("uint8"))  # 0 land,1 other water,2 hafir
        with rasterio.open(out_dir / f"{sid}_mask.tif", "w", **meta) as dst:
            dst.write(m.astype("uint8"), 1)

        px = abs(tr.a * tr.e)
        rows.append(dict(scene=sid, date=pd.to_datetime(sid[:8]).date(), hafir_area_m2=float(hafir.sum() * px),
                         water_in_rmax_m2=float((water & within).sum() * px),
                         clear_frac=round(clear_frac, 3), nodata_frac=round(float((nodata & within).mean()), 3)))
        if (i + 1) % 25 == 0:
            print(f"{a.site}: {i+1}/{len(files)}", flush=True)

df = pd.DataFrame(rows).sort_values("date")
df.to_csv(ROOT / "outputs/riverscope" / f"{a.site}_area.csv", index=False)
print(f"{a.site}: {len(df)} scenes, clear>=0.9: {(df.clear_frac>=0.9).sum()}, "
      f"max hafir area {df.hafir_area_m2.max():.0f} m2")
