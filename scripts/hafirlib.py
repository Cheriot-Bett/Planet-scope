"""Shared helpers: load a PlanetScope clip aligned to its site reference grid (coreg.py shifts)."""
from functools import lru_cache
from pathlib import Path
import os
import numpy as np, pandas as pd, rasterio

ROOT = Path(__file__).resolve().parents[1]


def site_coords():
    """Dam coordinates used by the SWOT, ICESat-2 and field-measured-dam scripts (config/sites.json; lat, lon)."""
    import json
    return json.load(open(ROOT / "config/sites.json"))


@lru_cache(None)
def _shifts():
    d = pd.read_csv(ROOT / "data/planet/coreg_shifts.csv")
    return {(r.site, r.scene): (int(r.dy), int(r.dx)) for r in d.itertuples()}


def scene_id(fp):
    return os.path.basename(fp).split("_3B_")[0]


def shift_of(site, fp):
    return _shifts().get((site, scene_id(fp)), (0, 0))


def roll_fill(a, dy, dx, fill):
    """np.roll along the last two axes, filling wrapped-in edges with `fill`."""
    out = np.roll(a, (dy, dx), (-2, -1))
    if dy > 0: out[..., :dy, :] = fill
    if dy < 0: out[..., dy:, :] = fill
    if dx > 0: out[..., :, :dx] = fill
    if dx < 0: out[..., :, dx:] = fill
    return out


def load_aligned(site, fp):
    """Return (reflectance[4,H,W] float32 on the reference grid, clear[H,W] bool, (dy, dx)).
    Pixels shifted in from outside the clip are 0 reflectance / not clear."""
    dy, dx = shift_of(site, fp)
    with rasterio.open(fp) as r:
        im = r.read().astype("float32") / 1e4
    with rasterio.open(fp.replace("_AnalyticMS_SR_clip.tif", "_udm2_clip.tif")) as u:
        clear = u.read(1) == 1
    return roll_fill(im, -dy, -dx, 0.0), roll_fill(clear, -dy, -dx, False), (dy, dx)
