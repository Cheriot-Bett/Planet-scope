"""Shansha-cade, October 2026 fill: why NDWI breaks. Compares true colour, NDWI, relative NDWI,
RiverScope off the shelf, fine-tuned RiverScope (fold A, never saw Shansha-cade) and the probability blend,
pixel by pixel (3 m PlanetScope pixels), on a dry date and the dates after the fill (field: full to the brim
on 21 Oct 2026 after rains from ~11 Oct, surroundings flooded).
Outputs: outputs/figures/fig_shansha_flood.png (comparison), fig_shansha_flood_wide.png (surroundings + soil ring),
outputs/figures/shansha_pixels/<date>_*.png (single panels for pairing with the field photo),
outputs/figures/shansha_flood_stats.csv."""
import glob, os, sys
from pathlib import Path
import numpy as np, pandas as pd, rasterio, torch, torch.nn.functional as F, torchvision.transforms as T
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from scipy import ndimage
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(Path(__file__).parent)); from hafirlib import load_aligned
RS = Path(__import__("os").environ.get("RIVERSCOPE_DIR", ROOT.parent / "riverscope-models")); sys.path.insert(0, str(RS)); from models.get_model import get_model
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
ck = torch.load(RS / "checkpoints/fpn_rn50_imagenet.pth.tar", map_location="cpu", weights_only=False)
def model_from(sd):
    m = get_model(ck["opt"], tasks_outputs={"water_mask": 1}, num_inp_feats=4, pretrained=False); m.load_state_dict(sd); return m.to(dev).eval()
base = model_from({k.split("module.")[-1]: v for k, v in ck["state_dict"].items()})
ft = model_from(torch.load(ROOT / "checkpoints/hafir_foldA_reviewed.pt", map_location="cpu")["state_dict"])
@torch.no_grad()
def prob(m, img):
    x = T.Resize((512, 512), antialias=True)(torch.from_numpy(img))
    if float(x.max() - x.min()) > 0: x = x - x.min(); x = x / torch.maximum(x.max(), torch.tensor(1.0))
    p = m(x[None].to(dev))["water_mask"][0, 0].cpu()
    return F.interpolate(p[None, None], size=img.shape[1:], mode="bilinear", align_corners=False)[0, 0].numpy()

S = "Shansha-cade"
DATES = [("20260919", "19 Sep 2026: empty (dry)"), ("20261019", "19 Oct 2026: full, surroundings flooded"),
         ("20261101", "1 Nov 2026: full, surroundings drying")]
with rasterio.open(ROOT / f"outputs/basins/{S}_basin.tif") as b: basin = b.read(1).astype(bool)
cy, cx = ndimage.center_of_mass(basin); R, C = np.mgrid[:basin.shape[0], :basin.shape[1]]
dist = np.hypot(C - cx, R - cy) * 3; ring = (dist > 250) & (dist < 700)
z = 32; ys, xs = slice(int(cy) - z, int(cy) + z), slice(int(cx) - z, int(cx) + z)   # 64 px = 192 m zoom
w = 250; yw, xw = slice(max(int(cy) - w, 0), int(cy) + w), slice(max(int(cx) - w, 0), int(cx) + w)
def rgb(im, sl):
    a = np.dstack([im[2], im[1], im[0]])[sl].astype(float); return np.clip(a / 0.30, 0, 1) ** 0.8   # fixed stretch: same for all dates
water = ListedColormap(["#efe6d8", "#1f5fa8"])
od = ROOT / "outputs/figures/shansha_pixels"; od.mkdir(parents=True, exist_ok=True)
res, stats = {}, []
for d, lab in DATES:
    fp = glob.glob(str(ROOT / f"data/planet/{S}/{d}_*_AnalyticMS_SR_clip.tif"))[0]
    with rasterio.open(fp) as r: raw = r.read().astype("float32") / 1e4
    im, clear, (dy, dx) = load_aligned(S, fp); im = im.astype("float32"); im = im / 1e4 if im.max() > 2 else im
    valid = (im > 0).all(0); nd = (im[1] - im[3]) / (im[1] + im[3] + 1e-6); ref = np.median(nd[ring & valid]); rel = nd - ref
    al = lambda p: np.roll(p, (-dy, -dx), (0, 1)); pf, pb = al(prob(ft, raw)), al(prob(base, raw))
    m_rel = ndimage.binary_fill_holes(ndimage.median_filter(rel > 0.15, size=3) & basin)
    m_blend = ndimage.binary_fill_holes(ndimage.median_filter(0.5 * pf + 0.5 * np.clip(rel / 0.3, 0, 1) > 0.5, size=3) & basin)
    res[d] = dict(im=im, nd=nd, rel=rel, ref=ref, pf=pf, pb=pb, m_rel=m_rel, m_blend=m_blend, lab=lab)
    inner = ndimage.binary_erosion(basin, iterations=4)   # basin interior, away from mixed edge pixels
    stats.append(dict(date=d, basin_ndwi_median=np.median(nd[inner]), ring_ndwi_median=ref, ring_ndwi_p90=np.percentile(nd[ring & valid], 90),
                      contrast=np.median(nd[inner]) - ref, basin_green=np.median(im[1][inner]), basin_nir=np.median(im[3][inner]),
                      ring_green=np.median(im[1][ring & valid]), ring_nir=np.median(im[3][ring & valid]),
                      area_relndwi_m2=m_rel.sum() * 9, area_offshelf_m2=((pb > 0.3) & basin).sum() * 9,
                      area_finetuned_m2=((pf > 0.3) & basin).sum() * 9, area_blend_m2=m_blend.sum() * 9))
st = pd.DataFrame(stats).round(3); st.to_csv(ROOT / "outputs/figures/shansha_flood_stats.csv", index=False); print(st.T.to_string())

ext = [0, 2 * z * 3, 2 * z * 3, 0]; bz = basin[ys, xs]
cols = ["True colour (3 m pixels)", "NDWI", "Relative NDWI\n(pixel − soil-ring median)", "Relative NDWI > 0.15",
        "RiverScope, off the shelf\n(water probability)", "RiverScope, fine-tuned\n(water probability)", "Probability blend\n(main method)", "NDWI: basin vs soil ring"]
fig, axs = plt.subplots(len(DATES), 8, figsize=(30, 4.1 * len(DATES)), gridspec_kw=dict(width_ratios=[1] * 7 + [1.35]))
for i, (d, _) in enumerate(DATES):
    r = res[d]; srow = st.iloc[i]
    panels = [(rgb(r["im"], (slice(None), ys, xs)) if False else np.dstack([r["im"][2], r["im"][1], r["im"][0]])[ys, xs], None),
              (r["nd"][ys, xs], dict(cmap="RdBu", vmin=-0.7, vmax=0.1)), (r["rel"][ys, xs], dict(cmap="RdBu", vmin=-0.3, vmax=0.3)),
              (r["m_rel"][ys, xs], dict(cmap=water, vmin=0, vmax=1)), (r["pb"][ys, xs], dict(cmap="Blues", vmin=0, vmax=1)),
              (r["pf"][ys, xs], dict(cmap="Blues", vmin=0, vmax=1)), (r["m_blend"][ys, xs], dict(cmap=water, vmin=0, vmax=1))]
    areas = [None, None, None, srow.area_relndwi_m2, srow.area_offshelf_m2, srow.area_finetuned_m2, srow.area_blend_m2]
    for j, ((a, kw), A) in enumerate(zip(panels, areas)):
        ax = axs[i, j]
        if kw is None: a = np.clip(a.astype(float) / 0.30, 0, 1) ** 0.8; ax.imshow(a, extent=ext, interpolation="nearest")
        else:
            h = ax.imshow(a, extent=ext, interpolation="nearest", **kw)
            if j in (1, 2, 4): plt.colorbar(h, ax=ax, fraction=0.046, pad=0.02)
        ax.contour(np.linspace(0, ext[1], bz.shape[1]), np.linspace(0, ext[2], bz.shape[0]), bz, [0.5], colors="gold", linewidths=1)
        if j == 2: ax.contour(np.linspace(0, ext[1], bz.shape[1]), np.linspace(0, ext[2], bz.shape[0]), r["rel"][ys, xs], [0.15], colors="k", linewidths=.8, linestyles="--")
        if A is not None: ax.text(4, ext[2] - 6, f"{A:,.0f} m²", color="k", fontsize=11, fontweight="bold", bbox=dict(fc="w", ec="none", alpha=.85))
        ax.set_xticks([]); ax.set_yticks([])
        if i == 0: ax.set_title(cols[j], fontsize=12)
        if j == 0: ax.set_ylabel(r["lab"], fontsize=12)
    if i == 0:
        axs[0, 0].plot([8, 68], [ext[2] - 8] * 2, "w-", lw=3); axs[0, 0].text(38, ext[2] - 12, "60 m", color="w", ha="center", fontsize=10)
    ax = axs[i, 7]; bins = np.linspace(-0.8, 0.2, 60)
    inner = ndimage.binary_erosion(basin, iterations=4)
    ax.hist(r["nd"][ring & (r["im"] > 0).all(0)], bins, density=True, color="#b5651d", alpha=.55, label="soil ring (250–700 m)")
    ax.hist(r["nd"][inner], bins, density=True, color="#1f5fa8", alpha=.6, label="basin interior")
    ax.axvline(r["ref"], color="#b5651d", lw=1.5); ax.axvline(r["ref"] + 0.15, color="k", ls="--", lw=1.2)
    ax.text(r["ref"] + 0.155, ax.get_ylim()[1] * .92, "water threshold\n(ring median + 0.15)", fontsize=9)
    ax.set_xlim(-0.8, 0.2); ax.set_yticks([])
    ax.set_title(f"basin − ring = {srow.contrast:+.2f}", fontsize=12, color="firebrick" if srow.contrast < 0.15 else "k")
    if i == 0: ax.legend(fontsize=9, frameon=False, loc="upper left")
    if i == len(DATES) - 1: ax.set_xlabel("NDWI")
fig.suptitle("Shansha-cade, October 2026 fill (field: full to the brim on 21 Oct after rains from ~11 Oct). Gold line: basin outline. Each square is one 3 m PlanetScope pixel.", fontsize=14, y=1.0)
fig.tight_layout(); fig.savefig(ROOT / "outputs/figures/fig_shansha_flood.png", dpi=130, bbox_inches="tight")

# wide view: shows the flooded surroundings and the soil ring used as the dry reference
fig, axs = plt.subplots(2, len(DATES), figsize=(6 * len(DATES), 12))
ew = [0, (xw.stop - xw.start) * 3, (yw.stop - yw.start) * 3, 0]
for j, (d, _) in enumerate(DATES):
    r = res[d]
    axs[0, j].imshow(np.clip(np.dstack([r["im"][2], r["im"][1], r["im"][0]])[yw, xw] / 0.30, 0, 1) ** 0.8, extent=ew, interpolation="nearest")
    h = axs[1, j].imshow(r["nd"][yw, xw], cmap="RdBu", vmin=-0.7, vmax=0.1, extent=ew, interpolation="nearest")
    for ax in axs[:, j]:
        for rad in (250, 700): ax.add_patch(plt.Circle(((cx - xw.start) * 3, (cy - yw.start) * 3), rad, fill=False, color="w", ls="--", lw=1.2))
        ax.set_xticks([]); ax.set_yticks([])
    axs[0, j].set_title(r["lab"], fontsize=13); axs[1, j].set_title(f"NDWI, soil-ring median {r['ref']:+.2f}", fontsize=12)
plt.colorbar(h, ax=axs[1, :].tolist(), fraction=0.02, pad=0.01, label="NDWI")
fig.suptitle("Shansha-cade surroundings (1.5 km). Dashed circles: the 250–700 m soil ring used as the dry reference for relative NDWI.", fontsize=14)
fig.savefig(ROOT / "outputs/figures/fig_shansha_flood_wide.png", dpi=110, bbox_inches="tight")

# single panels for pairing with the field photo
for d, _ in DATES:
    r = res[d]
    for name, a, kw in [("truecolour", np.clip(np.dstack([r["im"][2], r["im"][1], r["im"][0]])[ys, xs] / 0.30, 0, 1) ** 0.8, {}),
                        ("ndwi", r["nd"][ys, xs], dict(cmap="RdBu", vmin=-0.7, vmax=0.1)),
                        ("blend", r["m_blend"][ys, xs], dict(cmap=water, vmin=0, vmax=1))]:
        fig, ax = plt.subplots(figsize=(5, 5)); ax.imshow(a, extent=ext, interpolation="nearest", **kw)
        ax.contour(np.linspace(0, ext[1], bz.shape[1]), np.linspace(0, ext[2], bz.shape[0]), bz, [0.5], colors="gold", linewidths=1)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(r["lab"], fontsize=11)
        fig.savefig(od / f"extra_{ {'20260919': 'dry_19Sep', '20261019': 'flooded_19Oct', '20261101': 'drying_01Nov_cloudy'}[d]}_{name}.png", dpi=150, bbox_inches="tight"); plt.close(fig)
print("done")

# Reservoir only: the basin mask still holds the silt-trap inlet neck at the NW corner (~200 m2);
# a stronger opening (disc r = 12 px = 36 m) removes it, corners restored as in basin_masks.py.
disc = lambda q: np.hypot(*np.mgrid[-q:q + 1, -q:q + 1]) <= q
reservoir = basin & ndimage.binary_dilation(ndimage.binary_opening(basin, disc(12)), disc(2))
FULL = 136 * 116   # design top area (m2): the water surface when full to the brim (field: full on 21 Oct 2026)
print(f"reservoir mask {reservoir.sum() * 9:,} m2 (basin {basin.sum() * 9:,}); full water surface {FULL:,} m2")
bz = reservoir[ys, xs]   # outline drawn on all story figures below
# panels for the 3-image story figure: [field photo] | NDWI | RiverScope (off the shelf) | (spare: fine-tuned)
# same colour scales on every date so flooded (19 Oct) and dried (1-2 Nov) panels can be compared directly
def scene(d):
    fp = glob.glob(str(ROOT / f"data/planet/{S}/{d}_*_AnalyticMS_SR_clip.tif"))[0]
    with rasterio.open(fp) as rr: raw = rr.read().astype("float32") / 1e4
    im, clear, (dy, dx) = load_aligned(S, fp); im = im.astype("float32"); im = im / 1e4 if im.max() > 2 else im
    valid = (im > 0).all(0); nd = (im[1] - im[3]) / (im[1] + im[3] + 1e-6); ref = np.median(nd[ring & valid])
    al = lambda q: np.roll(q, (-dy, -dx), (0, 1))
    return dict(nd=nd, rel=nd - ref, pf=al(prob(ft, raw)), pb=al(prob(base, raw)), ring_cloudfree=float(clear[ring].mean()))
LABEL = {"20261019": "1_flooded_19Oct", "20261101": "2_drying_01Nov_cloudy", "20261102": "3_dried_02Nov"}
NAME = {"story_ndwi": "NDWI", "story_relndwi": "relativeNDWI", "story_riverscope": "RiverScope", "story_riverscope_finetuned": "RiverScope_finetuned"}
for d in ["20261019", "20261101", "20261102"]:
    r = scene(d)
    m_rel = ndimage.binary_fill_holes(ndimage.median_filter(r["rel"] > 0.15, size=3) & basin)
    print(f"{d}: NDWI>0 {((r['nd'] > 0) & basin).sum() * 9:,} m2 | rel>0.15 {m_rel.sum() * 9:,} | RiverScope {((r['pb'] > 0.3) & basin).sum() * 9:,}"
          f" | fine-tuned {((r['pf'] > 0.3) & basin).sum() * 9:,} | ring cloud-free {r['ring_cloudfree']:.2f}")
    for name, a, kw, cl in [("story_ndwi", r["nd"][ys, xs], dict(cmap="RdBu", vmin=-0.7, vmax=0.7), "NDWI"),
                            ("story_relndwi", r["rel"][ys, xs], dict(cmap="RdBu", norm=TwoSlopeNorm(vmin=-0.3, vcenter=0.15, vmax=0.6)), "relative NDWI (pixel − surrounding soil)"),
                            ("story_riverscope", r["pb"][ys, xs], dict(cmap="Blues", vmin=0, vmax=1), "water probability"),
                            ("story_riverscope_finetuned", r["pf"][ys, xs], dict(cmap="Blues", vmin=0, vmax=1), "water probability")]:
        fig, ax = plt.subplots(figsize=(5.4, 5)); h = ax.imshow(a, extent=ext, interpolation="nearest", **kw)
        ax.contour(np.linspace(0, ext[1], bz.shape[1]), np.linspace(0, ext[2], bz.shape[0]), bz, [0.5], colors="gold", linewidths=1.2)
        # no title or area text: captioned in the manuscript
        ax.plot([ext[1] - 68, ext[1] - 8], [10, 10], "k-", lw=3); ax.text(ext[1] - 38, 16, "60 m", ha="center", va="top", fontsize=9)
        plt.colorbar(h, ax=ax, fraction=0.046, pad=0.02, label=cl); ax.set_xticks([]); ax.set_yticks([])
        fig.savefig(od / f"{LABEL[d]}_{NAME[name]}.png", dpi=200, bbox_inches="tight"); plt.close(fig)
print("story panels done")

# Figure for the paper: field photo (21 Oct) + 2x2 grid [NDWI, relative NDWI] x [flooded 19 Oct, dried 2 Nov]
import matplotlib.image as mpimg
from matplotlib.gridspec import GridSpec
photo = mpimg.imread(ROOT / "data/field_photos/shansha-cade_2026-10-21_drone.jpg")
G = {d: scene(d) for d in ["20261019", "20261102"]}
for labelled in (False, True):
    fig = plt.figure(figsize=(17, 7.6))
    gs = GridSpec(2, 5, figure=fig, width_ratios=[2.35, 0.13, 1, 1, 0.06], wspace=0.06, hspace=0.08)
    axp = fig.add_subplot(gs[:, 0]); axp.imshow(photo); axp.set_xticks([]); axp.set_yticks([])
    axp.text(0.015, 0.975, "(a)", transform=axp.transAxes, fontsize=15, fontweight="bold", va="top", color="w")
    rows = [("nd", dict(cmap="RdBu", vmin=-0.7, vmax=0.7), "NDWI", "NDWI"),
            ("rel", dict(cmap="RdBu", norm=TwoSlopeNorm(vmin=-0.3, vcenter=0.15, vmax=0.6)), "Relative NDWI", "relative NDWI")]
    letters = iter("bcde")
    for i, (k, kw, rowlab, cbl) in enumerate(rows):
        for j, (d, collab) in enumerate([("20261019", "19 Oct 2026 (flooded)"), ("20261102", "2 Nov 2026 (flood receding)")]):
            ax = fig.add_subplot(gs[i, j + 2]); h = ax.imshow(G[d][k][ys, xs], extent=ext, interpolation="nearest", **kw)
            ax.contour(np.linspace(0, ext[1], bz.shape[1]), np.linspace(0, ext[2], bz.shape[0]), bz, [0.5], colors="gold", linewidths=1.2)
            ax.set_xticks([]); ax.set_yticks([])
            ax.text(5, 5, f"({next(letters)})", fontsize=14, fontweight="bold", va="top", bbox=dict(fc="w", ec="none", alpha=.8, pad=1.5))
            if i == 1 and j == 1:
                ax.plot([ext[1] - 68, ext[1] - 8], [ext[2] - 10] * 2, "k-", lw=3); ax.text(ext[1] - 38, ext[2] - 14, "60 m", ha="center", fontsize=10)
            if labelled:
                if i == 0: ax.set_title(collab, fontsize=13)
                if j == 0: ax.set_ylabel(rowlab, fontsize=13)
        cax = fig.add_subplot(gs[i, 4]); cb = plt.colorbar(h, cax=cax); cb.set_label(cbl, fontsize=11)
        if k == "rel": cb.set_ticks([-0.3, 0, 0.15, 0.3, 0.6])
    if labelled: axp.set_title("21 Oct 2026, field (drone) photo", fontsize=13)
    fig.savefig(ROOT / f"outputs/figures/fig_shansha_photo_ndwi{'_labelled' if labelled else ''}.png", dpi=220, bbox_inches="tight"); plt.close(fig)
print("photo grid done")

# Companion figure: RiverScope off the shelf vs fine-tuned, on dry (19 Sep), flooded (19 Oct) and dried (2 Nov) dates
G["20260919"] = scene("20260919")
cols3 = [("20260919", "19 Sep 2026 (empty)"), ("20261019", "19 Oct 2026 (full, flooded)"), ("20261102", "2 Nov 2026 (full, flood receding)")]
for labelled in (False, True):
    fig = plt.figure(figsize=(14.5, 9.2))
    gs = GridSpec(2, 4, figure=fig, width_ratios=[1, 1, 1, 0.05], wspace=0.06, hspace=0.08); letters = iter("abcdef")
    for i, (k, rowlab) in enumerate([("pb", "RiverScope (off the shelf)"), ("pf", "RiverScope (fine-tuned)")]):
        for j, (d, collab) in enumerate(cols3):
            ax = fig.add_subplot(gs[i, j]); h = ax.imshow(G[d][k][ys, xs], extent=ext, interpolation="nearest", cmap="Blues", vmin=0, vmax=1)
            ax.contour(np.linspace(0, ext[1], bz.shape[1]), np.linspace(0, ext[2], bz.shape[0]), bz, [0.5], colors="gold", linewidths=1.2)
            ax.set_xticks([]); ax.set_yticks([])
            ax.text(5, 5, f"({next(letters)})", fontsize=14, fontweight="bold", va="top", bbox=dict(fc="w", ec="none", alpha=.8, pad=1.5))
            if i == 1 and j == 2:
                ax.plot([ext[1] - 68, ext[1] - 8], [ext[2] - 10] * 2, "k-", lw=3); ax.text(ext[1] - 38, ext[2] - 14, "60 m", ha="center", fontsize=10)
            if labelled:
                if i == 0: ax.set_title(collab, fontsize=13)
                if j == 0: ax.set_ylabel(rowlab, fontsize=13)
            A = ((G[d][k] > 0.3) & reservoir).sum() * 9
            ax.text(5, ext[2] - 5, f"{100 * A / FULL:.0f}%", fontsize=13, fontweight="bold", bbox=dict(fc="w", ec="none", alpha=.85))
        cax = fig.add_subplot(gs[i, 3]); plt.colorbar(h, cax=cax).set_label("water probability", fontsize=11)
    fig.savefig(ROOT / f"outputs/figures/fig_shansha_riverscope{'_labelled' if labelled else ''}.png", dpi=220, bbox_inches="tight"); plt.close(fig)
for d, _ in cols3:
    print(d, {k: f"{int(((G[d][k] > 0.3) & reservoir).sum() * 9):,} m2 = {100 * ((G[d][k] > 0.3) & reservoir).sum() * 9 / FULL:.0f}%" for k in ("pb", "pf")},
          "mean prob in basin interior: off %.2f fine %.2f" % (G[d]["pb"][ndimage.binary_erosion(basin, iterations=4)].mean(), G[d]["pf"][ndimage.binary_erosion(basin, iterations=4)].mean()))
print("riverscope grid done")
