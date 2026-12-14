"""Occlusion maps + figures for explain_riverscope.py (see its docstring)."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent))
from explain_riverscope import *
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
od = ROOT / "outputs/explain"; data = {d: load(d) for d in ["20261019", "20261102", "20260919"]}
PATCH, STEP, R = 8, 4, 64   # 24 m patch, 12 m steps, +-192 m around the reservoir centre
maps = {}
for d in ["20261019", "20261102"]:
    raw, res, dist, fill = data[d]; cy, cx = [int(v) for v in ndimage.center_of_mass(res)]
    pos = [(y, x) for y in range(cy - R, cy + R, STEP) for x in range(cx - R, cx + R, STEP)]
    for mn, m in MODELS.items():
        base = float(prob_batch(m, raw[None])[0][res].mean()); drop = np.zeros((2 * R // STEP, 2 * R // STEP)); out = []
        for k in range(0, len(pos), 32):
            batch = []
            for (y, x) in pos[k:k + 32]:
                v = raw.copy(); v[:, y - PATCH // 2:y + PATCH // 2, x - PATCH // 2:x + PATCH // 2] = fill[:, None, None]; batch.append(v)
            out += [float(p[res].mean()) for p in prob_batch(m, np.stack(batch))]
        for (y, x), s in zip(pos, out): drop[(y - cy + R) // STEP, (x - cx + R) // STEP] = base - s
        maps[(d, mn)] = (drop, base); np.save(od / f"occlusion_{d}_{mn.replace(' ', '_')}.npy", drop)
        print(d, mn, "base %.2f, max drop %.3f, max rise %.3f" % (base, drop.max(), -drop.min()), flush=True)

# Figure 1: occlusion maps over true colour
fig, axs = plt.subplots(2, 3, figsize=(15, 9.6), gridspec_kw=dict(width_ratios=[1, 1, 1]))
ext = [0, 2 * R * 3, 2 * R * 3, 0]
for i, d in enumerate(["20261019", "20261102"]):
    raw, res, dist, fill = data[d]; cy, cx = [int(v) for v in ndimage.center_of_mass(res)]
    sl = (slice(cy - R, cy + R), slice(cx - R, cx + R)); rc = res[sl]
    rgb = np.clip(np.dstack([raw[2], raw[1], raw[0]])[sl] / 0.30, 0, 1) ** 0.8
    xx = np.linspace(0, ext[1], rc.shape[1]); yy = np.linspace(0, ext[2], rc.shape[0])
    axs[i, 0].imshow(rgb, extent=ext, interpolation="nearest"); axs[i, 0].contour(xx, yy, rc, [0.5], colors="gold", linewidths=1.2)
    axs[i, 0].set_ylabel(DATES[d], fontsize=13)
    for j, mn in enumerate(MODELS):
        drop, base = maps[(d, mn)]; lim = max(abs(drop).max(), 1e-3)
        ax = axs[i, j + 1]; ax.imshow(rgb, extent=ext, interpolation="nearest", alpha=0.45)
        h = ax.imshow(drop, extent=ext, cmap="RdBu_r", norm=TwoSlopeNorm(0, -lim, lim), alpha=0.8, interpolation="bilinear")
        ax.contour(xx, yy, rc, [0.5], colors="gold", linewidths=1.2)
        plt.colorbar(h, ax=ax, fraction=0.046, pad=0.02, label="drop in water probability")
        if i == 0: ax.set_title(f"RiverScope, {mn}", fontsize=13)
    if i == 0: axs[i, 0].set_title("True colour", fontsize=13)
for ax in axs.ravel(): ax.set_xticks([]); ax.set_yticks([])
axs[1, 0].plot([ext[1] - 68, ext[1] - 8], [ext[2] - 10] * 2, "w-", lw=3); axs[1, 0].text(ext[1] - 38, ext[2] - 14, "60 m", ha="center", color="w")
fig.tight_layout(); fig.savefig(ROOT / "outputs/figures/fig_explain_occlusion.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# Figure 2: band removal + region tests, % of full reservoir detected
t = pd.read_csv(od / "band_and_region_tests.csv")
tests = ["original", "no blue", "no green", "no red", "no NIR", "hide embankments", "hide surroundings", "hide water"]
fig, axs = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
for ax, (d, lab) in zip(axs, DATES.items()):
    y = np.arange(len(tests))
    for k, (mn, c) in enumerate([("off the shelf", "#9ecae1"), ("fine-tuned", "#08519c")]):
        v = t[(t.date == int(d)) & (t.model == mn)].set_index("test").loc[tests, "pct_full"]
        ax.barh(y + (k - 0.5) * 0.38, v, height=0.38, color=c, label=f"RiverScope, {mn}")
    ax.axhline(0.5, color="grey", lw=0.6); ax.axhline(4.5, color="grey", lw=0.6)
    ax.set_title(lab, fontsize=13); ax.set_xlim(0, 105); ax.set_xlabel("% of full reservoir detected"); ax.grid(axis="x", alpha=.3)
axs[0].set_yticks(y); axs[0].set_yticklabels(tests, fontsize=11); axs[0].invert_yaxis(); axs[0].legend(fontsize=10, frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(ROOT / "outputs/figures/fig_explain_bands.png", dpi=200, bbox_inches="tight")
print("figures done")
