"""Fine-tune RiverScope (FPN-ResNet50, Daroya et al. 2025) on hafir labels, with site-held-out CV.

Start: RiverScope checkpoint fpn_rn50_imagenet.pth.tar (trained on PlanetScope rivers).
Data:  --labels reviewed (default): data/labels_reviewed/labels.csv (apply_review.py, 56 labels);
       --labels draft: data/labels/labels.csv (63 draft labels). Label: 1 water, 0 land, 255 ignore.
Preprocessing identical to RiverScope inference (SR/1e4 -> resize 512 -> per-image min-max).
Loss:  BCE on the sigmoid output (as RiverScope), ignore pixels excluded; Adam lr 1e-4 (as RiverScope),
       batch 4, flips + 90-degree rotations, --epochs (default 40).
CV:    3 folds, whole sites held out:
         A = Illinta, Shansha-cade, Dam_9
         B = Qolujeed_4, Ijaara, Taalo-Buur
         C = Wado-makahil, Biyo-fadhiisiga, Higlada
       For each fold: train on the other 6 sites, evaluate IoU / F1 / area error on the 3 held-out
       sites for (a) off-the-shelf RiverScope and (b) the fine-tuned model, threshold 0.3 (and the
       best threshold on the training sites). Saves checkpoints/hafir_fold<X>.pt.
       --fold all-data trains one model on every label (for sites without a held-out need).
Run:   python scripts/finetune_riverscope.py --fold A
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, rasterio, torch
import torch.nn.functional as F
import torchvision.transforms as T

ROOT = Path(__file__).resolve().parents[1]
RS = Path(__import__("os").environ.get("RIVERSCOPE_DIR", ROOT.parent / "riverscope-models"))
sys.path.insert(0, str(RS))
from models.get_model import get_model  # noqa: E402

FOLDS = {"A": ["Illinta", "Shansha-cade", "Dam_9"],
         "B": ["Qolujeed_4", "Ijaara", "Taalo-Buur"],
         "C": ["Wado-makahil", "Biyo-fadhiisiga", "Higlada"]}
ap = argparse.ArgumentParser()
ap.add_argument("--fold", required=True, choices=list(FOLDS) + ["all-data"])
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--bs", type=int, default=4)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--labels", choices=["reviewed", "draft"], default="reviewed")
a = ap.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
SZ = 512


def load_model():
    ck = torch.load(RS / "checkpoints/fpn_rn50_imagenet.pth.tar", map_location="cpu", weights_only=False)
    m = get_model(ck["opt"], tasks_outputs={"water_mask": 1}, num_inp_feats=4, pretrained=False)
    m.load_state_dict({k.split("module.")[-1]: v for k, v in ck["state_dict"].items()}, strict=True)
    return m.to(dev)


def prep(img_fp, lab_fp):
    with rasterio.open(ROOT / img_fp) as r:
        img = r.read().astype("float32") / 1e4
    with rasterio.open(ROOT / lab_fp) as r:
        lab = r.read(1)
    lab = np.where((img == 0).all(0), 255, lab)
    x = T.Resize((SZ, SZ), antialias=True)(torch.from_numpy(img))
    if float(x.max() - x.min()) > 0:
        x = x - x.min(); x = x / torch.maximum(x.max(), torch.tensor(1.0))
    y = F.interpolate(torch.from_numpy(lab)[None, None].float(), size=(SZ, SZ), mode="nearest")[0, 0]
    return x, y, lab


ap_lab = ROOT / ("data/labels_reviewed/labels.csv" if a.labels == "reviewed" else "data/labels/labels.csv")
labels = pd.read_csv(ap_lab)
print(f"labels: {ap_lab.relative_to(ROOT)} ({len(labels)})", flush=True)
rev_fp = ROOT / "outputs/labels_review/label_review.csv"
if a.labels == "draft" and False:  # draft-set rejection by 'x' (superseded by apply_review.py)
    rv = pd.read_csv(rev_fp, dtype=str).fillna("")
    bad = set(rv.loc[rv.verdict.str.strip().str.lower().isin(["x", "reject", "no", "wrong"]), "num"].astype(int))
    labels = labels[~pd.Series(np.arange(1, len(labels) + 1)).isin(bad).values]  # num = row order
    print(f"review: {len(bad)} labels rejected", flush=True)
test_sites = FOLDS.get(a.fold, [])
tr_df = labels[~labels.site.isin(test_sites)]
te_df = labels[labels.site.isin(test_sites)]
TR = [prep(r.img, r.label) for r in tr_df.itertuples()]
TE = [(r, *prep(r.img, r.label)) for r in te_df.itertuples()]
print(f"fold {a.fold}: train {len(TR)} ({tr_df.site.nunique()} sites), test {len(TE)} {test_sites}", flush=True)


def aug(x, y):
    k = np.random.randint(4)
    x, y = torch.rot90(x, k, (1, 2)), torch.rot90(y, k, (0, 1))
    if np.random.rand() < .5:
        x, y = x.flip(2), y.flip(1)
    return x, y


@torch.no_grad()
def predict(m, x, shape):
    m.eval()
    p = m(x[None].to(dev))["water_mask"][0, 0].cpu()
    return F.interpolate(p[None, None], size=shape, mode="bilinear", align_corners=False)[0, 0].numpy()


def scores(m, items, thr):
    out = []
    for r, x, _, lab in items:
        p = predict(m, x, lab.shape) > thr
        v = lab != 255; t = lab == 1
        tp, fp, fn = (p & t & v).sum(), (p & ~t & v).sum(), (~p & t & v).sum()
        out.append(dict(site=r.site, scene=r.scene, true_m2=t[v].sum() * 9, pred_m2=p[v].sum() * 9,
                        iou=tp / max(tp + fp + fn, 1), f1=2 * tp / max(2 * tp + fp + fn, 1)))
    return pd.DataFrame(out)


def best_thr(m, items):
    ths = np.arange(0.05, 0.96, 0.05)
    f = [scores(m, items, t).f1.mean() for t in ths]
    return float(ths[int(np.argmax(f))])


res = {}
model = load_model()
TRe = [(r, *prep(r.img, r.label)) for r in tr_df.itertuples()]
if TE:
    base = scores(model, TE, 0.3); base["model"] = "riverscope_offshelf"; res["base"] = base
opt = torch.optim.Adam(model.parameters(), lr=a.lr)
t0 = time.time()
for ep in range(a.epochs):
    model.train(); idx = np.random.permutation(len(TR)); tot = 0
    for i in range(0, len(idx), a.bs):
        xs, ys = zip(*[aug(*TR[j][:2]) for j in idx[i:i + a.bs]])
        x, y = torch.stack(xs).to(dev), torch.stack(ys).to(dev)
        p = model(x)["water_mask"][:, 0].clamp(1e-6, 1 - 1e-6)
        v = y != 255
        loss = F.binary_cross_entropy(p[v], y[v])
        opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss) * len(xs)
    if ep % 5 == 4 or ep == a.epochs - 1:
        print(f"  epoch {ep+1}/{a.epochs} loss {tot/len(TR):.4f}  ({time.time()-t0:.0f} s)", flush=True)

(ROOT / "checkpoints").mkdir(exist_ok=True)
torch.save({"state_dict": model.state_dict(), "fold": a.fold, "train_sites": sorted(tr_df.site.unique()),
            "epochs": a.epochs, "lr": a.lr}, ROOT / f"checkpoints/hafir_fold{a.fold}_{a.labels}.pt")
thr = best_thr(model, TRe)
print(f"best threshold on training sites: {thr:.2f}", flush=True)
json.dump({"thr": thr}, open(ROOT / f"checkpoints/hafir_fold{a.fold}_{a.labels}.json", "w"))
if TE:
    ft = scores(model, TE, 0.3); ft["model"] = "finetuned_thr0.3"
    ft2 = scores(model, TE, thr); ft2["model"] = f"finetuned_thr{thr:.2f}"
    allr = pd.concat([res["base"], ft, ft2])
    out = ROOT / "outputs/finetune"; out.mkdir(parents=True, exist_ok=True)
    allr.to_csv(out / f"cv_fold{a.fold}_{a.labels}.csv", index=False)
    allr["abs_area_err_m2"] = (allr.pred_m2 - allr.true_m2).abs()
    print(allr.groupby("model")[["iou", "f1", "abs_area_err_m2"]].mean().round(3).to_string())
