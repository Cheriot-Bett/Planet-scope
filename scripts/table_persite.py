"""Per-site water-mapping accuracy (Table for Section 5.1) on the reviewed labels, cross-validated: each scene is scored
with the fold model that did not see its dam. Wet labels: mean IoU and mean absolute area error (% of labelled area);
dry labels: mean false water area. Sources: outputs/finetune/cv_fold*_reviewed.csv (RiverScope off the shelf, fine-tuned
at threshold 0.3) and outputs/redNIR/label_scores.csv (relative NDWI; final = blend | NDVI < 0, before the level fit).
Output: outputs/tables/table_persite.csv"""
import glob
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
cv = pd.concat(pd.read_csv(f) for f in glob.glob(str(ROOT / "outputs/finetune/cv_fold*_reviewed.csv")))
cv = cv[cv.model.isin(["riverscope_offshelf", "finetuned_thr0.3"])].copy()
for c in ["true_m2", "pred_m2", "iou"]: cv[c] = pd.to_numeric(cv[c])
cv["date"] = cv.scene.str[:8]
r = pd.read_csv(ROOT / "outputs/redNIR/label_scores.csv", dtype={"date": str})
r = r[r.rule.isin(["relNDWI", "blend|NDVI<+0.00"])]
A = pd.concat([cv[["site", "date", "true_m2", "pred_m2", "iou", "model"]].rename(columns={"model": "m"}),
               r[["site", "date", "true_m2", "pred_m2", "iou", "rule"]].rename(columns={"rule": "m"})])
A["m"] = A.m.map({"riverscope_offshelf": "off", "finetuned_thr0.3": "ft", "relNDWI": "rel", "blend|NDVI<+0.00": "final"})
A["abs_err_pct"] = (A.pred_m2 - A.true_m2).abs() / A.true_m2 * 100
order = ["Illinta", "Ijaara", "Wado-makahil", "Shansha-cade", "Biyo-fadhiisiga", "Higlada", "Taalo-Buur", "Qolujeed_4", "Dam_9"]
rows = []
for S in order + ["All"]:
    a = A if S == "All" else A[A.site == S]
    wet, dry = a[a.true_m2 > 0], a[a.true_m2 == 0]
    row = {"site": S, "n_wet": wet[wet.m == "final"].shape[0], "n_dry": dry[dry.m == "final"].shape[0]}
    for m in ["off", "ft", "rel", "final"]:
        row[f"iou_{m}"] = wet[wet.m == m].iou.mean()
    row["area_err_final_pct"] = wet[wet.m == "final"].abs_err_pct.median()
    row["false_dry_final_m2"] = dry[dry.m == "final"].pred_m2.mean() if len(dry[dry.m == "final"]) else float("nan")
    rows.append(row)
T = pd.DataFrame(rows); (ROOT / "outputs/tables").mkdir(exist_ok=True); T.to_csv(ROOT / "outputs/tables/table_persite.csv", index=False)
print(T.round(2).to_string(index=False))
