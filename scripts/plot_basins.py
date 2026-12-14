"""Check figure: basin outline (red) over wet frequency and an RGB scene; GPS point (+)."""
import glob, os, json, numpy as np, pandas as pd, rasterio, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from rasterio.warp import transform as wxy
S={f["properties"]["name"]:f["properties"] for f in json.load(open("planet_aoi/all_sites.geojson"))["features"]}
fig,axs=plt.subplots(2,9,figsize=(27,6.4)); c0=slice(150,350)
for j,s in enumerate(S):
    fq=rasterio.open(f"outputs/basins/{s}_wetfreq.tif"); f=fq.read(1); b=rasterio.open(f"outputs/basins/{s}_basin.tif").read(1)
    fs=sorted(glob.glob(f"data/planet/{s}/*_AnalyticMS_SR_clip.tif")); d=pd.to_datetime([os.path.basename(x)[:8] for x in fs])
    k=int(np.argmin(abs(d-pd.Timestamp("2026-02-01"))))
    im=rasterio.open(fs[k]).read([3,2,1]).astype(float); rgb=np.clip(np.transpose(im,(1,2,0))/np.percentile(im[im>0],98),0,1)
    xs,ys=wxy("EPSG:4326",fq.crs,[S[s]["lon"]],[S[s]["lat"]]); c,r=~fq.transform*(xs[0],ys[0])
    for i,img in enumerate([f,rgb]):
        ax=axs[i,j]; ax.imshow(img[c0,c0],**(dict(cmap="Blues",vmin=0,vmax=1) if i==0 else {}))
        ax.contour(b[c0,c0],[.5],colors="r",linewidths=1); ax.plot(c-150,r-150,"y+",ms=10); ax.set_xticks([]); ax.set_yticks([])
    a=pd.read_csv("outputs/basins/basins.csv").set_index("site").loc[s,"basin_area_m2"]
    axs[0,j].set_title(f"{s}\nbasin {a:,.0f} m²",fontsize=10); axs[1,j].set_title(d[k].date(),fontsize=8)
axs[0,0].set_ylabel("wet frequency (rel. NDWI>0.15)"); axs[1,0].set_ylabel("RGB")
fig.tight_layout(); fig.savefig("outputs/basins/basins_check.png",dpi=70)
