"""O1 density honesty: characterize FSI density from ACTUAL GEDI cover at footprints, and quantify how the
NDVI-threshold product (t_open=0.3/t_mod=0.5/t_dense=0.7) agrees with it -> supports reporting the NDVI
density as an INITIAL WEAK PROXY (review §22/§28). Uses gedi_cover_<site>.csv (cover[0-1], NDVI).
  python scripts/density_cover_characterize.py
"""
import json, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__import__("os").environ.get("MANGROVE_ROOT", "/scratch/your_username/mangrove"))
SITES=["sundarbans","kachchh","coringa","bhitarkanika","krishna","muthupet"]
def cls_cover(c):  # FSI bands
    return np.where(c<0.10,0,np.where(c<0.40,1,np.where(c<0.70,2,3)))
def cls_ndvi(n):   # current product thresholds
    return np.where(n<0.30,0,np.where(n<0.50,1,np.where(n<0.70,2,3)))
def main():
    out={"classes":["non(<10%)","open(10-40%)","moderate(40-70%)","dense(>=70%)"],"sites":{}}
    AC=[]; AN=[]
    for s in SITES:
        f=ROOT/f"data/raw/gedi_cover_{s}.csv"
        if not f.exists(): continue
        df=pd.read_csv(f); df=df[np.isfinite(df.cover)&np.isfinite(df.NDVI)]
        cov=df.cover.to_numpy(float); cov=cov/100.0 if cov.max()>1.5 else cov
        cc=cls_cover(cov); nc=cls_ndvi(df.NDVI.to_numpy(float))
        AC.append(cc); AN.append(nc)
        bc=np.bincount(cc,minlength=4)/len(cc); bn=np.bincount(nc,minlength=4)/len(nc)
        out["sites"][s]={"n":int(len(cc)),"cover_pct":[round(float(x*100),1) for x in bc],
                         "ndvi_pct":[round(float(x*100),1) for x in bn],
                         "agreement":round(float((cc==nc).mean()),3)}
        print(f"{s:13s} n={len(cc):4d} cover%={[round(float(x*100)) for x in bc]} ndvi%={[round(float(x*100)) for x in bn]} agree={float((cc==nc).mean()):.2f}")
    cc=np.concatenate(AC); nc=np.concatenate(AN)
    out["pooled"]={"n":int(len(cc)),"agreement":round(float((cc==nc).mean()),3),
                   "cover_pct":[round(float(x*100),1) for x in np.bincount(cc,minlength=4)/len(cc)],
                   "ndvi_pct":[round(float(x*100),1) for x in np.bincount(nc,minlength=4)/len(nc)]}
    print(f"\nPOOLED n={len(cc)} agreement(NDVI-class==cover-class)={float((cc==nc).mean()):.2f}")
    print(f"  cover-truth %: {out['pooled']['cover_pct']}  | NDVI-product %: {out['pooled']['ndvi_pct']}")
    (ROOT/"outputs/sdm/density_cover_characterize.json").write_text(json.dumps(out,indent=2))
    print("saved -> outputs/sdm/density_cover_characterize.json")
main()
