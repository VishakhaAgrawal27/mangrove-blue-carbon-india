"""TEST finer Sentinel-2 salinity indices (10-20m) as the MVI salinity component vs 1996->2020 GMW loss
incl. muthupet (review §23.1). From salinity_s2_<site>.tif (B3,B4,B8,B11,B12) compute candidate stress
layers; for each, add as a 6th component and compare 5-comp vs 6-comp AUC (equal + CV-supervised). Also
report each index's mean at muthupet vs others (does it flag the hypersaline site?). Integrate only if a
candidate lifts AUC >=0.03. Honest gate.
  python scripts/salinity_s2_test.py
"""
import sys, json, warnings; from pathlib import Path
warnings.filterwarnings("ignore"); sys.path.insert(0, str(Path(__file__).resolve().parents[0]))
import numpy as np, rasterio
from rasterio.warp import reproject, Resampling
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from mvi_longwindow_validate import site_pixels, cv_auc, COMPS, ROOT
SITES=["sundarbans","kachchh","coringa","bhitarkanika","krishna","muthupet"]
def indices(site):
    """return dict name->2D array on the S2 grid (+ the src dataset for its transform)."""
    f=ROOT/f"data/raw/salinity_s2_{site}.tif"
    if not f.exists(): return None,None
    with rasterio.open(f) as d:
        a=d.read().astype("float32"); prof=d.profile  # bands: B3,B4,B8,B11,B12
    B3,B4,B8,B11,B12=a[0],a[1],a[2],a[3],a[4]
    eps=1e-6
    out={"SI":np.sqrt(np.clip(B4*B3,0,None)),
         "NDSI_swir":(B11-B12)/(B11+B12+eps),
         "SWIR_bright":(B11+B12)/2.0,
         "NDVI":(B8-B4)/(B8+B4+eps)}
    # salt-flat stress = bright SWIR & low veg
    swn=(out["SWIR_bright"]-np.nanmin(out["SWIR_bright"]))/(np.ptp(out["SWIR_bright"])+eps)
    ndn=(out["NDVI"]-np.nanmin(out["NDVI"]))/(np.ptp(out["NDVI"])+eps)
    out["saltflat"]=np.clip(swn*(1-ndn),0,1)
    return out,prof
def on_mvi_grid(arr, src_prof, mvi_prof):
    dst=np.full((mvi_prof["height"],mvi_prof["width"]),np.nan,np.float32)
    reproject(arr,dst,src_transform=src_prof["transform"],src_crs=src_prof["crs"],
              dst_transform=mvi_prof["transform"],dst_crs=mvi_prof["crs"],resampling=Resampling.average)
    return dst
def run(extra_name):
    rng=np.random.default_rng(0); Xs,ys,blk=[],[],[]
    for i,s in enumerate(SITES):
        out=site_pixels(s,rng=rng)
        if out is None: continue
        X,y,r,c=out
        if extra_name:
            idx,sp=indices(s)
            if idx is None: continue
            mvip=rasterio.open(ROOT/f"outputs/vulnerability/mvi_{COMPS[0]}_{s}.tif").profile
            lay=on_mvi_grid(idx[extra_name],sp,mvip)
            v=lay.ravel()[r*mvip["width"]+c]
            lo,hi=np.nanmin(lay),np.nanmax(lay); v=np.nan_to_num((v-lo)/((hi-lo)+1e-9))
            X=np.column_stack([X,v])
        Xs.append(X); ys.append(y); blk.append((r*3//(r.max()+1))*3+(c*3//(c.max()+1))+100*i)
    X=np.vstack(Xs); y=np.concatenate(ys); fold=np.concatenate(blk)%5
    return dict(auc_equal=round(cv_auc(X,y,fold,weights=np.ones(X.shape[1])/X.shape[1]),3),
                auc_supervised_cv=round(cv_auc(X,y,fold,supervised=True),3))
def main():
    print("Muthupet vs others — index means (does it flag the hypersaline site?):")
    for nm in ["SI","NDSI_swir","SWIR_bright","saltflat"]:
        vals={}
        for s in SITES:
            idx,_=indices(s)
            if idx is not None: vals[s]=float(np.nanmean(idx[nm]))
        if vals:
            mu=vals.get("muthupet",float("nan")); other=np.nanmean([v for k,v in vals.items() if k!="muthupet"])
            print(f"  {nm:12s}: muthupet={mu:.3f} vs others_mean={other:.3f}")
    base=run(None); print("\n5 components:",base)
    res={"five":base,"candidates":{}}
    best=None
    for nm in ["SI","NDSI_swir","SWIR_bright","saltflat"]:
        r=run(nm); res["candidates"][nm]=r
        d=max(r["auc_equal"]-base["auc_equal"], r["auc_supervised_cv"]-base["auc_supervised_cv"])
        print(f"  +{nm:12s}: {r}  (max dAUC={d:+.3f})")
        if best is None or d>best[1]: best=(nm,d)
    res["verdict"]=(f"{best[0]} HELPS (dAUC={best[1]:+.3f}) — integrate" if best[1]>=0.03
                    else f"none helps (best {best[0]} dAUC={best[1]:+.3f}) — S2 salinity indices do not predict loss; field/author data needed")
    print("VERDICT:",res["verdict"])
    (ROOT/"outputs/sdm/salinity_s2_test.json").write_text(json.dumps(res,indent=2))
    print("saved -> outputs/sdm/salinity_s2_test.json")
main()
