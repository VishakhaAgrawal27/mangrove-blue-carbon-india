"""Quantify GEDI-L4A AGB low-bias vs Simard/CMS field-calibrated mangrove AGB (ORNL 1665, yr2000)
sampled at our GEDI footprints, + verified published field ranges (review §15.2/§17/§21).
  python scripts/agb_bias.py
"""
import json, numpy as np, pandas as pd, rasterio
from pathlib import Path
ROOT = Path(__import__("os").environ.get("MANGROVE_ROOT", "/scratch/your_username/mangrove"))
SITES=["sundarbans","kachchh","coringa","bhitarkanika","krishna","muthupet"]
# verified published FIELD AGB (Mg/ha) ranges/means (§17): site -> (source, value)
FIELD={"sundarbans":"Banerjee2013 ~40 (19-57 by zone)","bhitarkanika":"Ghosh&Behera2021 70-666; Prakash2022 9-474",
       "coringa":"(Godavari—few published)","krishna":"(few published)","kachchh":"(arid, low)","muthupet":"(few published)"}
def coords(df):
    import json as J; lon=[];lat=[]
    for g in df[".geo"]:
        c=J.loads(g)["coordinates"]; lon.append(c[0]); lat.append(c[1])
    return np.array(lon),np.array(lat)
def main():
    out={}
    for s in SITES:
        gf=ROOT/f"data/raw/gedi_{s}.csv"; sf=ROOT/f"data/raw/simard_agb_{s}.tif"
        if not (gf.exists() and sf.exists()): print(f"{s}: skip"); continue
        df=pd.read_csv(gf); df=df[np.isfinite(df["agbd"])]
        lon,lat=coords(df)
        with rasterio.open(sf) as d:
            sim=np.array([v[0] for v in d.sample(zip(lon,lat))],float)
        sim[sim<=0]=np.nan
        g=df["agbd"].to_numpy(float); m=np.isfinite(sim)
        gm=float(np.median(g[m])); sm=float(np.nanmedian(sim[m]))
        out[s]={"n":int(m.sum()),"gedi_agbd_median":round(gm,1),"simard_agb_median":round(sm,1),
                "ratio_gedi_over_simard":round(gm/sm,3) if sm>0 else None,
                "field_published":FIELD[s]}
        print(f"{s:13s}: n={int(m.sum())} GEDI med={gm:.1f} | Simard med={sm:.1f} | GEDI/Simard={gm/sm:.2f} | field: {FIELD[s]}")
    # pooled
    (ROOT/"outputs/sdm/agb_bias.json").write_text(json.dumps(out,indent=2))
    print("saved -> outputs/sdm/agb_bias.json")
main()
