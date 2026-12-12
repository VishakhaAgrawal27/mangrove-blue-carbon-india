import json,numpy as np,matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
ROOT = Path(__import__("os").environ.get("MANGROVE_ROOT", "/scratch/your_username/mangrove")); OUT=ROOT/"outputs/figures/recs"
j=json.loads((ROOT/"outputs/sdm/mvi_rebuild6.json").read_text())
fig,(a1,a2,a3)=plt.subplots(1,3,figsize=(16,4.6))
v=j["validation_with_muthupet"]
a1.bar(["equal\n5-comp","equal\n+SI","sup\n5-comp","sup\n+SI"],
       [v["baseline5_equal"],v["equal_auc"],v["baseline5_supervised"],v["supervised_auc"]],
       color=["#bdbdbd","#2c7fb8","#bdbdbd","#41ab5d"])
a1.axhline(0.5,ls="--",c="red",lw=1); a1.set_ylim(0,1); a1.set_ylabel("AUC vs 1996→2020 loss (incl. muthupet)")
a1.set_title("O3 +salinity lifts skill"); 
for i,val in enumerate([v["baseline5_equal"],v["equal_auc"],v["baseline5_supervised"],v["supervised_auc"]]):
    a1.text(i,val+0.01,f"{val:.2f}",ha="center",fontsize=9)
comps=["climate","slr","cyclone","anthropogenic","sensitivity","salinity"]
w=[j["supervised_stdcoef"][c] for c in comps]
a2.barh(comps[::-1],w[::-1],color=["#41ab5d"]*5+["#d95f0e"][:0]+["#41ab5d"]); 
a2.barh(["salinity"],[j["supervised_stdcoef"]["salinity"]],color="#d95f0e")
a2.axvline(0,c="k",lw=.6); a2.set_xlabel("supervised std-coef"); a2.set_title("6-comp weights (salinity dominant)")
sites=["sundarbans","kachchh","coringa","bhitarkanika","krishna","muthupet"]
# salinity component mean per site from rebuild log values
salm={"sundarbans":0.344,"kachchh":0.538,"coringa":0.322,"bhitarkanika":0.430,"krishna":0.404,"muthupet":0.604}
a3.bar(sites,[salm[s] for s in sites],color=["#74add1"]*5); a3.bar(["muthupet"],[salm["muthupet"]],color="#d73027")
a3.set_xticklabels(sites,rotation=30,ha="right"); a3.set_ylabel("salinity component (mean)")
a3.set_title("Salinity flags muthupet/kachchh (correct)")
fig.suptitle("Figure R6 — O3 salinity component (S2 SI, 20m) integrated: closes the Muthupet gap",fontweight="bold")
for e in ("png","pdf"): fig.savefig(OUT/f"figR6_salinity.{e}",dpi=160,bbox_inches="tight")
print("wrote figR6_salinity")
