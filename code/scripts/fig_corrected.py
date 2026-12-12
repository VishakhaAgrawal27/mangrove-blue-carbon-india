import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
ROOT = Path(__import__("os").environ.get("MANGROVE_ROOT", "/scratch/your_username/mangrove")); OUT=ROOT/"outputs/figures/recs"
j=json.loads((ROOT/"outputs/sdm/agb_corrected.json").read_text()); nat=j["national"]
fig,(a1,a2)=plt.subplots(1,2,figsize=(13,5))
# panel 1: national stock
s=nat["stock"]
a1.bar(["raw-GEDI\n(floor)","corrected\n(primary)"],[s["biomass_stock_raw"],s["biomass_stock_corrected"]],color="#d95f0e",label="biomass")
a1.bar(["raw-GEDI\n(floor)","corrected\n(primary)"],[s["soc_stock"],s["soc_stock"]],
       bottom=[s["biomass_stock_raw"],s["biomass_stock_corrected"]],color="#8c6bb1",label="SOC (unchanged)")
for i,(b,t) in enumerate([(s["biomass_stock_raw"],s["total_stock_raw"]),(s["biomass_stock_corrected"],s["total_stock_corrected"])]):
    a1.text(i,t+0.8,f"{t:.0f}\n(bio {b:.1f})",ha="center",fontsize=9)
a1.set_ylabel("carbon stock (MtC, 6 sites)"); a1.legend(); a1.set_title("O2 carbon stock — biomass ×2.5 corrected")
# panel 2: carbon-at-risk @2100
r=nat["carbon_at_risk_noaccr"]["ssp585_2100"]
a2.bar(["raw-GEDI\n(floor)","corrected\n(primary)"],[r["biomass_raw"],r["biomass_corrected"]],color="#d95f0e",label="biomass at risk")
a2.bar(["raw-GEDI\n(floor)","corrected\n(primary)"],[r["soc"],r["soc"]],bottom=[r["biomass_raw"],r["biomass_corrected"]],color="#8c6bb1",label="SOC at risk")
for i,(b,t) in enumerate([(r["biomass_raw"],r["total_raw"]),(r["biomass_corrected"],r["total_corrected"])]):
    a2.text(i,t+0.2,f"{t:.1f}\n(bio {b:.2f})",ha="center",fontsize=9)
a2.set_ylabel("carbon at risk (MtC)"); a2.legend(); a2.set_title("O5 carbon-at-risk SSP5-8.5 2100 (no-accretion)")
fig.suptitle("Figure R5 — GEDI→field AGB correction (×~2.5): biomass corrected (primary) vs raw (floor); SOC-dominated total robust",fontweight="bold",fontsize=11)
for e in ("png","pdf"): fig.savefig(OUT/f"figR5_agb_corrected.{e}",dpi=160,bbox_inches="tight")
print("wrote figR5_agb_corrected")
