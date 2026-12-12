#!/usr/bin/env python
"""Write the re-based bias factors (agb_factor_rebase.json, P39 B3) in the {'factors': {site: {x, lo, hi, mode,
n}}} format that agb_correct.py --factors-json, o4o5_horizons.py --factors and o4o5_tidal.py --factors read.
x is the clamped factor max(1, f); lo/hi are clamped the same way (the clamp binds nowhere as of 2026-10-14).
Refuses a PRELIMINARY re-base. Writes outputs/sdm/agb_factors_v3.json only."""
import json
from pathlib import Path
ROOT = Path(__import__("os").environ.get("MANGROVE_ROOT", "/scratch/your_username/mangrove"))
r = json.loads((ROOT / "outputs/sdm/agb_factor_rebase.json").read_text())
if r["status"] != "FINAL":
    raise SystemExit(f"agb_factor_rebase.json is {r['status']}")
fac = {}
for s, v in r["sites"].items():
    u = v["factor_rebased_unclamped"]
    fac[s] = {"x": round(max(1.0, u["x"]), 3), "lo": round(max(1.0, u["lo"]), 3), "hi": round(max(1.0, u["hi"]), 3),
              "mode": u["mode"], "n": int(u["n"])}
out = {"factors": fac, "source": "outputs/sdm/agb_factor_rebase.json (FINAL)",
       "rule": "1/median(corrected map / Simard) at footprints, NROBUST=100 guard, clamped at 1"}
(ROOT / "outputs/sdm/agb_factors_v3.json").write_text(json.dumps(out, indent=2))
for s, f in fac.items():
    print(f"{s:13s} x{f['x']:.3f} [{f['lo']:.3f}-{f['hi']:.3f}] {f['mode']} n={f['n']}")
