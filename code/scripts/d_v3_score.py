#!/usr/bin/env python
"""Score the combined re-run (D, job 22081) against the SEALED pre-registration P40_D_preregistration.md.

Refuses to run unless the document's SHA-256 equals the one sealed in P39_three_fixes_log.md before D was
submitted. Expectations are parsed from that document's tables, never from an unsealed copy. The per-cell
SOC/biomass split (needed to weight flags by kind) is recomputed with the method the sealed document states
(interpolate each site's published R_s response curve from o4o5_horizons_v2.json at the own-cell R_s; scale
biomass by B); the recomputed totals must reproduce the sealed totals to 0.001 or the scorer stops.

Each number is scored against its MATCHING source: horizon cells against o4o5_horizons_v3.json; the two
bounds-based national figures against agb_corrected_v3.json, reported separately. Flags are classified:
  STRONG  soil at risk, stocks, drowned area, SDM members, SOC stock (hard invariant: must be exact)
  WEAK    biomass at risk (expectation scaled by site-wide means; at-risk pixels are a low-lying subset)
A direction flag applies only where the sealed expected change exceeds 10%. A flag opens an investigation;
it is never a reason to change a result. Writes outputs/sdm/d_v3_score.json.
"""
from __future__ import annotations
import hashlib, json, re, sys
from pathlib import Path
import numpy as np

ROOT = Path(__import__("os").environ.get("MANGROVE_ROOT", "/scratch/your_username/mangrove"))
V = ROOT / "paper/Prof_email_replies/prof_reply_5sep/02_verification"
S = ROOT / "outputs/sdm"
SITES = ["sundarbans", "kachchh", "coringa", "bhitarkanika", "krishna", "muthupet"]


def sealed():
    doc = V / "P40_D_preregistration.md"
    h = hashlib.sha256(doc.read_bytes()).hexdigest()
    log = (V / "P39_three_fixes_log.md").read_text()
    m = re.search(r"P40_D_preregistration\.md` sha256 `([0-9a-f]{64})`", log)
    if not m:
        sys.exit("no sealed hash in P39 log")
    if m.group(1) != h:
        sys.exit(f"P40 has changed since sealing: {h} != {m.group(1)}")
    return doc.read_text(), h


def parse_cells(txt):
    cells = {}
    for line in txt.splitlines():
        m = re.match(r"\| (ssp\d{3}_\d{4}) \| ([\d.]+) -> ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([+-]\d+)% \| (\S+) \| ([\d.]+) to ([\d.]+) \|", line)
        if m:
            c = m.groups()
            cells[c[0]] = {"published": float(c[3]), "expected": float(c[4]), "change_pct": int(c[5]),
                           "direction": c[6], "band": (float(c[7]), float(c[8]))}
    if len(cells) != 15:
        sys.exit(f"parsed {len(cells)} cells from the sealed table, expected 15")
    return cells


def split_expected(cells):
    """Recompute the sealed method to recover the SOC / biomass split per cell; must reproduce sealed totals."""
    h = json.loads((S / "o4o5_horizons_v2.json").read_text())["sites"]
    oc = json.loads((S / "rslr_grid_owncell_v3.json").read_text())
    rm = json.loads((S / "agb_remap_v3.json").read_text())["sites"]
    fb = json.loads((S / "agb_factor_rebase.json").read_text())
    fold = {s: v["x"] for s, v in fb["published_factors"].items()}
    B = {s: rm[s]["mean_agb_all"] * fb["sites"][s]["factor_rebased_clamped"]
         / (rm[s]["gate_published_method_now"]["mean_published"] * fold[s]) for s in SITES}
    out, area = {}, {}
    for key in cells:
        sc, yr = key.split("_"); soc = bio = 0.0
        for s in SITES:
            g = h[s]["grid"]
            pts = sorted({(c["noaccr"]["rslr"], c["noaccr"]["soc_MtC"], c["noaccr"]["biomass_corr_MtC"],
                           c["noaccr"]["drowned_frac"]) for gg in g.values() for c in gg.values()})
            r = np.array([p[0] for p in pts]); rn = oc[s][sc][yr]
            soc += float(np.interp(rn, r, [p[1] for p in pts]))
            bio += float(np.interp(rn, r, [p[2] for p in pts])) * B[s]
            if key == "ssp585_2100":
                fo = g[sc][yr]["noaccr"]["drowned_frac"]
                area[s] = float(np.interp(rn, r, [p[3] for p in pts])) / fo
        if abs(round(soc + bio, 3) - cells[key]["expected"]) > 0.0011:
            sys.exit(f"{key}: recomputed expectation {soc + bio:.3f} != sealed {cells[key]['expected']}")
        out[key] = {"soc": soc, "bio": bio}
    return out, area


def judge(name, kind, actual, expected, band, direction=None, published=None):
    f = []
    if direction in ("up", "down") and published is not None:
        moved = "up" if actual > published else "down"
        if moved != direction:
            f.append(f"DIRECTION ({direction} expected, moved {moved})")
    if band is not None and not (band[0] <= actual <= band[1]):
        f.append(f"MAGNITUDE (outside {band[0]:.3f} to {band[1]:.3f})")
    return {"item": name, "kind": kind, "actual": round(actual, 4), "expected": round(expected, 4),
            "published": None if published is None else round(published, 4),
            "band": band, "flags": f, "status": "FLAG" if f else "ok"}


def main():
    txt, h = sealed()
    cells = parse_cells(txt)
    split, area_exp = split_expected(cells)
    res = []
    # ---- stocks (bounds/agb_correct basis)
    c2 = json.loads((S / "agb_corrected_v2.json").read_text()); c3 = json.loads((S / "agb_corrected_v3.json").read_text())
    n2, n3 = c2["national"]["stock"], c3["national"]["stock"]
    res.append(judge("biomass stock corrected (Mt C)", "STRONG stock", n3["biomass_stock_corrected"], 10.40, (10.09, 10.71),
                     "up", n2["biomass_stock_corrected"]))
    r = c3["sites"]["bhitarkanika"]["biomass_stock_MtC"]["corrected"] / c2["sites"]["bhitarkanika"]["biomass_stock_MtC"]["corrected"]
    res.append(judge("Bhitarkanika biomass stock ratio", "STRONG stock", r, 2.63, (2.50, 2.76)))
    soc_ok = n3["soc_stock"] == n2["soc_stock"] and all(
        c3["sites"][s]["soc_stock_MtC"] == c2["sites"][s]["soc_stock_MtC"] for s in SITES)
    res.append({"item": "SOC stock (hard invariant)", "kind": "STRONG invariant", "actual": n3["soc_stock"],
                "expected": n2["soc_stock"], "flags": [] if soc_ok else ["INVARIANT BROKEN"],
                "status": "ok" if soc_ok else "FLAG"})
    res.append(judge("total stock corrected (Mt C)", "STRONG stock", n3["total_stock_corrected"], 58.63, (58.3, 59.0),
                     "up", n2["total_stock_corrected"]))
    # ---- 15 horizon cells (horizons basis)
    h3 = json.loads((S / "o4o5_horizons_v3.json").read_text())["sites"]
    h2 = json.loads((S / "o4o5_horizons_v2.json").read_text())["sites"]
    for key, e in cells.items():
        sc, yr = key.split("_")
        tot = sum(h3[s]["grid"][sc][yr]["noaccr"]["total_corr_MtC"] for s in SITES)
        soc = sum(h3[s]["grid"][sc][yr]["noaccr"]["soc_MtC"] for s in SITES)
        bio = sum(h3[s]["grid"][sc][yr]["noaccr"]["biomass_corr_MtC"] for s in SITES)
        soc2 = sum(h2[s]["grid"][sc][yr]["noaccr"]["soc_MtC"] for s in SITES)
        bio2 = sum(h2[s]["grid"][sc][yr]["noaccr"]["biomass_corr_MtC"] for s in SITES)
        res.append(judge(f"{key} total at risk", "total", tot, e["expected"], e["band"], e["direction"], e["published"]))
        se = split[key]["soc"]; be = split[key]["bio"]
        sd = "up" if se / soc2 - 1 > 0.10 else ("down" if se / soc2 - 1 < -0.10 else "near-flat")
        bd = "up" if be / bio2 - 1 > 0.10 else ("down" if be / bio2 - 1 < -0.10 else "near-flat")
        res.append(judge(f"{key} soil at risk", "STRONG soil", soc, se, (max(0, min(se * .85, se - .05)), max(se * 1.15, se + .05)), sd, soc2))
        res.append(judge(f"{key} biomass at risk", "WEAK biomass", bio, be, (max(0, min(be * .85, be - .05)), max(be * 1.15, be + .05)), bd, bio2))
    # ---- drowned area ratio, SSP5-8.5 2100 (horizons basis)
    for s in SITES:
        a = h3[s]["grid"]["ssp585"]["2100"]["noaccr"]["drowned_frac"] / h2[s]["grid"]["ssp585"]["2100"]["noaccr"]["drowned_frac"]
        res.append(judge(f"{s} drowned-area ratio ssp585_2100", "STRONG area", a, area_exp[s], (0.62, 0.80)))
    # ---- bounds-basis national figures, reported separately
    for key in ("ssp245_2050", "ssp585_2100"):
        e = cells[key]; a = c3["national"]["carbon_at_risk_noaccr"][key]["total_corrected"]
        x = judge(f"{key} total at risk [BOUNDS basis]", "total (bounds basis)", a, e["expected"], e["band"], e["direction"], e["published"])
        x["note"] = "expectation built on the horizons pipeline; bounds trains on a different 25,000-point sample"
        res.append(x)
    # ---- SDM members, v3 projection vs published v2
    for s in SITES:
        m2 = json.loads((S / f"sdm_projection_v2_{s}.json").read_text()).get("members_kept")
        m3 = json.loads((S / f"sdm_projection_v3_{s}.json").read_text()).get("members_kept")
        # members_kept = {member: CV-AUC}; the AUCs are the ensemble weights, so check both
        same = sorted(m2) == sorted(m3)
        dw = max(abs(m3[k] - m2[k]) for k in m2) if same else None
        fl = [] if same else [f"MEMBERS DIFFER {sorted(m2)} vs {sorted(m3)}"]
        if same and dw > 0.005:
            fl.append(f"WEIGHT DRIFT max |dAUC| {dw:.4f}")
        res.append({"item": f"{s} SDM members/weights v3 vs v2", "kind": "STRONG members",
                    "actual": round(dw, 6) if dw is not None else m3, "expected": 0.0,
                    "note": "actual = max |CV-AUC difference| across members (the ensemble weights)",
                    "flags": fl, "status": "FLAG" if fl else "ok"})
    flags = [x for x in res if x["status"] == "FLAG"]
    out = {"sealed_sha256": h, "n_items": len(res), "n_flags": len(flags), "items": res}
    (S / "d_v3_score.json").write_text(json.dumps(out, indent=2, default=str))
    for x in res:
        print(f"{x['status']:4s} [{x['kind']:20s}] {x['item']:44s} actual={x['actual'] if not isinstance(x['actual'], (list, dict)) else '...'}"
              f"  expected={x['expected'] if not isinstance(x['expected'], (list, dict)) else '...'}  {'; '.join(x['flags'])}")
    print(f"\n{len(flags)} flag(s) of {len(res)} items. saved -> outputs/sdm/d_v3_score.json")


if __name__ == "__main__":
    main()
