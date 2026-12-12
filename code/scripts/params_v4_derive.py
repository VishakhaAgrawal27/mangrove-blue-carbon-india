#!/usr/bin/env python
"""Derivations behind two v4 tidal-range values in config/params_v4.yaml (FINDINGS F-083). Prints, writes nothing.

Gulf of Kachchh: spring range = MHWS - MLWS at the five stations of the ICMAM-PD Critical Habitat Information
System report for the Gulf of Kachchh, Table 1 (https://www.nccr.gov.in/sites/default/files/GulfofKachch.PDF).
Each Global Mangrove Watch 2020 mangrove pixel in the site AOI takes the range of its nearest station
(great-circle distance; station positions from NGA Pub. 173, Sailing Directions (Enroute) India and the Bay of
Bengal, 15th ed., 2022); the site value is the mean over mangrove pixels.

Krishna: no stated spring range was found for Machilipatnam. Linear interpolation by latitude between the two
nearest stated mean spring ranges: Coringa 1.05 m (ICMAM-PD Coringa report, "The mean spring tide range is about
1.05 m"; position Kakinada, Pub. 173) and Ramayapatnam 1.2 m (Pub. 173, "The mean spring range is about 1.2m"),
evaluated at the Krishna AOI centre latitude.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import rasterio
import yaml

ROOT = Path(__import__("os").environ.get("MANGROVE_ROOT", "/scratch/your_username/mangrove"))


def dms(d, m):
    return d + m / 60.0


# station: (MHWS, MLWS) m from ICMAM Table 1; (lat, lon) from Pub. 173
KACHCHH = {"Okha": ((3.47, 0.41), (dms(22, 28), dms(69, 5))),       # Pub. 173 gives 22°28'/22°29'N, 69°05'E
           "Sikka": ((5.38, 0.71), (dms(22, 26), dms(69, 50))),
           "Rozi": ((5.87, 1.00), (dms(22, 31), dms(70, 2))),
           "Kandla": ((6.66, 0.78), (dms(23, 2), dms(70, 13))),
           "Navlakhi": ((7.21, 0.78), (dms(22, 57), dms(70, 27)))}


def hav(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def kachchh():
    with rasterio.open(ROOT / "data/raw/gmw_kachchh_2020.tif") as r:
        a = r.read(1); t = r.transform
    rows, cols = np.nonzero(a == 1)
    lon = t.c + (cols + 0.5) * t.a; lat = t.f + (rows + 0.5) * t.e
    names = list(KACHCHH)
    rng = np.array([KACHCHH[n][0][0] - KACHCHH[n][0][1] for n in names])
    d = np.stack([hav(lat, lon, KACHCHH[n][1][0], KACHCHH[n][1][1]) for n in names])
    near = d.argmin(0)
    for i, n in enumerate(names):
        print(f"  {n:9s} spring range {rng[i]:.2f} m  share of mangrove px {np.mean(near == i) * 100:5.1f}%")
    v = float(rng[near].mean())
    print(f"Kachchh: {len(lon)} mangrove px, nearest-station mean spring range {v:.3f} m")
    return v


def krishna():
    s = yaml.safe_load((ROOT / "code/config/sites.yaml").read_text())["sites"]["krishna"]["bbox"]
    lat = 0.5 * (s[1] + s[3])
    (la1, v1), (la2, v2) = (dms(17, 4), 1.05), (dms(15, 3), 1.2)     # Kakinada (Coringa), Ramayapatnam
    v = v1 + (la1 - lat) / (la1 - la2) * (v2 - v1)
    print(f"Krishna: centre lat {lat:.3f}, interpolated mean spring range {v:.3f} m")
    return v


if __name__ == "__main__":
    k, kr = kachchh(), krishna()
    p = yaml.safe_load((ROOT / "code/config/params_v4.yaml").read_text())["sites"] \
        if (ROOT / "code/config/params_v4.yaml").exists() else None
    if p:
        for site, v in (("kachchh", k), ("krishna", kr)):
            assert abs(p[site]["mstr_m"] - round(v, 1)) < 1e-9, (site, p[site]["mstr_m"], v)
        print("params_v4.yaml mstr_m for kachchh and krishna equal these derivations rounded to 0.1 m")
