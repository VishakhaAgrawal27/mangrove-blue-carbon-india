"""Versioned site parameters for the O4/O5 scripts (code/config/params_v3.yaml, params_v4.yaml).

A script given --params reads carbon fraction, root:shoot, VLM, spring tidal range, the uncertainty terms and
the pixel-area rule from one file; without --params it keeps its own built-in v3 behaviour. params_v3.yaml
reproduces those built-in values, which is what the parity runs check (FINDINGS F-081, F-083, F-084, F-085).
"""
from __future__ import annotations
from pathlib import Path

import yaml

PIXEL_AREA_MODES = ("legacy", "geodesic_centre_row")


class Params:
    def __init__(self, path: str | Path):
        self.path = str(path)
        self.raw = yaml.safe_load(Path(path).read_text())
        self.version = self.raw["version"]
        self.cf = float(self.raw["carbon_fraction"])
        self.bio_rel = float(self.raw["bio_rel_unc"])
        self.soc_unc = dict(self.raw["soc_unc"])
        if self.soc_unc["mode"] not in ("relative", "maxwell_pi95"):
            raise ValueError(f"unknown soc_unc mode {self.soc_unc['mode']!r} in {path}")
        self.pixel_area = self.raw["pixel_area"]
        if self.pixel_area not in PIXEL_AREA_MODES:
            raise ValueError(f"unknown pixel_area {self.pixel_area!r} in {path}")
        self.sites = self.raw["sites"]
        # F-088: rasters already on the target grid are read directly ('direct') instead of bilinearly reprojected,
        # which turned every mangrove pixel bordering a NaN pixel into NaN ('bilinear', the v3 behaviour).
        self.same_grid_read = self.raw.get("same_grid_read", "bilinear")
        if self.same_grid_read not in ("bilinear", "direct"):
            raise ValueError(f"unknown same_grid_read {self.same_grid_read!r} in {path}")
        # F-087: mangrove pixels without a Maxwell soil value take the site's covered-pixel mean ('site_mean_covered')
        # at the listed sites; 'none' (v3) leaves them at 0
        self.soc_gap_fill = self.raw.get("soc_gap_fill", "none")
        if self.soc_gap_fill not in ("none", "site_mean_covered"):
            raise ValueError(f"unknown soc_gap_fill {self.soc_gap_fill!r} in {path}")
        self.soc_gap_fill_sites = list(self.raw.get("soc_gap_fill_sites", []))

    def fills(self, site) -> bool:
        return self.soc_gap_fill == "site_mean_covered" and site in self.soc_gap_fill_sites

    def _site(self, site):
        if site not in self.sites:
            raise KeyError(f"{site} has no parameters in {self.path}")
        return self.sites[site]

    def rho(self, site) -> float:
        return float(self._site(site)["root_to_shoot"])

    def vlm(self, site) -> float:
        return float(self._site(site)["vlm_mm_per_yr"])

    def mstr(self, site) -> float:
        return float(self._site(site)["mstr_m"])

    @property
    def soc_rel(self) -> float:
        """Relative SOC uncertainty; only defined in 'relative' mode (v3)."""
        if self.soc_unc["mode"] != "relative":
            raise ValueError(f"soc_unc mode is {self.soc_unc['mode']}; use the per-pixel SD layer")
        return float(self.soc_unc["value"])

    def px_ha(self, prof) -> float:
        return pixel_area_ha(prof, self.pixel_area)


def pixel_area_ha(prof, mode: str) -> float:
    """Area (ha) of one pixel of a geographic grid. 'legacy' is the v3 expression, kept bit-identical;
    'geodesic_centre_row' is the WGS84 geodesic area of a pixel in the grid's centre row."""
    t = prof["transform"]
    if mode == "legacy":
        return (abs(t.a) * 111320) * (abs(t.e) * 111320) / 1e4
    if mode == "geodesic_centre_row":
        import pyproj
        crs = prof.get("crs")
        if crs is not None and not crs.is_geographic:
            raise ValueError("geodesic pixel area expects a geographic (degree) grid")
        row = int(prof["height"]) // 2
        top = t.f + t.e * row
        lats = [top, top, top + t.e, top + t.e]
        lons = [t.c, t.c + t.a, t.c + t.a, t.c]
        area_m2, _ = pyproj.Geod(ellps="WGS84").polygon_area_perimeter(lons, lats)
        return abs(area_m2) / 1e4
    raise ValueError(f"unknown pixel area mode {mode!r}")


def load(path) -> Params | None:
    return Params(path) if path else None
