"""Carbon pools (Mg C/ha), summed into total ecosystem carbon (PLAN.md 4.2).

Each pool is ``fn(agb, soc, ctx) -> ndarray`` where ctx carries ``carbon_fraction`` and
``root_to_shoot``. ``carbon_components`` sums the configured pools. Adding a pool (e.g. deadwood,
litter) = register it here and list it in ``carbon_pools:`` config — no edit to carbon.py/module2.
"""
from __future__ import annotations

from ..registry import CARBON_POOLS


@CARBON_POOLS.register("agb")
def _agb(agb, soc, ctx):
    """Above-ground biomass carbon = carbon_fraction x AGB."""
    return ctx["carbon_fraction"] * agb


@CARBON_POOLS.register("bgb")
def _bgb(agb, soc, ctx):
    """Below-ground biomass carbon = carbon_fraction x root:shoot x AGB."""
    return ctx["carbon_fraction"] * ctx["root_to_shoot"] * agb


@CARBON_POOLS.register("soc")
def _soc(agb, soc, ctx):
    """Soil organic carbon (Maxwell), already in Mg C/ha on the grid."""
    return soc
