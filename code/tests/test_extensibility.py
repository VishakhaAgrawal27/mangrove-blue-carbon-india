"""Phase-A extensibility foundation tests.

Locks the contracts that make the pipeline robust to future change:
  * registries populate with the default plugins; misses raise a friendly error
  * config exposes the new seams (exporters/data_sources/roles/country/region/basins) with
    back-compatible defaults
  * IBTrACS basin templating is byte-identical to the historical NI file for India
  * artifacts.py reproduces EVERY current flat artifact name exactly (the back-compat contract
    protecting the 437 GiB already on Drive); nested layout nests only outputs/models, never raw
  * the catalog builds a correct logical view from a manifest
"""
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mangrove import artifacts, catalog, registry          # noqa: E402
from mangrove.config import load_config                      # noqa: E402
from mangrove.errors import ConfigError                       # noqa: E402
from mangrove.state import Manifest                           # noqa: E402


# ---------------- registries ----------------
def test_registries_populate():
    registry.load_plugins()
    assert set(registry.EXPORTERS.names()) == {
        "s2_s1", "landsat", "s2_features", "landsat_features", "gedi", "gedi_landsat",
        "fabdem", "viirs", "palsar", "climate_series", "nexgddp"}
    assert set(registry.DATA_SOURCES.names()) == {
        "ibtracs", "maxwell_soc", "psmsl", "cmip6_esgf", "nexgddp_ssp126"}
    assert registry.EXTENT_MODELS.names() == ["rf"]
    assert registry.AGB_MODELS.names() == ["ensemble"]
    # convlstm = primary/novel model; simvp + predrnn = additive reviewer baselines (same contract)
    assert set(registry.TEMPORAL_MODELS.names()) == {"convlstm", "simvp", "predrnn"}


def test_registry_miss_raises():
    with pytest.raises(ConfigError):
        registry.AGB_MODELS["does_not_exist"]


def test_model_role_interfaces_present():
    registry.load_plugins()
    e = registry.EXTENT_MODELS["rf"]()
    assert all(hasattr(e, m) for m in ("cv_metrics", "fit", "classify"))
    a = registry.AGB_MODELS["ensemble"]()
    assert all(hasattr(a, m) for m in ("fit", "predict_raster"))
    t = registry.TEMPORAL_MODELS["convlstm"]()
    assert all(hasattr(t, m) for m in ("build", "dataset", "train", "predict"))


# ---------------- config seams ----------------
def test_config_default_seams():
    c = load_config()
    assert c.exporters[0] == "s2_s1" and len(c.exporters) == 11
    assert c.data_sources[0] == "ibtracs" and len(c.data_sources) == 5
    assert (c.role("extent"), c.role("agb"), c.role("temporal")) == ("rf", "ensemble", "convlstm")
    # every configured exporter/data_source/role name is actually registered
    registry.load_plugins()
    for n in c.exporters:
        assert n in registry.EXPORTERS
    for n in c.data_sources:
        assert n in registry.DATA_SOURCES
    assert c.role("agb") in registry.AGB_MODELS


def test_country_and_region():
    c = load_config()
    assert all(s.country == "india" for s in c.sites.values())
    assert c.cyclone_basin("india") == "NI"
    assert c.ibtracs_basins() == ["NI"]
    assert c.region("india")["tide_gauge_source"] == "psmsl"


def test_role_unknown_raises():
    with pytest.raises(ConfigError):
        load_config().role("not_a_role")


# ---------------- ibtracs basin templating ----------------
def test_ibtracs_basin_template_byte_identical():
    c = load_config()
    url = c.datasets["manual"]["ibtracs"]["url"].format(basin=c.cyclone_basin("india"))
    assert url.endswith("ibtracs.NI.list.v04r01.csv")
    # module3 derives the same historical filename for an India site
    assert f"ibtracs.{c.cyclone_basin('india')}.list.v04r01.csv" == "ibtracs.NI.list.v04r01.csv"


# ---------------- artifacts: exact-name back-compat matrix ----------------
EXPECTED = [
    # (kind, parts, expected basename, expected remote_rel, expected local_rel)
    ("labels",        dict(site="coringa"),                       "labels_coringa.csv",
     "labels_coringa.csv", "data/raw/labels_coringa.csv"),
    ("gedi",          dict(site="coringa"),                       "gedi_coringa.csv",
     "gedi_coringa.csv", "data/raw/gedi_coringa.csv"),
    ("gedi_ls",       dict(site="coringa"),                       "gedi_ls_coringa.csv",
     "gedi_ls_coringa.csv", "data/raw/gedi_ls_coringa.csv"),
    ("feat_s2",       dict(site="coringa", year=2020),            "feat_s2_coringa_2020.tif",
     "feat_s2_coringa_2020.tif", "data/raw/feat_s2_coringa_2020.tif"),
    ("feat_ls",       dict(site="coringa", year=2005),            "feat_ls_coringa_2005.tif",
     "feat_ls_coringa_2005.tif", "data/raw/feat_ls_coringa_2005.tif"),
    ("s2",            dict(site="coringa", year=2020, season="JFM"), "s2_coringa_2020_JFM.tif",
     "s2_coringa_2020_JFM.tif", "data/raw/s2_coringa_2020_JFM.tif"),
    ("landsat",       dict(site="coringa", year=2005),            "landsat_coringa_2005.tif",
     "landsat_coringa_2005.tif", "data/raw/landsat_coringa_2005.tif"),
    ("fabdem",        dict(site="coringa"),                       "fabdem_coringa.tif",
     "fabdem_coringa.tif", "data/raw/fabdem_coringa.tif"),
    ("viirs",         dict(site="coringa"),                       "viirs_coringa.tif",
     "viirs_coringa.tif", "data/raw/viirs_coringa.tif"),
    ("ibtracs",       dict(basin="NI"),                           "ibtracs.NI.list.v04r01.csv",
     "ibtracs.NI.list.v04r01.csv", "data/raw/ibtracs.NI.list.v04r01.csv"),
    ("extent",        dict(site="coringa", year=2020),            "extent_coringa_2020.tif",
     "outputs/extent/extent_coringa_2020.tif", "outputs/extent/extent_coringa_2020.tif"),
    ("density",       dict(site="coringa", year=2020),            "density_coringa_2020.tif",
     "outputs/extent/density_coringa_2020.tif", "outputs/extent/density_coringa_2020.tif"),
    ("agb",           dict(site="coringa", year=2020),            "agb_coringa_2020.tif",
     "outputs/carbon/agb_coringa_2020.tif", "outputs/carbon/agb_coringa_2020.tif"),
    ("carbon_total",  dict(site="coringa", year=2020),            "carbon_total_coringa_2020.tif",
     "outputs/carbon/carbon_total_coringa_2020.tif", "outputs/carbon/carbon_total_coringa_2020.tif"),
    ("mvi",           dict(site="coringa"),                       "mvi_coringa.tif",
     "outputs/vulnerability/mvi_coringa.tif", "outputs/vulnerability/mvi_coringa.tif"),
    ("mvi_component", dict(site="coringa", component="climate"),  "mvi_climate_coringa.tif",
     "outputs/vulnerability/mvi_climate_coringa.tif", "outputs/vulnerability/mvi_climate_coringa.tif"),
    ("projection",    dict(site="coringa", scenario="ssp245", horizon=2030), "agb_proj_coringa_ssp245_2030.tif",
     "outputs/projections/agb_proj_coringa_ssp245_2030.tif",
     "outputs/projections/agb_proj_coringa_ssp245_2030.tif"),
    ("extent_model",  dict(site="coringa"),                       "extent_rf_coringa.pkl",
     "models/extent_rf_coringa.pkl", "models/extent_rf_coringa.pkl"),
    ("agb_model",     dict(group="coringa"),                      "agb_coringa.pkl",
     "models/agb_coringa.pkl", "models/agb_coringa.pkl"),
    ("agb_ls_model",  dict(group="muthupet"),                     "agb_ls_muthupet.pkl",
     "models/agb_ls_muthupet.pkl", "models/agb_ls_muthupet.pkl"),
    ("convlstm_ckpt", dict(site="coringa"),                       "convlstm_coringa.pt",
     "models/convlstm_coringa.pt", "models/convlstm_coringa.pt"),
    ("convlstm_final", dict(site="coringa"),                      "convlstm_coringa.final.pt",
     "models/convlstm_coringa.final.pt", "models/convlstm_coringa.final.pt"),
]


@pytest.mark.parametrize("kind,parts,name,remote,local", EXPECTED)
def test_artifact_names_byte_identical(kind, parts, name, remote, local):
    assert artifacts.basename(kind, **parts) == name
    assert artifacts.remote_rel(kind, **parts) == remote
    assert artifacts.local_rel(kind, **parts) == local


def test_artifact_unknown_kind_raises():
    with pytest.raises(KeyError):
        artifacts.basename("nonsense", site="x")


def test_nested_layout_nests_outputs_not_raw():
    c = load_config()
    # raw is ALWAYS flat even under nested layout (never reorganise the exports)
    assert artifacts.resolve("feat_s2", site="coringa", year=2020, cfg=c,
                             layout="nested").remote == "feat_s2_coringa_2020.tif"
    # outputs/models DO nest under {country}/{site}/...
    assert artifacts.resolve("agb", site="coringa", year=2020, cfg=c, layout="nested").remote == \
        "outputs/india/coringa/carbon/agb_coringa_2020.tif"
    assert artifacts.resolve("convlstm_final", site="coringa", cfg=c, layout="nested").remote == \
        "models/india/coringa/convlstm_coringa.final.pt"


# ---------------- catalog ----------------
def test_catalog_build_and_write():
    c = load_config()
    tmp = Path(tempfile.mkdtemp(prefix="mng_cat_"))
    m = Manifest(tmp / "manifest.json")
    m.mark_done("P1.labels.coringa", produced_by="t")
    m.mark_done("export.features_s2.coringa.2020", produced_by="t")
    m.mark_done("export.features_s2.coringa.2021", produced_by="t")
    m.mark_failed("export.features_s2.sundarbans.2020", "boom")
    m.mark_done("download.ibtracs.NI", produced_by="t")
    cat = catalog.build_catalog(c, m)
    assert cat["totals"]["entries"] == 5
    assert cat["totals"]["failed"] == 1
    assert cat["by_country"]["india"] == sorted(c.sites)
    assert cat["sites"]["coringa"]["categories"]["export.features_s2"]["done"] == 2
    assert cat["sites"]["sundarbans"]["categories"]["export.features_s2"]["failed"] == 1
    md = catalog.write_catalog(c, m, out_dir=tmp)
    assert md.exists() and (tmp / "catalog.json").exists()


# ---------------- in-module component registries (storage/pools/components/channels/baselines) ----
def test_component_registries_and_config_defaults():
    registry.load_plugins()
    c = load_config()
    assert c.storage == "rclone" and "rclone" in registry.STORAGE
    assert c.carbon_pools == ["agb", "bgb", "soc"]
    assert c.vuln_components == ["climate", "slr", "cyclone", "anthropogenic", "sensitivity"]
    assert len(c.temporal_channels) == 8 and c.temporal_channels[0] == "agb"
    assert c.baselines == ["persistence", "linear_trend"]
    for n in c.carbon_pools:
        assert n in registry.CARBON_POOLS
    for n in c.vuln_components:
        assert n in registry.VULN_COMPONENTS
    for n in c.temporal_channels:
        assert n in registry.TEMPORAL_CHANNELS
    for n in c.baselines:
        assert n in registry.BASELINES


def test_carbon_pools_sum_matches_formula():
    import numpy as np
    from mangrove.analysis.carbon import carbon_components
    agb = np.array([[100.0]]); soc = np.array([[50.0]])
    comp = carbon_components(agb, soc, root_to_shoot=0.4, carbon_fraction=0.47)
    assert np.isclose(comp["c_total"][0, 0], 0.47 * 100 + 0.47 * 0.4 * 100 + 50)  # AGB+BGB+SOC
    assert np.isclose(comp["c_agb"][0, 0], 47.0)


def test_temporal_channel_build_and_future():
    import numpy as np
    import pandas as pd
    from types import SimpleNamespace
    registry.load_plugins()
    T, H, W = 3, 4, 4
    ctx = SimpleNamespace(years=[2000, 2001, 2002], elev=np.full((H, W), 2.0), ntl=None,
                          ls_by_year={}, band_names_ls=[], anom=pd.DataFrame(), agb_res=None,
                          agb_feats=None, agb_model=None, prof=None, H=H, W=W, cfg=None,
                          manifest=None, site_key="x")
    cyc = registry.TEMPORAL_CHANNELS["cyclone"]().build(ctx)
    # cyclone now computes a real IBTrACS KDE; with no cfg/data in this minimal ctx it falls back to an
    # honest zero map, but it is always static across years (broadcast climatology).
    assert cyc.shape == (T, H, W) and np.allclose(cyc[0], cyc[-1])
    elev = registry.TEMPORAL_CHANNELS["elev"]().build(ctx)
    assert np.allclose(elev[0], elev[1]) and np.allclose(elev[0], 2.0)  # static, constant over time
    # future-swap: sst_anom channel takes the CMIP6 temp_future value
    seq = np.zeros((T, 2, H, W))
    fut = pd.DataFrame({"temp_future": [5.0]}, index=[2030])
    registry.TEMPORAL_CHANNELS["sst_anom"]().apply_future(seq, 1, fut, fut.loc[2030])
    assert np.allclose(seq[:, 1], 5.0)


# ---------------- climate input pull (P6/P7 fresh-node correctness) ----------------
def test_ensure_climate_inputs_pulls_gee_csvs():
    """On a fresh node the GEE climate CSVs live only on Drive; the readers consume them by
    .exists(). ensure_climate_inputs must pull era5/oisst + the full nexgddp matrix."""
    from mangrove.process.climate_assemble import ensure_climate_inputs
    c = load_config()
    tmp = Path(tempfile.mkdtemp(prefix="mng_clim_"))
    c.raw["paths"]["scratch_root"] = str(tmp)
    object.__setattr__(c, "scratch_root", tmp)
    pulled = []

    class RecDrive:
        def pull(self, remote_rel, local):
            pulled.append(remote_rel)
            Path(local).parent.mkdir(parents=True, exist_ok=True)
            Path(local).write_text("x")
            return Path(local)

    ensure_climate_inputs(c, RecDrive(), "coringa")
    assert "climate_era5_coringa.csv" in pulled
    assert "climate_oisst_coringa.csv" in pulled
    nex = [p for p in pulled if p.startswith("nexgddp_coringa_")]
    assert len(nex) == len(c.datasets["gee"]["nexgddp"]["scenarios"]) * len(c.raw["gcms"])
    assert "nexgddp_coringa_ssp245_ACCESS-CM2.csv" in pulled
