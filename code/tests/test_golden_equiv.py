"""Golden numerical-equivalence safeguards for the registry refactor of the science runners.

The synthetic e2e proves the pipeline still *produces* deliverables; these tests prove the registry
extraction of module3's MVI components and module4's ConvLSTM channels preserved the *numerics/wiring*
(channel order, per-year vs broadcast semantics, the cyclone placeholder, entropy-weight validity) —
the failure modes a structure-only e2e cannot see. Uses the e2e synthetic fixture.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))   # import the e2e fixture builder

from synthetic_e2e import build_synthetic, DummyDrive, SITE   # noqa: E402
from mangrove.config import load_config                        # noqa: E402
from mangrove.state import Manifest                            # noqa: E402
from mangrove.runners import module1, module3, module4         # noqa: E402


def _setup():
    tmp = Path(tempfile.mkdtemp(prefix="mng_gold_"))
    cfg = load_config()
    cfg.raw["paths"]["scratch_root"] = str(tmp)
    object.__setattr__(cfg, "scratch_root", tmp)
    cfg.raw["time"].update(s2_start=2021, s2_end=2024, landsat_start=2018, landsat_end=2024,
                           ndvi_trend_start=2018, baseline=[2018, 2022], projection_years=[2030])
    cfg.raw["scenarios"] = ["ssp245"]; cfg.raw["gcms"] = ["GFDL-ESM4"]
    cfg.raw["model"]["convlstm"].update(patch=24, channels=8, hidden=[8, 4], max_epochs=2,
                                        batch_size=2, patience=5, amp=False)
    cfg.ensure_dirs()
    manifest = Manifest(cfg.path("data") / "manifest.json")
    build_synthetic(cfg, manifest)
    drive = DummyDrive()
    module1.run(cfg, manifest, drive, SITE)        # extent maps feed module3/module4
    return cfg, manifest, drive


def test_module4_channel_wiring_golden():
    cfg, manifest, drive = _setup()
    stack, years, prof = module4.assemble_tensor(cfg, manifest, drive, SITE)
    chans = cfg.temporal_channels
    T = len(years)
    H = W = 24
    assert stack.shape == (T, len(chans), H, W)            # in_ch derived from config
    ci = {n: i for i, n in enumerate(chans)}

    # cyclone is now a REAL IBTrACS wind-weighted KDE climatology (static), broadcast across years
    # like elev/slr/ntl (no longer a kept-zero placeholder).
    for name in ("elev", "slr", "ntl", "cyclone"):
        layer = stack[:, ci[name]]
        assert np.allclose(layer[0], layer[-1]), f"{name} should be static over time"
    # climate-anomaly channels are spatially uniform within each frame (broadcast scalar)
    for name in ("sst_anom", "precip_anom"):
        layer = stack[:, ci[name]]
        for t in range(T):
            assert np.allclose(layer[t], layer[t].flat[0]), f"{name} frame {t} not uniform"
    # agb + ndvi are per-year (generally varying across frames given the synthetic signal)
    assert stack[:, ci["ndvi"]].std() > 0


def test_module4_future_swap_changes_only_climate_channels():
    """A projection must alter exactly the future-bearing channels (sst/precip/slr), nothing else."""
    cfg, manifest, drive = _setup()
    stack, years, prof = module4.assemble_tensor(cfg, manifest, drive, SITE)
    chans = cfg.temporal_channels
    from mangrove.registry import TEMPORAL_CHANNELS, load_plugins
    load_plugins()
    import pandas as pd
    fut = pd.DataFrame({"temp_future": [3.0], "precip_future": [0.2], "slr_rel": [0.1]}, index=[2030])
    seq = stack.copy()
    for cidx, name in enumerate(chans):
        TEMPORAL_CHANNELS[name]().apply_future(seq, cidx, fut, fut.loc[2030])
    changed = {name for cidx, name in enumerate(chans)
               if not np.allclose(seq[:, cidx], stack[:, cidx])}
    assert changed == {"sst_anom", "precip_anom", "slr"}


def test_module3_mvi_entropy_weights_golden():
    cfg, manifest, drive = _setup()
    weights = module3.run(cfg, manifest, drive, SITE)
    assert weights is not None
    assert set(weights).issubset(set(cfg.vuln_components))   # only configured components
    assert len(weights) >= 2                                  # module3 requires >=2 components
    assert abs(sum(weights.values()) - 1.0) < 1e-5           # entropy weights normalize to 1
    assert all(0.0 <= w <= 1.0 for w in weights.values())
