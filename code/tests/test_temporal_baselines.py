"""SimVP / PredRNN baselines: same forward contract as ConvLSTM, trainable, registry-wired.

These are additive reviewer baselines; ConvLSTM stays the primary. We only assert they satisfy the
(B,T,C,H,W) -> (agb (B,1,H,W), mask (B,1,H,W)) contract, take a gradient step, and resolve via the
TEMPORAL_MODELS registry reusing the ConvLSTM dataset/train/predict.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from mangrove.model import spatiotemporal as ST
from mangrove.model import convlstm
from mangrove.registry import TEMPORAL_MODELS, load_plugins


@pytest.mark.parametrize("builder", [ST.build_simvp, ST.build_predrnn])
def test_forward_contract_matches_convlstm(builder):
    B, T, C, H, W = 2, 5, 8, 16, 16
    x = torch.randn(B, T, C, H, W)
    model = builder(in_ch=C, hidden=16)
    agb, mask = model(x)
    assert agb.shape == (B, 1, H, W)
    assert mask.shape == (B, 1, H, W)
    # identical output contract to the primary ConvLSTM
    cl_agb, cl_mask = convlstm.build_model(in_ch=C, hidden=(16, 16))(x)
    assert cl_agb.shape == agb.shape and cl_mask.shape == mask.shape


@pytest.mark.parametrize("builder", [ST.build_simvp, ST.build_predrnn])
def test_one_gradient_step(builder):
    B, T, C, H, W = 2, 4, 8, 16, 16
    x = torch.randn(B, T, C, H, W)
    ya = torch.randn(B, 1, H, W); ym = (torch.rand(B, 1, H, W) > 0.5).float()
    model = builder(in_ch=C, hidden=16)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    pa, pm = model(x)
    loss, _, _ = convlstm.loss_fn(pa, pm, ya, ym)
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    opt.step()


@pytest.mark.parametrize("name", ["simvp", "predrnn", "convlstm"])
def test_registry_train_predict_roundtrip(name):
    load_plugins()
    tm = TEMPORAL_MODELS[name]()
    B, T, C, H, W = 6, 4, 8, 12, 12
    X = np.random.rand(B, T, C, H, W).astype("float32")
    y_agb = X[:, -1, 0:1]; y_mask = (y_agb > 0.5).astype("float32")
    Xin = X[:, :-1]
    model = tm.build(in_ch=C, model_cfg={"hidden": (16, 16), "kernel": 3})
    cfg = dict(lr=1e-3, weight_decay=1e-5, batch_size=3, max_epochs=1, patience=5,
               alpha_agb=0.7, beta_mask=0.3, grad_clip=1.0, amp=False)
    ds = tm.dataset(Xin[:4], y_agb[:4], y_mask[:4])
    vds = tm.dataset(Xin[4:], y_agb[4:], y_mask[4:])
    import tempfile, os
    with tempfile.TemporaryDirectory() as d:
        tm.train(model, ds, vds, ckpt_path=os.path.join(d, "ck.pt"),
                 model_cfg=cfg, drive=None, drive_rel=None)
    agb, mask = tm.predict(model, Xin[:2])
    assert agb.shape == (2, 1, H, W) and mask.shape == (2, 1, H, W)
