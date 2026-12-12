"""Module 4 — ConvLSTM spatiotemporal AGB projection (PyTorch).

Encoder: 2-layer ConvLSTM (64->32 hidden, 3x3). Decoder: Conv2D -> two heads (AGB linear,
mask sigmoid). Trains with per-epoch checkpointing + resume so a 4-day sbatch that dies
restarts from the last epoch. AMP + small batch fit the 11 GB GTX 1080 Ti.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..logging_utils import get_logger

log = get_logger("convlstm")


def _torch():
    import torch
    return torch


# ---------------- architecture ----------------
def _build_cell(in_ch, hidden, kernel):
    import torch.nn as nn

    class ConvLSTMCell(nn.Module):
        def __init__(self):
            super().__init__()
            pad = kernel // 2
            self.conv = nn.Conv2d(in_ch + hidden, 4 * hidden, kernel, padding=pad)
            self.hidden = hidden

        def forward(self, x, h, c):
            import torch
            z = self.conv(torch.cat([x, h], dim=1))
            i, f, o, g = torch.chunk(z, 4, dim=1)
            i, f, o = torch.sigmoid(i), torch.sigmoid(f), torch.sigmoid(o)
            g = torch.tanh(g)
            c = f * c + i * g
            h = o * torch.tanh(c)
            return h, c

    return ConvLSTMCell()


def build_model(in_ch=8, hidden=(64, 32), kernel=3):
    import torch
    import torch.nn as nn

    class ConvLSTM(nn.Module):
        def __init__(self):
            super().__init__()
            self.cell1 = _build_cell(in_ch, hidden[0], kernel)
            self.cell2 = _build_cell(hidden[0], hidden[1], kernel)
            self.bn1 = nn.BatchNorm2d(hidden[0])
            self.bn2 = nn.BatchNorm2d(hidden[1])
            self.dec = nn.Sequential(nn.Conv2d(hidden[1], 16, 3, padding=1), nn.ReLU())
            self.head_agb = nn.Conv2d(16, 1, 1)
            self.head_mask = nn.Conv2d(16, 1, 1)
            self.hidden = hidden

        def forward(self, x):  # x: (B,T,C,H,W)
            B, T, C, H, W = x.shape
            dev = x.device
            h1 = torch.zeros(B, self.hidden[0], H, W, device=dev); c1 = torch.zeros_like(h1)
            h2 = torch.zeros(B, self.hidden[1], H, W, device=dev); c2 = torch.zeros_like(h2)
            for t in range(T):
                h1, c1 = self.cell1(x[:, t], h1, c1)
                h1b = self.bn1(h1)
                h2, c2 = self.cell2(h1b, h2, c2)
            z = self.dec(self.bn2(h2))
            return self.head_agb(z), self.head_mask(z)

    return ConvLSTM()


# ---------------- dataset ----------------
class SeqDataset:
    """Holds (N, T, C, H, W) inputs and (N,1,H,W) AGB+mask targets (next-step or last-step)."""

    def __init__(self, X, y_agb, y_mask):
        self.X = np.asarray(X, np.float32)
        self.y_agb = np.asarray(y_agb, np.float32)
        self.y_mask = np.asarray(y_mask, np.float32)

    def __len__(self):
        return len(self.X)

    def torch_loader(self, batch_size=8, shuffle=True):
        import torch
        from torch.utils.data import DataLoader, TensorDataset
        ds = TensorDataset(torch.tensor(self.X), torch.tensor(self.y_agb), torch.tensor(self.y_mask))
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


# ---------------- train / resume ----------------
def loss_fn(agb_pred, mask_pred, agb_true, mask_true, alpha=0.7, beta=0.3):
    import torch
    import torch.nn.functional as F
    valid = (mask_true > 0.5).float()
    mse = ((agb_pred - agb_true) ** 2 * valid).sum() / valid.sum().clamp(min=1.0)
    bce = F.binary_cross_entropy_with_logits(mask_pred, mask_true)
    return alpha * mse + beta * bce, mse.item(), bce.item()


def train(model, train_ds, val_ds, *, ckpt_path, cfg, device=None, drive=None,
          drive_rel=None):
    """Train with checkpoint/resume. Saves {epoch, model, opt, best} each epoch; on restart
    loads ckpt_path and continues. Optionally rclone-syncs the checkpoint to Drive per epoch."""
    import torch
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    use_amp = bool(cfg.get("amp", True)) and str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    start_epoch, best, bad = 0, np.inf, 0
    ckpt_path = Path(ckpt_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    if ckpt_path.exists():
        st = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        start_epoch, best, bad = st["epoch"] + 1, st["best"], st.get("bad", 0)
        log.info("resumed ConvLSTM from epoch %d (best val=%.4f)", start_epoch, best)

    tl = train_ds.torch_loader(cfg["batch_size"], shuffle=True)
    vl = val_ds.torch_loader(cfg["batch_size"], shuffle=False) if val_ds and len(val_ds) else None

    for epoch in range(start_epoch, cfg["max_epochs"]):
        model.train(); tr_loss = 0.0
        for X, ya, ym in tl:
            X, ya, ym = X.to(device), ya.to(device), ym.to(device)
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                pa, pm = model(X)
                loss, _, _ = loss_fn(pa, pm, ya, ym, cfg["alpha_agb"], cfg["beta_mask"])
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            scaler.step(opt); scaler.update()
            tr_loss += loss.item() * len(X)
        tr_loss /= max(len(train_ds), 1)

        val_loss = tr_loss
        if vl is not None:
            model.eval(); vsum = 0.0
            with torch.no_grad():
                for X, ya, ym in vl:
                    X, ya, ym = X.to(device), ya.to(device), ym.to(device)
                    pa, pm = model(X)
                    l, _, _ = loss_fn(pa, pm, ya, ym, cfg["alpha_agb"], cfg["beta_mask"])
                    vsum += l.item() * len(X)
            val_loss = vsum / max(len(val_ds), 1)

        improved = val_loss < best - 1e-4
        if improved:
            best, bad = val_loss, 0
        else:
            bad += 1
        torch.save({"epoch": epoch, "model": model.state_dict(), "opt": opt.state_dict(),
                    "best": best, "bad": bad}, ckpt_path)
        if drive and drive_rel:
            try:
                drive.push(ckpt_path, drive_rel)
            except Exception as e:  # noqa: BLE001 - sync failure must not kill training
                log.warning("drive checkpoint sync failed (continuing): %s", e)
        log.info("epoch %d train=%.4f val=%.4f best=%.4f bad=%d", epoch, tr_loss, val_loss, best, bad)
        if bad >= cfg["patience"]:
            log.info("early stopping at epoch %d", epoch)
            break
    return model


def predict(model, X, device=None):
    import torch
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    with torch.no_grad():
        pa, pm = model(torch.tensor(np.asarray(X, np.float32)).to(device))
        return pa.cpu().numpy(), torch.sigmoid(pm).cpu().numpy()
