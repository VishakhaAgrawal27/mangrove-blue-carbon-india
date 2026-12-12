"""Modern spatiotemporal baselines for Module 4 — SimVP and PredRNN.

These are ADDITIVE alternative TEMPORAL_MODELS that exist only so the manuscript can benchmark the
primary ConvLSTM against modern architectures (SCIENCE_VALIDATION follow-up: a 2022-2026 spatiotemporal
forecasting paper must report PredRNN/SimVP-class baselines, not just persistence/linear-trend). They
implement the SAME forward contract as model.convlstm (x: (B,T,C,H,W) -> (agb (B,1,H,W),
mask (B,1,H,W))), so they REUSE convlstm.SeqDataset / train / predict verbatim — the only thing that
differs is the network. ConvLSTM remains the primary/novel model; nothing here changes its behaviour.

  SimVP   — Gao et al., CVPR 2022 (arXiv:2206.05099): recurrent-free CNN encoder/translator/decoder.
            Here: per-frame 2-D encoder -> Conv3d temporal translator -> time-collapse -> 2-D decoder.
  PredRNN — Wang et al., NeurIPS 2017 (arXiv:2103.09504): spatiotemporal-LSTM (ST-LSTM) cell carrying a
            zig-zag spatiotemporal memory M in addition to the per-layer (H, C).
Both map the input history to a single next-step AGB+mask, matching the ConvLSTM head.
"""
from __future__ import annotations

from ..logging_utils import get_logger

log = get_logger("spatiotemporal")


# ---------------- SimVP (recurrent-free CNN) ----------------
def build_simvp(in_ch=8, hidden=64, n_trans=3, kernel=3):
    import torch.nn as nn

    def block2d(cin, cout, k=3):
        return nn.Sequential(nn.Conv2d(cin, cout, k, padding=k // 2),
                             nn.GroupNorm(min(8, cout), cout), nn.SiLU())

    class SimVP(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = nn.Sequential(block2d(in_ch, hidden), block2d(hidden, hidden))
            self.trans = nn.Sequential(*[
                nn.Sequential(nn.Conv3d(hidden, hidden, 3, padding=1),
                              nn.GroupNorm(min(8, hidden), hidden), nn.SiLU())
                for _ in range(n_trans)])
            self.dec = nn.Sequential(block2d(hidden, hidden))
            self.head_agb = nn.Conv2d(hidden, 1, 1)
            self.head_mask = nn.Conv2d(hidden, 1, 1)

        def forward(self, x):                                   # (B,T,C,H,W)
            B, T, C, H, W = x.shape
            e = self.enc(x.reshape(B * T, C, H, W))             # (B*T, hid, H, W)
            hid = e.shape[1]
            e = e.reshape(B, T, hid, H, W).permute(0, 2, 1, 3, 4)   # (B, hid, T, H, W)
            t = self.trans(e)                                   # (B, hid, T, H, W)
            z = self.dec(t.mean(dim=2))                         # collapse time -> (B, hid, H, W)
            return self.head_agb(z), self.head_mask(z)

    return SimVP()


# ---------------- PredRNN (spatiotemporal LSTM) ----------------
def build_predrnn(in_ch=8, hidden=64, layers=2, kernel=3):
    import torch
    import torch.nn as nn

    class STLSTMCell(nn.Module):
        """ST-LSTM: per-layer (H, C) plus a shared spatiotemporal memory M (Wang et al. 2017)."""

        def __init__(self, cin, hid, k):
            super().__init__()
            p = k // 2
            self.hid = hid
            self.wx = nn.Conv2d(cin, 7 * hid, k, padding=p)     # x -> {i,f,g, i',f',g', o}
            self.wh = nn.Conv2d(hid, 4 * hid, k, padding=p)     # h -> {i,f,g, o}
            self.wm = nn.Conv2d(hid, 3 * hid, k, padding=p)     # m -> {i',f',g'}
            self.w_cm = nn.Conv2d(2 * hid, hid, 1)              # [C,M] -> hidden

        def forward(self, x, h, c, m):
            gx = self.wx(x); gh = self.wh(h); gm = self.wm(m)
            ix, fx, gx_, ix2, fx2, gx2, ox = torch.chunk(gx, 7, dim=1)
            ih, fh, gh_, oh = torch.chunk(gh, 4, dim=1)
            im, fm, gm_ = torch.chunk(gm, 3, dim=1)
            i = torch.sigmoid(ix + ih); f = torch.sigmoid(fx + fh); g = torch.tanh(gx_ + gh_)
            c = f * c + i * g                                   # standard temporal memory
            i2 = torch.sigmoid(ix2 + im); f2 = torch.sigmoid(fx2 + fm); g2 = torch.tanh(gx2 + gm_)
            m = f2 * m + i2 * g2                                # spatiotemporal memory
            mem = self.w_cm(torch.cat([c, m], dim=1))
            o = torch.sigmoid(ox + oh)
            h = o * torch.tanh(mem)
            return h, c, m

    class PredRNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = layers; self.hid = hidden
            self.cells = nn.ModuleList([STLSTMCell(in_ch if l == 0 else hidden, hidden, kernel)
                                        for l in range(layers)])
            self.dec = nn.Sequential(nn.Conv2d(hidden, 16, 3, padding=1), nn.ReLU())
            self.head_agb = nn.Conv2d(16, 1, 1)
            self.head_mask = nn.Conv2d(16, 1, 1)

        def forward(self, x):                                   # (B,T,C,H,W)
            B, T, C, H, W = x.shape
            dev = x.device
            h = [torch.zeros(B, self.hid, H, W, device=dev) for _ in range(self.layers)]
            c = [torch.zeros(B, self.hid, H, W, device=dev) for _ in range(self.layers)]
            m = torch.zeros(B, self.hid, H, W, device=dev)
            for t in range(T):
                inp = x[:, t]
                for l in range(self.layers):
                    h[l], c[l], m = self.cells[l](inp, h[l], c[l], m)
                    inp = h[l]
            z = self.dec(h[-1])
            return self.head_agb(z), self.head_mask(z)

    return PredRNN()
