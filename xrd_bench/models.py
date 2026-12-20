import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from mamba_ssm import Mamba

from xrd_bench.data_prep import PEAK_FEAT_DIM, Q_GRID, Q_MAX, Q_MIN


class PhysicsFrontEnd(nn.Module):
    """
    Constructs a 6-channel physics-aligned reciprocal-space representation on GPU:
      Ch 0: raw normalized I(q)
      Ch 1..3: multi-scale FFT low-pass filtered spectra (30%, 60%, 90% frequency cutoffs, XQueryer-style)
      Ch 4..5: explicit reciprocal-space rulers q_norm and q_sq_norm (NIST 2026-style)
    """

    def __init__(self, seq_len=2048, use_fft=True, use_coord=True):
        super().__init__()
        self.seq_len = seq_len
        self.use_fft = use_fft
        self.use_coord = use_coord
        q_vals = torch.linspace(Q_MIN, Q_MAX, seq_len, dtype=torch.float32)
        q_norm = (q_vals - Q_MIN) / (Q_MAX - Q_MIN)
        q_sq_norm = (q_vals * q_vals - Q_MIN * Q_MIN) / (Q_MAX * Q_MAX - Q_MIN * Q_MIN)
        self.register_buffer("q_norm", q_norm.view(1, 1, seq_len), persistent=False)
        self.register_buffer("q_sq_norm", q_sq_norm.view(1, 1, seq_len), persistent=False)
        self.out_channels = 1 + (3 if use_fft else 0) + (2 if use_coord else 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L)
        bsz, seq_len = x.shape
        if seq_len != self.seq_len:
            x = F.interpolate(x.unsqueeze(1), size=self.seq_len, mode="linear", align_corners=False).squeeze(1)
            seq_len = self.seq_len
        chans = [x.unsqueeze(1)]
        if self.use_fft:
            # Compute FFT in fp32 for numerical precision under BF16 autocast
            x_fp32 = x.float()
            fft_spec = torch.fft.rfft(x_fp32, dim=-1)
            n_freq = fft_spec.shape[-1]
            for frac in (0.30, 0.60, 0.90):
                cutoff = max(1, int(n_freq * frac))
                masked = fft_spec.clone()
                masked[:, cutoff:] = 0
                filt = torch.fft.irfft(masked, n=seq_len, dim=-1).to(x.dtype)
                chans.append(filt.unsqueeze(1))
        if self.use_coord:
            chans.append(self.q_norm.expand(bsz, -1, -1).to(x.dtype))
            chans.append(self.q_sq_norm.expand(bsz, -1, -1).to(x.dtype))
        return torch.cat(chans, dim=1)


class LayerNorm1d(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.ln = nn.LayerNorm(num_channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ln(x.transpose(1, 2)).transpose(1, 2)


class ConvNeXtBlock1D(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 7, expand: int = 4, drop: float = 0.1):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, dim * expand)
        self.act = nn.GELU()
        self.drop = nn.Dropout(drop)
        self.pwconv2 = nn.Linear(dim * expand, dim)
        self.gamma = nn.Parameter(1e-2 * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dwconv(x)
        x = x.transpose(1, 2)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.pwconv2(x)
        x = self.gamma * x
        x = x.transpose(1, 2)
        return residual + x


class MultiScaleStem1D(nn.Module):
    """Parallel small/medium/large 1D kernels (XQueryer-inspired) preserving sharp narrow peaks."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 2):
        super().__init__()
        b_ch = out_ch // 4
        rem = out_ch - 3 * b_ch
        self.b1 = nn.Conv1d(in_ch, b_ch, kernel_size=3, stride=stride, padding=1)
        self.b2 = nn.Conv1d(in_ch, b_ch, kernel_size=7, stride=stride, padding=3)
        self.b3 = nn.Conv1d(in_ch, b_ch, kernel_size=15, stride=stride, padding=7)
        self.b4 = nn.Conv1d(in_ch, rem, kernel_size=31, stride=stride, padding=15)
        self.norm = LayerNorm1d(out_ch)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], dim=1)
        return self.act(self.norm(out))


class BiMambaBlock(nn.Module):
    """Bidirectional CUDA Mamba block + SwiGLU FFN for O(L) global diffraction peak-ratio modeling."""

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2, drop: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.mamba_fwd = Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.mamba_bwd = Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.merge = nn.Linear(d_model * 2, d_model)
        self.drop1 = nn.Dropout(drop)

        self.norm2 = nn.LayerNorm(d_model)
        hidden = int(d_model * 2.5)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden, d_model),
            nn.Dropout(drop),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, D)
        h = self.norm1(x)
        y_fwd = self.mamba_fwd(h)
        y_bwd = torch.flip(self.mamba_bwd(torch.flip(h, dims=[1])), dims=[1])
        x = x + self.drop1(self.merge(torch.cat([y_fwd, y_bwd], dim=-1)))
        x = x + self.ffn(self.norm2(x))
        return x


class AttentionPool1D(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Linear(dim // 2, 1),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        # x: (B, L, D)
        w = self.score(x).squeeze(-1)
        if mask is not None:
            w = w.masked_fill(~mask, -1e4)
        attn = F.softmax(w, dim=-1).unsqueeze(-1)
        return torch.sum(x * attn, dim=1)


class SpatialPyramidReadout1D(nn.Module):
    """
    Position-preserving readout combining:
      - Ordered K-bin reciprocal-space spatial flattening (preserves absolute q locations, AlphaDiffract/NoPoolCNN insight)
      - Attention pooling (focuses on diagnostic Bragg peaks)
    """

    def __init__(self, dim: int, num_bins: int = 16, out_dim: int = 768):
        super().__init__()
        self.num_bins = num_bins
        self.bin_reduce = nn.Conv1d(dim, dim // 4, kernel_size=1)
        self.attn_pool = AttentionPool1D(dim)
        flat_dim = (dim // 4) * num_bins + dim
        self.proj = nn.Sequential(
            nn.LayerNorm(flat_dim),
            nn.Linear(flat_dim, out_dim),
            nn.GELU(),
        )

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        # seq: (B, L, D)
        x_ch = seq.transpose(1, 2)  # (B, D, L)
        binned = F.adaptive_avg_pool1d(self.bin_reduce(x_ch), self.num_bins).flatten(1)
        attn = self.attn_pool(seq)
        return self.proj(torch.cat([binned, attn], dim=-1))


class RBFKANLinear(nn.Module):
    """Fast Radial-Basis-Function KAN layer (XCCP-inspired locally supported spline head)."""

    def __init__(self, in_features: int, out_features: int, num_grids: int = 8, grid_min: float = -2.5, grid_max: float = 2.5):
        super().__init__()
        self.norm = nn.LayerNorm(in_features)
        self.base_linear = nn.Linear(in_features, out_features)
        self.register_buffer("grid", torch.linspace(grid_min, grid_max, num_grids))
        self.inv_sigma = float(num_grids - 1) / (grid_max - grid_min)
        self.spline_weight = nn.Parameter(torch.empty(out_features, in_features * num_grids))
        nn.init.normal_(self.spline_weight, mean=0.0, std=0.02 / math.sqrt(in_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_n = self.norm(x)
        base_out = self.base_linear(F.silu(x_n))
        # RBF basis: (B, in_features, num_grids)
        diff = (x_n.unsqueeze(-1) - self.grid) * self.inv_sigma
        basis = torch.exp(-diff * diff).reshape(x.shape[0], -1)
        spline_out = F.linear(basis, self.spline_weight)
        return base_out + spline_out


class HierarchicalOutputHead(nn.Module):
    """4-level crystallographic hierarchy heads: CS(7), Centering(5), Extinction(112), SG(230) + L2 embedding."""

    def __init__(self, in_dim: int, emb_dim: int = 256, num_ext: int = 112, use_kan: bool = False, drop: float = 0.2):
        super().__init__()
        self.proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(drop),
            nn.Linear(in_dim, emb_dim),
            nn.GELU(),
        )
        self.drop = nn.Dropout(drop)
        self.head_cs = nn.Linear(emb_dim, 7)
        self.head_cent = nn.Linear(emb_dim, 5)
        self.head_ext = nn.Linear(emb_dim, num_ext)
        if use_kan:
            self.head_sg = RBFKANLinear(emb_dim, 230, num_grids=8)
        else:
            self.head_sg = nn.Linear(emb_dim, 230)

    def forward(self, feat: torch.Tensor, aux: dict = None) -> dict:
        emb = self.proj(feat)
        h = self.drop(emb)
        out = {
            "sg_logits": self.head_sg(h),
            "cs_logits": self.head_cs(h),
            "cent_logits": self.head_cent(h),
            "ext_logits": self.head_ext(h),
            "emb": F.normalize(emb.float(), dim=-1),
        }
        if aux is not None:
            out.update(aux)
        return out


# ============================================================================
# M1: AlphaConvNeXt1D (AlphaDiffract, npj Comput. Mater. 2026)
# ============================================================================
class AlphaConvNeXt1D(nn.Module):
    def __init__(self, seq_len=2048, use_physics_fe=False, num_ext=112, drop=0.15):
        super().__init__()
        self.fe = PhysicsFrontEnd(seq_len=seq_len, use_fft=use_physics_fe, use_coord=use_physics_fe)
        dims = [96, 160, 256, 384]
        depths = [2, 2, 3, 2]
        self.stem = nn.Sequential(
            nn.Conv1d(self.fe.out_channels, dims[0], kernel_size=15, stride=4, padding=7),
            LayerNorm1d(dims[0]),
            nn.GELU(),
        )
        stages = []
        for s_idx in range(4):
            blocks = [ConvNeXtBlock1D(dims[s_idx], kernel_size=7, expand=4, drop=drop) for _ in range(depths[s_idx])]
            if s_idx < 3:
                blocks.append(
                    nn.Sequential(
                        LayerNorm1d(dims[s_idx]),
                        nn.Conv1d(dims[s_idx], dims[s_idx + 1], kernel_size=2, stride=2),
                    )
                )
            stages.append(nn.Sequential(*blocks))
        self.stages = nn.ModuleList(stages)
        self.readout = SpatialPyramidReadout1D(dims[-1], num_bins=16, out_dim=768)
        self.head = HierarchicalOutputHead(768, emb_dim=512, num_ext=num_ext, use_kan=False, drop=0.25)

    def forward(self, q_spec: torch.Tensor, peak_tokens: torch.Tensor = None) -> dict:
        x = self.fe(q_spec)
        x = self.stem(x)
        for st in self.stages:
            x = st(x)
        seq = x.transpose(1, 2)  # (B, L', C)
        feat = self.readout(seq)
        return self.head(feat)


# ============================================================================
# M2: SpecMambaNet (XRDMamba, CIKM 2024 — upgraded to Bidirectional Mamba)
# ============================================================================
class SpecMambaNet(nn.Module):
    def __init__(self, seq_len=2048, num_ext=112, d_model=256, n_layers=4, drop=0.15):
        super().__init__()
        self.fe = PhysicsFrontEnd(seq_len=seq_len, use_fft=False, use_coord=True)
        self.stem = nn.Sequential(
            MultiScaleStem1D(self.fe.out_channels, 128, stride=4),        # 512
            nn.Conv1d(128, 192, kernel_size=5, stride=2, padding=2),      # 256
            LayerNorm1d(192),
            nn.GELU(),
            nn.Conv1d(192, d_model, kernel_size=5, stride=2, padding=2),  # 128
            LayerNorm1d(d_model),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([BiMambaBlock(d_model=d_model, d_state=16, d_conv=4, expand=2, drop=drop) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.readout = SpatialPyramidReadout1D(d_model, num_bins=16, out_dim=768)
        self.head = HierarchicalOutputHead(768, emb_dim=512, num_ext=num_ext, use_kan=False, drop=0.25)

    def forward(self, q_spec: torch.Tensor, peak_tokens: torch.Tensor = None) -> dict:
        x = self.fe(q_spec)
        x = self.stem(x).transpose(1, 2)  # (B, 256, D)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        feat = self.readout(x)
        return self.head(feat)


# ============================================================================
# M3: PhysFFTTransformer (XQueryer, NSR 2025 + NIST 2026 Physics Transformer)
# ============================================================================
class PhysFFTTransformer(nn.Module):
    def __init__(self, seq_len=2048, num_ext=112, d_model=256, n_heads=8, n_layers=6, drop=0.15):
        super().__init__()
        self.fe = PhysicsFrontEnd(seq_len=seq_len, use_fft=True, use_coord=True)
        self.tokenizer = nn.Sequential(
            MultiScaleStem1D(self.fe.out_channels, 128, stride=4),
            nn.Conv1d(128, d_model, kernel_size=5, stride=2, padding=2),
            LayerNorm1d(d_model),
            nn.GELU(),
        )
        n_tokens = seq_len // 8
        # Physics-aware positional encoding initialized from reciprocal-space q + q^2
        q_tok = torch.linspace(Q_MIN, Q_MAX, n_tokens, dtype=torch.float32)
        q_feats = torch.stack([(q_tok - Q_MIN) / (Q_MAX - Q_MIN), (q_tok ** 2 - Q_MIN ** 2) / (Q_MAX ** 2 - Q_MIN ** 2)], dim=-1)
        self.register_buffer("q_tok_feats", q_feats.unsqueeze(0), persistent=False)
        self.phys_pos_mlp = nn.Sequential(nn.Linear(2, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.abs_pos = nn.Parameter(torch.randn(1, n_tokens, d_model) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=drop,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.readout = SpatialPyramidReadout1D(d_model, num_bins=16, out_dim=768)
        self.head = HierarchicalOutputHead(768, emb_dim=512, num_ext=num_ext, use_kan=False, drop=0.25)

    def forward(self, q_spec: torch.Tensor, peak_tokens: torch.Tensor = None) -> dict:
        x = self.fe(q_spec)
        toks = self.tokenizer(x).transpose(1, 2)  # (B, 256, D)
        pos = self.abs_pos + self.phys_pos_mlp(self.q_tok_feats.to(toks.dtype))
        toks = self.encoder(toks + pos)
        toks = self.norm(toks)
        feat = self.readout(toks)
        return self.head(feat)


# ============================================================================
# M4: DualRegionKANNet (XCCP, npj Comput. Mater. 2026)
# ============================================================================
class DualRegionKANNet(nn.Module):
    """Low-q (large d-spacing) + Wide-q dual-expert ConvNeXt encoder with RBF-KAN head."""

    def __init__(self, seq_len=2048, num_ext=112, drop=0.15):
        super().__init__()
        self.low_q_bins = seq_len // 3  # q in [0.0566, 0.41], d >= 2.42 A (low-angle / superlattice)
        self.fe_wide = PhysicsFrontEnd(seq_len=seq_len, use_fft=True, use_coord=True)
        self.fe_low = PhysicsFrontEnd(seq_len=self.low_q_bins, use_fft=False, use_coord=True)

        # Expert 1: Wide-q full-pattern ConvNeXt
        self.wide_enc = nn.Sequential(
            MultiScaleStem1D(self.fe_wide.out_channels, 96, stride=4),
            ConvNeXtBlock1D(96, 7, 4, drop), ConvNeXtBlock1D(96, 7, 4, drop),
            nn.Conv1d(96, 192, 2, 2), LayerNorm1d(192),
            ConvNeXtBlock1D(192, 7, 4, drop), ConvNeXtBlock1D(192, 7, 4, drop),
            nn.Conv1d(192, 320, 2, 2), LayerNorm1d(320),
            ConvNeXtBlock1D(320, 7, 4, drop), ConvNeXtBlock1D(320, 7, 4, drop),
        )
        # Expert 2: Low-q high-resolution ConvNeXt
        self.low_enc = nn.Sequential(
            MultiScaleStem1D(self.fe_low.out_channels, 64, stride=2),
            ConvNeXtBlock1D(64, 7, 4, drop),
            nn.Conv1d(64, 128, 2, 2), LayerNorm1d(128),
            ConvNeXtBlock1D(128, 7, 4, drop),
            nn.Conv1d(128, 192, 2, 2), LayerNorm1d(192),
            ConvNeXtBlock1D(192, 7, 4, drop),
        )
        self.wide_readout = SpatialPyramidReadout1D(320, num_bins=16, out_dim=512)
        self.low_readout = SpatialPyramidReadout1D(192, num_bins=12, out_dim=256)
        self.head = HierarchicalOutputHead(768, emb_dim=512, num_ext=num_ext, use_kan=True, drop=0.25)

    def forward(self, q_spec: torch.Tensor, peak_tokens: torch.Tensor = None) -> dict:
        xw = self.wide_enc(self.fe_wide(q_spec)).transpose(1, 2)
        xl = self.low_enc(self.fe_low(q_spec[:, : self.low_q_bins])).transpose(1, 2)
        fw = self.wide_readout(xw)
        fl = self.low_readout(xl)
        return self.head(torch.cat([fw, fl], dim=-1))


# ============================================================================
# M5: HybridConvMamba (Physics Front-End + ConvNeXt-1D + Bidirectional Mamba)
# ============================================================================
class HybridConvMamba(nn.Module):
    def __init__(self, seq_len=2048, num_ext=112, d_model=256, mamba_layers=3, use_kan=False, drop=0.15, with_head=True):
        super().__init__()
        self.fe = PhysicsFrontEnd(seq_len=seq_len, use_fft=True, use_coord=True)
        self.conv_stages = nn.Sequential(
            MultiScaleStem1D(self.fe.out_channels, 96, stride=4),   # 512
            ConvNeXtBlock1D(96, 7, 4, drop),
            ConvNeXtBlock1D(96, 7, 4, drop),
            LayerNorm1d(96),
            nn.Conv1d(96, 160, kernel_size=2, stride=2),            # 256
            ConvNeXtBlock1D(160, 7, 4, drop),
            ConvNeXtBlock1D(160, 7, 4, drop),
            LayerNorm1d(160),
            nn.Conv1d(160, d_model, kernel_size=2, stride=2),       # 128
            ConvNeXtBlock1D(d_model, 7, 4, drop),
            ConvNeXtBlock1D(d_model, 7, 4, drop),
        )
        self.mamba_blocks = nn.ModuleList(
            [BiMambaBlock(d_model=d_model, d_state=16, d_conv=4, expand=2, drop=drop) for _ in range(mamba_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.with_head = with_head
        if with_head:
            self.readout = SpatialPyramidReadout1D(d_model, num_bins=16, out_dim=768)
            self.head = HierarchicalOutputHead(768, emb_dim=512, num_ext=num_ext, use_kan=use_kan, drop=0.25)

    def encode_tokens(self, q_spec: torch.Tensor) -> torch.Tensor:
        x = self.fe(q_spec)
        x = self.conv_stages(x).transpose(1, 2)  # (B, 128, D)
        for blk in self.mamba_blocks:
            x = blk(x)
        return self.norm(x)

    def forward(self, q_spec: torch.Tensor, peak_tokens: torch.Tensor = None) -> dict:
        toks = self.encode_tokens(q_spec)
        feat = self.readout(toks)
        return self.head(feat)


# ============================================================================
# M6: RecipDualFusion (Dual-Stream: HybridConvMamba + Bragg Peak Ratio Tokens
#                      + Bidirectional Cross-Attention + Bounded Residual Gate
#                      + RBF-KAN Hierarchical Head)
# ============================================================================
class RecipDualFusion(nn.Module):
    def __init__(self, seq_len=2048, num_ext=112, d_model=256, mamba_layers=3, drop=0.15):
        super().__init__()
        self.spec_encoder = HybridConvMamba(
            seq_len=seq_len, num_ext=num_ext, d_model=d_model, mamba_layers=mamba_layers, use_kan=False, drop=drop, with_head=False
        )
        self.peak_embed = nn.Sequential(
            nn.Linear(PEAK_FEAT_DIM, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        peak_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=8, dim_feedforward=d_model * 2,
            dropout=drop, activation="gelu", batch_first=True, norm_first=True,
        )
        self.peak_encoder = nn.TransformerEncoder(peak_layer, num_layers=2)

        self.cross_s2p = nn.MultiheadAttention(d_model, num_heads=8, dropout=drop, batch_first=True)
        self.cross_p2s = nn.MultiheadAttention(d_model, num_heads=8, dropout=drop, batch_first=True)
        self.norm_s = nn.LayerNorm(d_model)
        self.norm_p = nn.LayerNorm(d_model)

        self.spec_readout = SpatialPyramidReadout1D(d_model, num_bins=16, out_dim=512)
        self.peak_pool = AttentionPool1D(d_model)
        self.peak_proj = nn.Sequential(nn.LayerNorm(d_model * 2), nn.Linear(d_model * 2, 512), nn.GELU())

        # Channel-wise bounded residual gate in [0.1, 0.9] (immune to dead-gate collapse)
        self.gate_net = nn.Sequential(
            nn.Linear(1024, 256),
            nn.GELU(),
            nn.Linear(256, 512),
        )
        self.head = HierarchicalOutputHead(512, emb_dim=512, num_ext=num_ext, use_kan=True, drop=0.25)

    def forward(self, q_spec: torch.Tensor, peak_tokens: torch.Tensor) -> dict:
        h_spec = self.spec_encoder.encode_tokens(q_spec)  # (B, 128, D)

        valid_mask = peak_tokens[:, :, 5] > 1e-6  # (B, 32)
        all_empty = ~valid_mask.any(dim=1)
        if all_empty.any():
            valid_mask = valid_mask.clone()
            valid_mask[all_empty, 0] = True
        key_pad_mask = ~valid_mask

        h_peak = self.peak_embed(peak_tokens)
        h_peak = self.peak_encoder(h_peak, src_key_padding_mask=key_pad_mask)

        s_ctx, _ = self.cross_s2p(h_spec, h_peak, h_peak, key_padding_mask=key_pad_mask, need_weights=False)
        p_ctx, _ = self.cross_p2s(h_peak, h_spec, h_spec, need_weights=False)
        h_spec_f = self.norm_s(h_spec + s_ctx)
        h_peak_f = self.norm_p(h_peak + p_ctx)

        v_spec = self.spec_readout(h_spec_f)  # (B, 512)
        mask_f = valid_mask.unsqueeze(-1).to(h_peak_f.dtype)
        peak_mean = (h_peak_f * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        v_peak = self.peak_proj(torch.cat([peak_mean, self.peak_pool(h_peak_f, mask=valid_mask)], dim=-1))  # (B, 512)

        gate = 0.1 + 0.8 * torch.sigmoid(self.gate_net(torch.cat([v_spec, v_peak], dim=-1)))
        fused = gate * v_spec + (1.0 - gate) * v_peak
        return self.head(fused, aux={"gate_mean": gate.mean(dim=-1)})


MODEL_REGISTRY = {
    "m1_alphaconvnext_raw1ch": lambda num_ext=112: AlphaConvNeXt1D(use_physics_fe=False, num_ext=num_ext),
    "m1_alphaconvnext_phys6ch": lambda num_ext=112: AlphaConvNeXt1D(use_physics_fe=True, num_ext=num_ext),
    "m2_specmamba": lambda num_ext=112: SpecMambaNet(num_ext=num_ext),
    "m3_physfft_transformer": lambda num_ext=112: PhysFFTTransformer(num_ext=num_ext),
    "m4_dualregion_kan": lambda num_ext=112: DualRegionKANNet(num_ext=num_ext),
    "m5_hybrid_convmamba": lambda num_ext=112: HybridConvMamba(num_ext=num_ext, use_kan=False),
    "m6_recip_dualfusion": lambda num_ext=112: RecipDualFusion(num_ext=num_ext),
}


def build_candidate_model(model_key: str, num_ext: int = 112) -> nn.Module:
    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model_key={model_key}. Available: {list(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[model_key](num_ext=num_ext)
