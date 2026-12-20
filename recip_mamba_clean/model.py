import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from mamba_ssm import Mamba

from xrd_bench.data_prep import Q_MAX, Q_MIN


def morphological_tophat_1d(spec: torch.Tensor, kernel_size: int) -> torch.Tensor:
    """
    Differentiable 1D Morphological Top-Hat baseline stripping (rolling-ball opening).
    Removes smooth amorphous/fluorescence backgrounds while preserving exact Bragg peak
    positions and sharp experimental doublet widths.
    """
    spec_fp32 = spec.float().unsqueeze(1)
    pad = kernel_size // 2
    eroded = -F.max_pool1d(-spec_fp32, kernel_size=kernel_size, stride=1, padding=pad)
    opening = F.max_pool1d(eroded, kernel_size=kernel_size, stride=1, padding=pad)
    tophat = (spec_fp32 - opening).clamp(min=0.0)
    peak_max = tophat.amax(dim=-1, keepdim=True).clamp(min=1e-4)
    return (tophat / peak_max).squeeze(1).to(spec.dtype)


class LayerNorm1d(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.layer_norm = nn.LayerNorm(num_channels, eps=eps)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.layer_norm(feat.transpose(1, 2)).transpose(1, 2)


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return feat
        keep_prob = 1.0 - self.drop_prob
        shape = (feat.shape[0],) + (1,) * (feat.ndim - 1)
        rand_mask = torch.empty(shape, dtype=feat.dtype, device=feat.device).bernoulli_(keep_prob)
        return feat.div(keep_prob) * rand_mask


class RecipCleanFrontEnd(nn.Module):
    """
    Streamlined unified reciprocal-space front-end:
      - Raw normalized intensity I(q) on unified q = 1/d in [Q_MIN, Q_MAX]
      - Optional 1D Morphological Top-Hat background-stripped intensity I_tophat(q)
      - Configurable coordinate channels: 'q_q2' ([q, q^2]), 'q' ([q]), or 'none' ([])
    """

    def __init__(self, seq_len: int = 4096, use_tophat: bool = True, coord_mode: str = "q_q2"):
        super().__init__()
        if coord_mode not in ("q_q2", "q", "none"):
            raise ValueError(f"Unsupported coord_mode={coord_mode!r}; expected 'q_q2', 'q', or 'none'.")
        self.seq_len = seq_len
        self.use_tophat = use_tophat
        self.coord_mode = coord_mode
        self.tophat_kernel = max(33, (seq_len // 32) | 1)

        q_vals = torch.linspace(Q_MIN, Q_MAX, seq_len, dtype=torch.float32)
        q_norm = (q_vals - Q_MIN) / (Q_MAX - Q_MIN)
        q_sq_norm = (q_vals * q_vals - Q_MIN * Q_MIN) / (Q_MAX * Q_MAX - Q_MIN * Q_MIN)
        self.register_buffer("q_norm", q_norm.view(1, 1, seq_len), persistent=False)
        self.register_buffer("q_sq_norm", q_sq_norm.view(1, 1, seq_len), persistent=False)

        coord_channels = {"q_q2": 2, "q": 1, "none": 0}[coord_mode]
        self.out_channels = 1 + (1 if use_tophat else 0) + coord_channels

    def forward(self, q_spec: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = q_spec.shape
        if seq_len != self.seq_len:
            q_spec = F.interpolate(
                q_spec.unsqueeze(1), size=self.seq_len, mode="linear", align_corners=False
            ).squeeze(1)

        channels = [q_spec.unsqueeze(1)]
        if self.use_tophat:
            channels.append(morphological_tophat_1d(q_spec, self.tophat_kernel).unsqueeze(1))
        if self.coord_mode in ("q", "q_q2"):
            channels.append(self.q_norm.expand(batch_size, -1, -1).to(q_spec.dtype))
        if self.coord_mode == "q_q2":
            channels.append(self.q_sq_norm.expand(batch_size, -1, -1).to(q_spec.dtype))
        return torch.cat(channels, dim=1)


class MultiScaleStem1D(nn.Module):
    """Parallel multi-scale 1D convolutions preserving both sharp single peaks and broadened peak clusters."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 4):
        super().__init__()
        branch_ch = out_ch // 4
        rem_ch = out_ch - 3 * branch_ch
        self.branch_k3 = nn.Conv1d(in_ch, branch_ch, kernel_size=3, stride=stride, padding=1)
        self.branch_k7 = nn.Conv1d(in_ch, branch_ch, kernel_size=7, stride=stride, padding=3)
        self.branch_k15 = nn.Conv1d(in_ch, branch_ch, kernel_size=15, stride=stride, padding=7)
        self.branch_k31 = nn.Conv1d(in_ch, rem_ch, kernel_size=31, stride=stride, padding=15)
        self.norm = LayerNorm1d(out_ch)
        self.act = nn.GELU()

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        merged = torch.cat(
            [self.branch_k3(feat), self.branch_k7(feat), self.branch_k15(feat), self.branch_k31(feat)],
            dim=1,
        )
        return self.act(self.norm(merged))


class ConvNeXtBlock1D(nn.Module):
    """Local Bragg peak-profile encoder block."""

    def __init__(self, dim: int, kernel_size: int = 7, expand: int = 4, drop: float = 0.15):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, dim * expand)
        self.act = nn.GELU()
        self.drop = nn.Dropout(drop)
        self.pwconv2 = nn.Linear(dim * expand, dim)
        self.gamma = nn.Parameter(1e-2 * torch.ones(dim))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        residual = feat
        hidden = self.dwconv(feat).transpose(1, 2)
        hidden = self.pwconv2(self.drop(self.act(self.pwconv1(self.norm(hidden)))))
        hidden = (self.gamma * hidden).transpose(1, 2)
        return residual + hidden


class BiMambaBlock(nn.Module):
    """Bidirectional CUDA Mamba block + FFN for O(L) global reciprocal peak-ratio and extinction modeling."""

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2, drop: float = 0.15):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.mamba_fwd = Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.mamba_bwd = Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.merge = nn.Linear(d_model * 2, d_model)
        self.drop1 = nn.Dropout(drop)

        self.norm2 = nn.LayerNorm(d_model)
        hidden_dim = int(d_model * 2.5)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(drop),
        )

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        normed = self.norm1(seq)
        fwd_out = self.mamba_fwd(normed)
        bwd_out = torch.flip(self.mamba_bwd(torch.flip(normed, dims=[1])), dims=[1])
        seq = seq + self.drop1(self.merge(torch.cat([fwd_out, bwd_out], dim=-1)))
        seq = seq + self.ffn(self.norm2(seq))
        return seq


class AttentionPool1D(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.scorer = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Linear(dim // 2, 1),
        )

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        weights = F.softmax(self.scorer(seq).squeeze(-1), dim=-1).unsqueeze(-1)
        return torch.sum(seq * weights, dim=1)


class SpatialPyramidReadout1D(nn.Module):
    """
    Position-preserving reciprocal-space readout:
      - Ordered K-bin spatial flattening (retains absolute q locations)
      - Attention pooling (focuses on diagnostic Bragg reflections)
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
        binned = F.adaptive_avg_pool1d(self.bin_reduce(seq.transpose(1, 2)), self.num_bins).flatten(1)
        attn = self.attn_pool(seq)
        return self.proj(torch.cat([binned, attn], dim=-1))


class RecipCleanHead(nn.Module):
    """
    Minimalist crystallographic classifier head (NO RBF-KAN, NO Centering head, NO SupCon projection):
      - hier_mode='aux_heads': Linear SG(230) + Linear CS(7) + Linear Ext(112)
      - hier_mode='marginal' : Linear SG(230) ONLY; CS(7) & Ext(112) probabilities are computed via
                               exact crystallographic marginalization in RecipCleanLoss (100% consistent)
      - hier_mode='none'     : Linear SG(230) ONLY
    """

    def __init__(self, in_dim: int, emb_dim: int = 512, num_ext: int = 112, hier_mode: str = "aux_heads", drop: float = 0.25):
        super().__init__()
        if hier_mode not in ("aux_heads", "marginal", "none"):
            raise ValueError(f"Unsupported hier_mode={hier_mode!r}; expected 'aux_heads', 'marginal', or 'none'.")
        self.hier_mode = hier_mode
        self.shared = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(drop),
            nn.Linear(in_dim, emb_dim),
            nn.GELU(),
            nn.LayerNorm(emb_dim),
            nn.Dropout(drop * 0.5),
        )
        self.sg_head = nn.Linear(emb_dim, 230)
        if hier_mode == "aux_heads":
            self.cs_head = nn.Linear(emb_dim, 7)
            self.ext_head = nn.Linear(emb_dim, num_ext)
        else:
            self.cs_head = None
            self.ext_head = None

    def forward(self, feat: torch.Tensor) -> dict:
        hidden = self.shared(feat)
        outputs = {"sg_logits": self.sg_head(hidden)}
        if self.cs_head is not None:
            outputs["cs_logits"] = self.cs_head(hidden)
            outputs["ext_logits"] = self.ext_head(hidden)
        return outputs


class RecipMambaClean(nn.Module):
    """
    Streamlined RecipMamba-Clean architecture focused on 3 sharp physics-driven pillars:
      1. Unified high-resolution reciprocal-space q=1/d front-end (Top-Hat + configurable coordinates)
      2. Local peak-profile encoder (MultiScaleStem + 2 ConvNeXt-1D) + 4 BiMamba + SpatialPyramidReadout1D
      3. Pure linear SG(230) head with strictly SG + CS(7) + Ext(112) crystallographic supervision
    """

    def __init__(
        self,
        seq_len: int = 4096,
        num_ext: int = 112,
        d_model: int = 256,
        n_layers: int = 4,
        use_tophat: bool = True,
        coord_mode: str = "q_q2",
        hier_mode: str = "aux_heads",
        drop: float = 0.15,
        drop_path: float = 0.12,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.hier_mode = hier_mode
        self.front_end = RecipCleanFrontEnd(seq_len=seq_len, use_tophat=use_tophat, coord_mode=coord_mode)

        self.stem = MultiScaleStem1D(self.front_end.out_channels, 128, stride=4)
        self.local_stage1 = nn.Sequential(
            ConvNeXtBlock1D(128, kernel_size=7, expand=4, drop=drop),
            LayerNorm1d(128),
            nn.Conv1d(128, 192, kernel_size=4, stride=2, padding=1),
            LayerNorm1d(192),
            nn.GELU(),
        )
        self.local_stage2 = nn.Sequential(
            ConvNeXtBlock1D(192, kernel_size=7, expand=4, drop=drop),
            LayerNorm1d(192),
            nn.Conv1d(192, d_model, kernel_size=4, stride=2, padding=1),
            LayerNorm1d(d_model),
            nn.GELU(),
        )

        drop_rates = [drop_path * idx / max(1, n_layers - 1) for idx in range(n_layers)]
        self.mamba_blocks = nn.ModuleList(
            [BiMambaBlock(d_model=d_model, d_state=16, d_conv=4, expand=2, drop=drop) for _ in range(n_layers)]
        )
        self.drop_paths = nn.ModuleList([DropPath(rate) for rate in drop_rates])
        self.norm = nn.LayerNorm(d_model)

        self.readout = SpatialPyramidReadout1D(d_model, num_bins=16, out_dim=768)
        self.head = RecipCleanHead(768, emb_dim=512, num_ext=num_ext, hier_mode=hier_mode, drop=0.25)

    def forward(self, q_spec: torch.Tensor) -> dict:
        feat = self.front_end(q_spec)
        feat = self.stem(feat)
        feat = self.local_stage1(feat)
        feat = self.local_stage2(feat)
        seq = feat.transpose(1, 2)
        for block, drop_path_layer in zip(self.mamba_blocks, self.drop_paths):
            seq = seq + drop_path_layer(block(seq) - seq)
        seq = self.norm(seq)
        pooled = self.readout(seq)
        return self.head(pooled)


@torch.no_grad()
def gpu_physics_xrd_augment(q_spec: torch.Tensor, is_sim: bool = True) -> torch.Tensor:
    """
    GPU-vectorized physics-preserving powder XRD augmentation:
      1. Isotropic lattice strain scaling around q=0 (preserves exact q_i/q_j symmetry ratios)
      2. Small goniometer zero-shift delta_q
      3. Preferred orientation (texture) envelope + intensity power gamma
      4. Sim-to-Real domain randomization: random Top-Hat baseline stripping, amorphous background,
         Poisson-Gaussian noise, and high-q angular cutoff
    """
    batch_size, seq_len = q_spec.shape
    device = q_spec.device
    spec_f = q_spec.float()

    q_grid = torch.linspace(Q_MIN, Q_MAX, seq_len, device=device, dtype=torch.float32).view(1, seq_len)
    if is_sim:
        do_scale = (torch.rand(batch_size, 1, device=device) < 0.55).float()
        scale = 1.0 + do_scale * (torch.rand(batch_size, 1, device=device) * 0.09 - 0.045)
        do_shift = (torch.rand(batch_size, 1, device=device) < 0.45).float()
        shift = do_shift * (torch.rand(batch_size, 1, device=device) * 0.005 - 0.0025)
    else:
        do_scale = (torch.rand(batch_size, 1, device=device) < 0.50).float()
        scale = 1.0 + do_scale * (torch.rand(batch_size, 1, device=device) * 0.03 - 0.015)
        do_shift = (torch.rand(batch_size, 1, device=device) < 0.50).float()
        shift = do_shift * (torch.rand(batch_size, 1, device=device) * 0.003 - 0.0015)

    q_src = q_grid * scale + shift
    u_norm = 2.0 * (q_src - Q_MIN) / (Q_MAX - Q_MIN) - 1.0
    sample_grid = torch.stack([u_norm, torch.zeros_like(u_norm)], dim=-1).unsqueeze(1)
    spec_f = F.grid_sample(
        spec_f.view(batch_size, 1, 1, seq_len),
        sample_grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    ).view(batch_size, seq_len)

    unit_axis = torch.linspace(0.0, 1.0, seq_len, device=device, dtype=torch.float32).view(1, seq_len)
    do_texture = (torch.rand(batch_size, 1, device=device) < 0.50).float()
    tex_amp = 0.25 if is_sim else 0.18
    coeff1 = (torch.rand(batch_size, 1, device=device) * 2.0 - 1.0) * tex_amp
    coeff2 = (torch.rand(batch_size, 1, device=device) * 2.0 - 1.0) * tex_amp
    envelope = (
        1.0 + do_texture * (coeff1 * torch.cos(math.pi * unit_axis) + coeff2 * torch.sin(2.0 * math.pi * unit_axis))
    ).clamp(0.55, 1.45)
    spec_f = (spec_f * envelope).clamp(min=0.0)

    do_gamma = (torch.rand(batch_size, 1, device=device) < 0.45).float()
    gamma = 1.0 + do_gamma * (torch.rand(batch_size, 1, device=device) * 0.50 - 0.22)
    spec_f = spec_f.clamp(min=1e-6).pow(gamma)

    if is_sim:
        do_strip = (torch.rand(batch_size, 1, device=device) < 0.45).float()
        if do_strip.any():
            tophat_k = max(33, (seq_len // 32) | 1)
            stripped = morphological_tophat_1d(spec_f, tophat_k)
            blend = (0.55 + 0.45 * torch.rand(batch_size, 1, device=device)) * do_strip
            spec_f = (1.0 - blend) * spec_f + blend * stripped

        do_bg = (torch.rand(batch_size, 1, device=device) < 0.35).float()
        bg_level = torch.rand(batch_size, 1, device=device) * 0.08 * do_bg
        bg_slope = (torch.rand(batch_size, 1, device=device) * 2.0 - 1.0) * 0.05 * do_bg
        bg_center = 0.15 + 0.50 * torch.rand(batch_size, 1, device=device)
        bg_bump = torch.exp(-((unit_axis - bg_center) ** 2) / 0.04) * (
            torch.rand(batch_size, 1, device=device) * 0.08 * do_bg
        )
        spec_f = (spec_f + bg_level + bg_slope * (unit_axis - 0.5) + bg_bump).clamp(min=0.0)

        do_noise = (torch.rand(batch_size, 1, device=device) < 0.45).float()
        sigma = (0.003 + 0.020 * torch.rand(batch_size, 1, device=device)) * do_noise
        noise = torch.randn_like(spec_f) * sigma * (0.35 + 0.65 * torch.sqrt(spec_f.clamp(min=0.0)))
        spec_f = (spec_f + noise).clamp(min=0.0)

        do_cut = (torch.rand(batch_size, 1, device=device) < 0.25).float()
        if do_cut.any():
            q_cut = 0.84 + 0.14 * torch.rand(batch_size, 1, device=device)
            cut_mask = (q_grid > q_cut) & (do_cut > 0.5)
            spec_f = spec_f.masked_fill(cut_mask, 0.0)
    else:
        do_noise = (torch.rand(batch_size, 1, device=device) < 0.50).float()
        sigma = (0.002 + 0.012 * torch.rand(batch_size, 1, device=device)) * do_noise
        spec_f = (spec_f + torch.randn_like(spec_f) * sigma).clamp(min=0.0)

    spec_min = spec_f.amin(dim=1, keepdim=True)
    spec_max = spec_f.amax(dim=1, keepdim=True)
    denom = (spec_max - spec_min).clamp(min=1e-6)
    return ((spec_f - spec_min) / denom).to(q_spec.dtype)
