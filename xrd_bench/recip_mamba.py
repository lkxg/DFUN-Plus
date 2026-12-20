import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Sampler

from xrd_bench.data_prep import Q_MAX, Q_MIN
from xrd_bench.losses import HierarchicalXRDLoss
from xrd_bench.models import (
    BiMambaBlock,
    ConvNeXtBlock1D,
    LayerNorm1d,
    MultiScaleStem1D,
    RBFKANLinear,
    SpatialPyramidReadout1D,
)


def morphological_tophat_1d(x: torch.Tensor, kernel_size: int) -> torch.Tensor:
    """
    Differentiable 1D Morphological Top-Hat baseline stripping (rolling-ball opening).
    Strips smooth amorphous/fluorescence backgrounds across sim/opXRD/RRUFF while
    preserving exact Bragg peak locations and widths.
    """
    x_f = x.float().unsqueeze(1)
    pad = kernel_size // 2
    eroded = -F.max_pool1d(-x_f, kernel_size=kernel_size, stride=1, padding=pad)
    opening = F.max_pool1d(eroded, kernel_size=kernel_size, stride=1, padding=pad)
    tophat = (x_f - opening).clamp(min=0.0)
    mx = tophat.amax(dim=-1, keepdim=True).clamp(min=1e-4)
    return (tophat / mx).squeeze(1).to(x.dtype)


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        rand = torch.empty(shape, dtype=x.dtype, device=x.device).bernoulli_(keep)
        return x.div(keep) * rand


class RecipPhysicsFrontEnd(nn.Module):
    """
    Clean reciprocal-space physical front-end:
      - Raw normalized intensity I(q)
      - Optional 1D Morphological Top-Hat background-stripped intensity I_tophat(q)
      - Explicit reciprocal-space coordinates q_norm and q_sq_norm (proportional to sin^2(theta))
    Strictly avoids lossy low-pass FFT truncation that blurs sharp experimental doublets.
    """

    def __init__(self, seq_len: int = 4096, use_tophat: bool = True, use_coord: bool = True):
        super().__init__()
        self.seq_len = seq_len
        self.use_tophat = use_tophat
        self.use_coord = use_coord
        self.tophat_k = max(33, (seq_len // 32) | 1)

        q_vals = torch.linspace(Q_MIN, Q_MAX, seq_len, dtype=torch.float32)
        q_norm = (q_vals - Q_MIN) / (Q_MAX - Q_MIN)
        q_sq_norm = (q_vals * q_vals - Q_MIN * Q_MIN) / (Q_MAX * Q_MAX - Q_MIN * Q_MIN)
        self.register_buffer("q_norm", q_norm.view(1, 1, seq_len), persistent=False)
        self.register_buffer("q_sq_norm", q_sq_norm.view(1, 1, seq_len), persistent=False)
        self.out_channels = 1 + (1 if use_tophat else 0) + (2 if use_coord else 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = x.shape
        if seq_len != self.seq_len:
            x = F.interpolate(x.unsqueeze(1), size=self.seq_len, mode="linear", align_corners=False).squeeze(1)
        chans = [x.unsqueeze(1)]
        if self.use_tophat:
            chans.append(morphological_tophat_1d(x, self.tophat_k).unsqueeze(1))
        if self.use_coord:
            chans.append(self.q_norm.expand(bsz, -1, -1).to(x.dtype))
            chans.append(self.q_sq_norm.expand(bsz, -1, -1).to(x.dtype))
        return torch.cat(chans, dim=1)


class RecipHierarchicalHead(nn.Module):
    """4-level crystallographic head (SG 230 + CS 7 + Centering 5 + Extinction 112) + Contrastive Projection."""

    def __init__(self, in_dim: int, emb_dim: int = 512, num_ext: int = 112, use_kan: bool = True, drop: float = 0.25):
        super().__init__()
        self.shared = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(drop),
            nn.Linear(in_dim, emb_dim),
            nn.GELU(),
            nn.LayerNorm(emb_dim),
            nn.Dropout(drop * 0.5),
        )
        self.sg_head = RBFKANLinear(emb_dim, 230, num_grids=8) if use_kan else nn.Linear(emb_dim, 230)
        self.cs_head = nn.Linear(emb_dim, 7)
        self.cent_head = nn.Linear(emb_dim, 5)
        self.ext_head = nn.Linear(emb_dim, num_ext)
        self.proj_head = nn.Sequential(
            nn.Linear(emb_dim, 256),
            nn.GELU(),
            nn.Linear(256, 128),
        )

    def forward(self, feat: torch.Tensor) -> dict:
        h = self.shared(feat)
        proj = F.normalize(self.proj_head(h).float(), dim=-1)
        return {
            "sg_logits": self.sg_head(h),
            "cs_logits": self.cs_head(h),
            "cent_logits": self.cent_head(h),
            "ext_logits": self.ext_head(h),
            "proj": proj,
        }


class RecipMamba(nn.Module):
    """
    Flagship RecipMamba architecture uniting the empirical winners of our 7-architecture benchmark:
      1. High-resolution unified reciprocal-space q=1/d front-end with Differentiable Top-Hat + [q, q^2]
      2. Multi-scale parallel stem + 2 ConvNeXt-1D local peak-profile stages (from M1/M2/M5)
      3. 4-layer Bidirectional Mamba backbone with stochastic depth (from M2/M5)
      4. SpatialPyramidReadout1D preserving absolute q coordinates
      5. Crystallographic 4-level RBF-KAN head (from M4) + 7-view Crystal SupCon projection head
    """

    def __init__(
        self,
        seq_len: int = 4096,
        num_ext: int = 112,
        d_model: int = 288,
        n_layers: int = 4,
        use_kan: bool = True,
        use_tophat: bool = True,
        drop: float = 0.15,
        drop_path: float = 0.12,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.fe = RecipPhysicsFrontEnd(seq_len=seq_len, use_tophat=use_tophat, use_coord=True)

        self.stem = MultiScaleStem1D(self.fe.out_channels, 128, stride=4)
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

        dpr = [drop_path * i / max(1, n_layers - 1) for i in range(n_layers)]
        self.mamba_blocks = nn.ModuleList(
            [BiMambaBlock(d_model=d_model, d_state=16, d_conv=4, expand=2, drop=drop) for _ in range(n_layers)]
        )
        self.drop_paths = nn.ModuleList([DropPath(p) for p in dpr])
        self.norm = nn.LayerNorm(d_model)

        self.readout = SpatialPyramidReadout1D(d_model, num_bins=16, out_dim=768)
        self.head = RecipHierarchicalHead(768, emb_dim=512, num_ext=num_ext, use_kan=use_kan, drop=0.25)

    def forward(self, q_spec: torch.Tensor) -> dict:
        x = self.fe(q_spec)
        x = self.stem(x)
        x = self.local_stage1(x)
        x = self.local_stage2(x)
        seq = x.transpose(1, 2)
        for blk, dp in zip(self.mamba_blocks, self.drop_paths):
            seq = seq + dp(blk(seq) - seq)
        seq = self.norm(seq)
        feat = self.readout(seq)
        return self.head(feat)


@torch.no_grad()
def gpu_physics_xrd_augment(x: torch.Tensor, is_sim: bool = True) -> torch.Tensor:
    """
    Fast GPU-vectorized physics-preserving powder XRD augmentation:
      1. Uniform isotropic lattice strain scaling around q=0 (preserves exact q_i/q_j symmetry ratios)
      2. Small goniometer zero-shift delta_q
      3. Preferred orientation (texture) smooth envelope + intensity power gamma
      4. Sim-to-Real domain randomization: random Top-Hat baseline stripping (opXRD-like),
         amorphous polynomial background + shot/Gaussian noise (RRUFF-like), and high-q truncation
    """
    bsz, seq_len = x.shape
    device = x.device
    xf = x.float()

    q_grid = torch.linspace(Q_MIN, Q_MAX, seq_len, device=device, dtype=torch.float32).view(1, seq_len)
    if is_sim:
        do_scale = (torch.rand(bsz, 1, device=device) < 0.55).float()
        scale = 1.0 + do_scale * (torch.rand(bsz, 1, device=device) * 0.09 - 0.045)
        do_shift = (torch.rand(bsz, 1, device=device) < 0.45).float()
        shift = do_shift * (torch.rand(bsz, 1, device=device) * 0.005 - 0.0025)
    else:
        do_scale = (torch.rand(bsz, 1, device=device) < 0.50).float()
        scale = 1.0 + do_scale * (torch.rand(bsz, 1, device=device) * 0.03 - 0.015)
        do_shift = (torch.rand(bsz, 1, device=device) < 0.50).float()
        shift = do_shift * (torch.rand(bsz, 1, device=device) * 0.003 - 0.0015)

    q_src = q_grid * scale + shift
    u_norm = 2.0 * (q_src - Q_MIN) / (Q_MAX - Q_MIN) - 1.0
    grid = torch.stack([u_norm, torch.zeros_like(u_norm)], dim=-1).unsqueeze(1)
    xf = F.grid_sample(
        xf.view(bsz, 1, 1, seq_len),
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    ).view(bsz, seq_len)

    t = torch.linspace(0.0, 1.0, seq_len, device=device, dtype=torch.float32).view(1, seq_len)
    do_tex = (torch.rand(bsz, 1, device=device) < 0.50).float()
    amp = 0.25 if is_sim else 0.18
    c1 = (torch.rand(bsz, 1, device=device) * 2.0 - 1.0) * amp
    c2 = (torch.rand(bsz, 1, device=device) * 2.0 - 1.0) * amp
    env = (1.0 + do_tex * (c1 * torch.cos(math.pi * t) + c2 * torch.sin(2.0 * math.pi * t))).clamp(0.55, 1.45)
    xf = (xf * env).clamp(min=0.0)

    do_gam = (torch.rand(bsz, 1, device=device) < 0.45).float()
    gamma = 1.0 + do_gam * (torch.rand(bsz, 1, device=device) * 0.50 - 0.22)
    xf = xf.clamp(min=1e-6).pow(gamma)

    if is_sim:
        do_strip = (torch.rand(bsz, 1, device=device) < 0.45).float()
        if do_strip.any():
            tophat_k = max(33, (seq_len // 32) | 1)
            th = morphological_tophat_1d(xf, tophat_k)
            alpha = (0.55 + 0.45 * torch.rand(bsz, 1, device=device)) * do_strip
            xf = (1.0 - alpha) * xf + alpha * th

        do_bg = (torch.rand(bsz, 1, device=device) < 0.35).float()
        bg_lvl = torch.rand(bsz, 1, device=device) * 0.08 * do_bg
        bg_slope = (torch.rand(bsz, 1, device=device) * 2.0 - 1.0) * 0.05 * do_bg
        bg_center = 0.15 + 0.50 * torch.rand(bsz, 1, device=device)
        bg_bump = torch.exp(-((t - bg_center) ** 2) / 0.04) * (torch.rand(bsz, 1, device=device) * 0.08 * do_bg)
        xf = (xf + bg_lvl + bg_slope * (t - 0.5) + bg_bump).clamp(min=0.0)

        do_noise = (torch.rand(bsz, 1, device=device) < 0.45).float()
        sigma = (0.003 + 0.020 * torch.rand(bsz, 1, device=device)) * do_noise
        noise = torch.randn_like(xf) * sigma * (0.35 + 0.65 * torch.sqrt(xf.clamp(min=0.0)))
        xf = (xf + noise).clamp(min=0.0)

        do_cut = (torch.rand(bsz, 1, device=device) < 0.25).float()
        if do_cut.any():
            q_cut = 0.84 + 0.14 * torch.rand(bsz, 1, device=device)
            cut_mask = (q_grid > q_cut) & (do_cut > 0.5)
            xf = xf.masked_fill(cut_mask, 0.0)
    else:
        do_noise = (torch.rand(bsz, 1, device=device) < 0.50).float()
        sigma = (0.002 + 0.012 * torch.rand(bsz, 1, device=device)) * do_noise
        xf = (xf + torch.randn_like(xf) * sigma).clamp(min=0.0)

    mn = xf.amin(dim=1, keepdim=True)
    mx = xf.amax(dim=1, keepdim=True)
    denom = (mx - mn).clamp(min=1e-6)
    return ((xf - mn) / denom).to(x.dtype)


class CrystalPairedBatchSampler(Sampler):
    """
    Zero-overhead 7-view crystal contrastive batch sampler:
    Each batch of size B consists of B/2 unique crystals (mpid), each appearing with
    2 distinct simulated views (2*k and 2*k+1), guaranteeing B/2 exact positive crystal pairs
    per step with identical epoch FLOPs to standard random batching.
    """

    def __init__(self, mpid_ids: np.ndarray, batch_size: int = 512, seed: int = 42):
        assert batch_size % 2 == 0
        self.batch_size = batch_size
        self.half_bs = batch_size // 2
        self.seed = seed
        self.epoch = 0

        order = np.argsort(mpid_ids, kind="mergesort")
        sorted_mpids = mpid_ids[order]
        _, starts, counts = np.unique(sorted_mpids, return_index=True, return_counts=True)
        self.order = order.astype(np.int64)
        self.starts = starts.astype(np.int64)
        self.counts = counts.astype(np.int64)
        self.n_crystals = len(starts)
        self.n_samples = len(mpid_ids)
        self.num_batches = self.n_samples // self.batch_size

    def __len__(self):
        return self.num_batches

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch * 1009)
        self.epoch += 1

        total_pairs_needed = self.num_batches * self.half_bs
        n_reps = (total_pairs_needed + self.n_crystals - 1) // self.n_crystals
        crystal_stream = [rng.permutation(self.n_crystals) for _ in range(n_reps)]
        crystal_stream = np.concatenate(crystal_stream)[:total_pairs_needed]

        c_starts = self.starts[crystal_stream]
        c_counts = self.counts[crystal_stream]
        # Fully vectorized distinct-pair selection (<5 ms for 260k pairs)
        off1 = (rng.random(total_pairs_needed) * c_counts).astype(np.int64)
        span = np.maximum(c_counts - 1, 1)
        step = 1 + (rng.random(total_pairs_needed) * span).astype(np.int64)
        off2 = np.where(c_counts >= 2, (off1 + step) % c_counts, off1)
        idx1 = self.order[c_starts + off1]
        idx2 = self.order[c_starts + off2]
        all_pairs = np.empty((total_pairs_needed, 2), dtype=np.int64)
        all_pairs[:, 0] = idx1
        all_pairs[:, 1] = idx2
        all_batches = all_pairs.reshape(self.num_batches, self.batch_size)

        for b in range(self.num_batches):
            yield all_batches[b].tolist()


class RecipMambaJointLoss(nn.Module):
    """
    Joint objective combining:
      1. Crystallographic Hierarchical Loss (Logit-Adjusted SG 230 FLS + CS 7 + Centering 5 + Ext 112 + GEMD)
      2. 7-View Crystal InfoNCE Contrastive Loss on paired crystal views inside each batch
    """

    def __init__(
        self,
        class_log_prior: torch.Tensor = None,
        tau_la: float = 0.25,
        w_con: float = 0.15,
        con_temp: float = 0.10,
        use_hierarchy: bool = True,
        use_topo: bool = True,
    ):
        super().__init__()
        self.hier_loss = HierarchicalXRDLoss(
            use_hierarchy=use_hierarchy,
            use_topo=use_topo,
            gamma=1.5,
            label_smoothing=0.1,
            w_cs=0.20,
            w_cent=0.15,
            w_ext=0.25,
            w_topo=0.10,
        )
        if class_log_prior is not None:
            self.register_buffer("class_log_prior", class_log_prior.float().view(1, -1))
        else:
            self.class_log_prior = None
        self.tau_la = float(tau_la)
        self.w_con = float(w_con)
        self.con_temp = float(con_temp)

    def crystal_infonce(self, proj: torch.Tensor, mpids: torch.Tensor) -> torch.Tensor:
        bsz = proj.shape[0]
        sim = torch.matmul(proj, proj.T) / self.con_temp
        eye = torch.eye(bsz, device=proj.device, dtype=torch.bool)
        sim = sim.masked_fill(eye, -1e9)
        pos_mask = (mpids.unsqueeze(0) == mpids.unsqueeze(1)) & (~eye)
        has_pos = pos_mask.any(dim=1)
        if not has_pos.any():
            return proj.sum() * 0.0
        log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
        pos_cnt = pos_mask.float().sum(dim=1).clamp(min=1.0)
        mean_log_pos = (log_prob * pos_mask.float()).sum(dim=1) / pos_cnt
        return -mean_log_pos[has_pos].mean()

    def forward(self, outputs: dict, sg_targets: torch.Tensor, mpids: torch.Tensor = None) -> torch.Tensor:
        out_for_loss = outputs
        if self.class_log_prior is not None and self.tau_la > 0.0:
            out_for_loss = dict(outputs)
            out_for_loss["sg_logits"] = outputs["sg_logits"].float() + self.tau_la * self.class_log_prior

        loss = self.hier_loss(out_for_loss, sg_targets)
        if self.w_con > 0.0 and mpids is not None and "proj" in outputs:
            loss = loss + self.w_con * self.crystal_infonce(outputs["proj"], mpids)
        return loss
