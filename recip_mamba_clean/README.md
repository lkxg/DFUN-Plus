# RecipMamba-Clean

Streamlined, reviewer-proof ablation and validation codebase for **RecipMamba** focused on 3 sharp physics-driven pillars:

1. **Unified Reciprocal-Space Front-End & Physics Augmentation** (`q = 1/d`, `L = 4096`, differentiable 1D Top-Hat baseline stripping, configurable `[q, q²]` / `[q]` / `none` coordinate channels, and GPU physics-preserving XRD augmentation).
2. **Local Peak-Profile Encoder + Bidirectional Mamba + Position-Preserving Readout** (`MultiScaleStem1D` + 2 `ConvNeXtBlock1D` + 4 `BiMambaBlock` + `SpatialPyramidReadout1D`).
3. **Conflict-Free 3-Level Crystallographic Objective (SG 230 + CS 7 + Ext 112 ONLY)**:
   - Pure **Linear** classifier head (removed `RBF-KAN`).
   - Pure **Logit-Adjusted Cross-Entropy (LA-CE)** (removed `Focal Loss + Label Smoothing` stacking, `ExpectedDist`, `Centering` head, and `7-View Crystal InfoNCE + CrystalPairedBatchSampler`).
   - Directly compares two clean hierarchy formulations:
     - `clean_aux_heads`: `Linear SG(230)` + `Linear CS(7)` + `Linear Ext(112)`.
     - `clean_marginal`: `Linear SG(230)` ONLY, with `CS(7)` and `Ext(112)` computed via exact log-space marginalization of the 230-class posterior (zero extra heads, guaranteed logical consistency).

## Usage

```bash
# 1. Run flagship clean candidates head-to-head against RecipMamba-Full (strict leak-free 745k + opXRD + RRUFF)
python3 -u -m recip_mamba_clean.run_clean_suite --variants clean_aux_heads clean_marginal

# 2. Run the full 7-variant clean ablation matrix (adds wo_coords, q_only, sg_only, wo_physaug, wo_tophat)
python3 -u -m recip_mamba_clean.run_clean_suite --variants all

# 3. Align winning clean variant on DFUN author-original 80/20 splits (opXRD 978/245 & RRUFF 743/186)
python3 -u -m recip_mamba_clean.run_author_align_clean --variant clean_aux_heads
```
