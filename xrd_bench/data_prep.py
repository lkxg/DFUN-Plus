import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.signal import find_peaks, peak_widths

Q_MIN = 1.0 / 17.659  # 0.056628 A^-1
Q_MAX = 1.0 / 0.889   # 1.124859 A^-1
Q_LEN = 2048
Q_GRID = np.linspace(Q_MIN, Q_MAX, Q_LEN, dtype=np.float32)
D_GRID_SIM = np.linspace(0.889, 17.659, 5000, dtype=np.float64)
Q_FROM_D_SIM = (1.0 / D_GRID_SIM)[::-1].astype(np.float64)  # ascending q

# Cu K-alpha weighted wavelength matching generation/compose_data.py
CU_KA_WAVELENGTH = (1.54056 * 2.0 + 1.54439) / 3.0
TT_GRID_RRUFF = np.linspace(5.0, 90.0, 8500, dtype=np.float64)
Q_FROM_TT_RRUFF = (2.0 * np.sin(np.radians(TT_GRID_RRUFF / 2.0)) / CU_KA_WAVELENGTH).astype(np.float64)

NUM_PEAK_TOKENS = 32
PEAK_FEAT_DIM = 8


def _resample_d_chunk_to_q(chunk_d: np.ndarray) -> np.ndarray:
    """Vectorized interpolation of a batch of linear-d spectra (B, 5000) to uniform q (B, 2048)."""
    # chunk_d is indexed by ascending d -> reverse to ascending q
    chunk_rev = chunk_d[:, ::-1]
    # Use precomputed linear interpolation indices & weights for speed
    idx_hi = np.searchsorted(Q_FROM_D_SIM, Q_GRID, side="right")
    idx_hi = np.clip(idx_hi, 1, len(Q_FROM_D_SIM) - 1)
    idx_lo = idx_hi - 1
    q_lo = Q_FROM_D_SIM[idx_lo]
    q_hi = Q_FROM_D_SIM[idx_hi]
    w = ((Q_GRID - q_lo) / (q_hi - q_lo + 1e-12)).astype(np.float32)
    out = (1.0 - w) * chunk_rev[:, idx_lo] + w * chunk_rev[:, idx_hi]
    # Scale to [0, 1]
    mx = np.max(out, axis=1, keepdims=True)
    mn = np.min(out, axis=1, keepdims=True)
    denom = np.where((mx - mn) > 1e-8, mx - mn, 1.0)
    out = (out - mn) / denom
    return out.astype(np.float32)


def resample_rruff_to_q(features_2theta: np.ndarray) -> np.ndarray:
    """Resample RRUFF (N, 8500) on 2theta=[5, 90] (Cu Ka) to unified Q_GRID (N, 2048)."""
    out = np.zeros((len(features_2theta), Q_LEN), dtype=np.float32)
    valid_mask = (Q_GRID >= Q_FROM_TT_RRUFF[0]) & (Q_GRID <= Q_FROM_TT_RRUFF[-1])
    q_valid = Q_GRID[valid_mask]
    idx_hi = np.searchsorted(Q_FROM_TT_RRUFF, q_valid, side="right")
    idx_hi = np.clip(idx_hi, 1, len(Q_FROM_TT_RRUFF) - 1)
    idx_lo = idx_hi - 1
    w = ((q_valid - Q_FROM_TT_RRUFF[idx_lo]) / (Q_FROM_TT_RRUFF[idx_hi] - Q_FROM_TT_RRUFF[idx_lo] + 1e-12)).astype(np.float32)
    interp_vals = (1.0 - w) * features_2theta[:, idx_lo] + w * features_2theta[:, idx_hi]
    out[:, valid_mask] = interp_vals
    mx = np.max(out, axis=1, keepdims=True)
    mn = np.min(out, axis=1, keepdims=True)
    denom = np.where((mx - mn) > 1e-8, mx - mn, 1.0)
    out = (out - mn) / denom
    # Keep out-of-range high-q bins strictly zero
    out[:, ~valid_mask] = 0.0
    return out.astype(np.float32)


def _extract_peak_tokens_chunk(q_chunk: np.ndarray) -> np.ndarray:
    """Extract Top-32 Bragg peak ratio tokens (B, 32, 8) from normalized q-spectra (B, 2048)."""
    dq = float(Q_GRID[1] - Q_GRID[0])
    q_span = float(Q_MAX - Q_MIN)
    q_sq_min = float(Q_MIN * Q_MIN)
    q_sq_span = float(Q_MAX * Q_MAX - q_sq_min)
    bsz = q_chunk.shape[0]
    tokens = np.zeros((bsz, NUM_PEAK_TOKENS, PEAK_FEAT_DIM), dtype=np.float32)

    for i in range(bsz):
        sig = q_chunk[i]
        max_val = float(sig.max())
        if max_val <= 1e-6:
            continue
        peaks, props = find_peaks(sig, prominence=max_val * 0.03, distance=2)
        if len(peaks) == 0:
            continue
        proms = props["prominences"]
        if len(peaks) > NUM_PEAK_TOKENS:
            top_sel = np.argpartition(proms, -NUM_PEAK_TOKENS)[-NUM_PEAK_TOKENS:]
            peaks = peaks[top_sel]
            proms = proms[top_sel]
        # Sort selected prominent peaks by ascending q (lowest-angle reflection first)
        asc_order = np.argsort(peaks)
        peaks = peaks[asc_order]
        proms = proms[asc_order]
        widths, _, _, _ = peak_widths(sig, peaks, rel_height=0.5)

        q_vals = Q_GRID[peaks]
        intensities = sig[peaks]
        q_first = float(q_vals[0])
        q_strongest = float(q_vals[int(np.argmax(intensities))])

        k = len(peaks)
        tokens[i, :k, 0] = (q_vals - Q_MIN) / q_span
        tokens[i, :k, 1] = (q_vals * q_vals - q_sq_min) / q_sq_span
        ratio_first = np.clip(q_vals / (q_first + 1e-5), 0.0, 10.0)
        tokens[i, :k, 2] = ratio_first / 10.0
        tokens[i, :k, 3] = np.clip(ratio_first * ratio_first, 0.0, 25.0) / 25.0
        tokens[i, :k, 4] = np.clip(q_vals / (q_strongest + 1e-5), 0.0, 10.0) / 10.0
        tokens[i, :k, 5] = intensities
        tokens[i, :k, 6] = proms
        tokens[i, :k, 7] = np.clip((widths * dq) / 0.05, 0.0, 2.0)

    return tokens


def _process_sim_chunk(args):
    start_idx, end_idx, feat_path = args
    arr = np.load(feat_path, mmap_mode="r")
    chunk_d = np.array(arr[start_idx:end_idx], dtype=np.float32, copy=True)
    q_chunk = _resample_d_chunk_to_q(chunk_d)
    tok_chunk = _extract_peak_tokens_chunk(q_chunk)
    return start_idx, end_idx, q_chunk.astype(np.float16), tok_chunk


def prepare_all_q_caches(cache_dir="reproduction_outputs/bench_cache", num_workers=24):
    os.makedirs(cache_dir, exist_ok=True)

    # 1. Simulated 745k
    sim_q_path = os.path.join(cache_dir, "sim_q2048_f16.npy")
    sim_tok_path = os.path.join(cache_dir, "sim_peaks32_f32.npy")
    sim_feat_path = "reproduction_outputs/cache/sim/features.npy"
    if not (os.path.exists(sim_q_path) and os.path.exists(sim_tok_path)):
        t0 = time.time()
        sim_arr = np.load(sim_feat_path, mmap_mode="r")
        n_sim = sim_arr.shape[0]
        print(f"Building unified q-space (L={Q_LEN}) + Top-32 peak tokens for {n_sim} simulated patterns ({num_workers} workers)...", flush=True)
        sim_q = np.empty((n_sim, Q_LEN), dtype=np.float16)
        sim_tok = np.empty((n_sim, NUM_PEAK_TOKENS, PEAK_FEAT_DIM), dtype=np.float32)
        chunk_size = 4096
        tasks = [(s, min(s + chunk_size, n_sim), sim_feat_path) for s in range(0, n_sim, chunk_size)]
        with ProcessPoolExecutor(max_workers=num_workers) as ex:
            for s, e, q_c, t_c in ex.map(_process_sim_chunk, tasks):
                sim_q[s:e] = q_c
                sim_tok[s:e] = t_c
        np.save(sim_q_path, sim_q)
        np.save(sim_tok_path, sim_tok)
        print(f"Saved simulated q-cache ({sim_q.shape}, {sim_tok.shape}) in {time.time() - t0:.1f}s", flush=True)

    # 2. opXRD raw (1194) and legacy augmented (1223)
    for tag, npz_path in [
        ("opxrd_raw", "experiment_xrd.npz"),
        ("opxrd_leg", "revision_results/configs/opxrd_legacy_augmented_seed42.npz"),
    ]:
        q_p = os.path.join(cache_dir, f"{tag}_q2048.npy")
        t_p = os.path.join(cache_dir, f"{tag}_peaks32.npy")
        if not (os.path.exists(q_p) and os.path.exists(t_p)):
            x_d = np.load(npz_path)["features"].astype(np.float32)
            q_x = _resample_d_chunk_to_q(x_d)
            tok_x = _extract_peak_tokens_chunk(q_x)
            np.save(q_p, q_x)
            np.save(t_p, tok_x)
            print(f"Saved {tag} q-cache: {q_x.shape}, peaks: {tok_x.shape}", flush=True)

    # 3. RRUFF (908)
    rr_q_p = os.path.join(cache_dir, "rruff_q2048.npy")
    rr_t_p = os.path.join(cache_dir, "rruff_peaks32.npy")
    if not (os.path.exists(rr_q_p) and os.path.exists(rr_t_p)):
        rr_x = np.load("rruff_xrd.npz")["features"].astype(np.float32)
        rr_q = resample_rruff_to_q(rr_x)
        rr_tok = _extract_peak_tokens_chunk(rr_q)
        np.save(rr_q_p, rr_q)
        np.save(rr_t_p, rr_tok)
        print(f"Saved RRUFF q-cache: {rr_q.shape}, peaks: {rr_tok.shape}", flush=True)

    return {
        "sim_q": sim_q_path,
        "sim_tok": sim_tok_path,
        "opxrd_raw_q": os.path.join(cache_dir, "opxrd_raw_q2048.npy"),
        "opxrd_raw_tok": os.path.join(cache_dir, "opxrd_raw_peaks32.npy"),
        "opxrd_leg_q": os.path.join(cache_dir, "opxrd_leg_q2048.npy"),
        "opxrd_leg_tok": os.path.join(cache_dir, "opxrd_leg_peaks32.npy"),
        "rruff_q": rr_q_p,
        "rruff_tok": rr_t_p,
    }


if __name__ == "__main__":
    prepare_all_q_caches()
