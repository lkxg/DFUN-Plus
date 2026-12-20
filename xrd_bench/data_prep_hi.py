import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from xrd_bench.data_prep import (
    Q_FROM_D_SIM,
    Q_FROM_TT_RRUFF,
    Q_MAX,
    Q_MIN,
)

Q_LEN_HI = 4096
Q_GRID_HI = np.linspace(Q_MIN, Q_MAX, Q_LEN_HI, dtype=np.float32)


def _resample_d_chunk_to_q_len(chunk_d: np.ndarray, q_grid: np.ndarray) -> np.ndarray:
    chunk_rev = chunk_d[:, ::-1]
    idx_hi = np.searchsorted(Q_FROM_D_SIM, q_grid, side="right")
    idx_hi = np.clip(idx_hi, 1, len(Q_FROM_D_SIM) - 1)
    idx_lo = idx_hi - 1
    q_lo = Q_FROM_D_SIM[idx_lo]
    q_hi = Q_FROM_D_SIM[idx_hi]
    w = ((q_grid - q_lo) / (q_hi - q_lo + 1e-12)).astype(np.float32)
    out = (1.0 - w) * chunk_rev[:, idx_lo] + w * chunk_rev[:, idx_hi]
    mx = np.max(out, axis=1, keepdims=True)
    mn = np.min(out, axis=1, keepdims=True)
    denom = np.where((mx - mn) > 1e-8, mx - mn, 1.0)
    out = (out - mn) / denom
    return out.astype(np.float32)


def resample_rruff_to_q_len(features_2theta: np.ndarray, q_grid: np.ndarray) -> np.ndarray:
    out = np.zeros((len(features_2theta), len(q_grid)), dtype=np.float32)
    valid_mask = (q_grid >= Q_FROM_TT_RRUFF[0]) & (q_grid <= Q_FROM_TT_RRUFF[-1])
    q_valid = q_grid[valid_mask]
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
    out[:, ~valid_mask] = 0.0
    return out.astype(np.float32)


def _process_sim_chunk_4096(args):
    start_idx, end_idx, feat_path = args
    arr = np.load(feat_path, mmap_mode="r")
    chunk_d = np.array(arr[start_idx:end_idx], dtype=np.float32, copy=True)
    q_chunk = _resample_d_chunk_to_q_len(chunk_d, Q_GRID_HI)
    return start_idx, end_idx, q_chunk.astype(np.float16)


def prepare_hi_res_caches(cache_dir="reproduction_outputs/bench_cache", num_workers=24):
    os.makedirs(cache_dir, exist_ok=True)

    sim_q_path = os.path.join(cache_dir, "sim_q4096_f16.npy")
    sim_mpid_path = os.path.join(cache_dir, "sim_mpid_int.npy")
    op_q_path = os.path.join(cache_dir, "opxrd_raw_q4096.npy")
    rr_q_path = os.path.join(cache_dir, "rruff_q4096.npy")

    if not os.path.exists(sim_q_path):
        t0 = time.time()
        feat_path = "reproduction_outputs/cache/sim/features.npy"
        sim_arr = np.load(feat_path, mmap_mode="r")
        n_sim = sim_arr.shape[0]
        print(f"Building L={Q_LEN_HI} unified q-space cache for {n_sim} simulated patterns ({num_workers} workers)...", flush=True)
        sim_q = np.empty((n_sim, Q_LEN_HI), dtype=np.float16)
        chunk_size = 4096
        tasks = [(s, min(s + chunk_size, n_sim), feat_path) for s in range(0, n_sim, chunk_size)]
        with ProcessPoolExecutor(max_workers=num_workers) as ex:
            for s, e, q_c in ex.map(_process_sim_chunk_4096, tasks):
                sim_q[s:e] = q_c
        np.save(sim_q_path, sim_q)
        print(f"Saved {sim_q_path} ({sim_q.shape}) in {time.time() - t0:.1f}s", flush=True)

    if not os.path.exists(sim_mpid_path):
        t0 = time.time()
        names = np.load("reproduction_outputs/cache/sim/names.npy", allow_pickle=True)
        mpid_strs = [str(s).split("_")[1] if "_" in str(s) else str(s) for s in names]
        _, inv = np.unique(mpid_strs, return_inverse=True)
        mpid_int = inv.astype(np.int32)
        np.save(sim_mpid_path, mpid_int)
        print(f"Saved {sim_mpid_path}: {len(mpid_int)} patterns across {int(mpid_int.max()) + 1} unique crystals in {time.time() - t0:.1f}s", flush=True)

    if not os.path.exists(op_q_path):
        op_feat = np.load("experiment_xrd.npz")["features"].astype(np.float32)
        op_q = _resample_d_chunk_to_q_len(op_feat, Q_GRID_HI)
        np.save(op_q_path, op_q)
        print(f"Saved {op_q_path} ({op_q.shape})", flush=True)

    if not os.path.exists(rr_q_path):
        rr_feat = np.load("rruff_xrd.npz")["features"].astype(np.float32)
        rr_q = resample_rruff_to_q_len(rr_feat, Q_GRID_HI)
        np.save(rr_q_path, rr_q)
        print(f"Saved {rr_q_path} ({rr_q.shape})", flush=True)

    return {
        "sim_q4096": sim_q_path,
        "sim_mpid_int": sim_mpid_path,
        "opxrd_raw_q4096": op_q_path,
        "rruff_q4096": rr_q_path,
        "sim_q2048": os.path.join(cache_dir, "sim_q2048_f16.npy"),
        "opxrd_raw_q2048": os.path.join(cache_dir, "opxrd_raw_q2048.npy"),
        "rruff_q2048": os.path.join(cache_dir, "rruff_q2048.npy"),
    }


if __name__ == "__main__":
    prepare_hi_res_caches()
