import argparse
import csv
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

from reproduce_exp import set_global_seed
from xrd_bench.crystallography import get_crystallographic_tables
from xrd_bench.data_prep import Q_GRID, prepare_all_q_caches
from xrd_bench.losses import HierarchicalXRDLoss, compute_full_xrd_metrics, fit_temperature
from xrd_bench.models import MODEL_REGISTRY, build_candidate_model


class QSpaceDataset(Dataset):
    def __init__(self, q_arr, tok_arr, labels_arr, indices, train_aug=False, high_q_cut_prob=0.0):
        self.q_arr = q_arr
        self.tok_arr = tok_arr
        self.labels = labels_arr
        self.indices = np.asarray(indices, dtype=np.int64)
        self.train_aug = train_aug
        self.high_q_cut_prob = high_q_cut_prob
        self.q_len = q_arr.shape[1]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item_idx):
        real_idx = self.indices[item_idx]
        q_spec = torch.from_numpy(np.array(self.q_arr[real_idx], dtype=np.float32, copy=True))
        peaks = torch.from_numpy(np.array(self.tok_arr[real_idx], dtype=np.float32, copy=True))
        label = int(self.labels[real_idx])

        if self.train_aug:
            # Mild physics-preserving perturbations in reciprocal q-space
            if torch.rand(1).item() < 0.35:
                # Small uniform strain / zero-point shift (-4..+4 q-bins)
                shift = int(torch.randint(-4, 5, (1,)).item())
                if shift > 0:
                    q_spec = torch.cat([torch.zeros(shift), q_spec[:-shift]])
                elif shift < 0:
                    q_spec = torch.cat([q_spec[-shift:], torch.zeros(-shift)])
            if torch.rand(1).item() < 0.35:
                # Smooth multiplicative intensity modulation (preferred orientation proxy)
                mod = 1.0 + 0.15 * torch.sin(
                    torch.linspace(0, 6.283 * (1.0 + torch.rand(1).item() * 3.0), self.q_len)
                    + torch.rand(1).item() * 6.283
                )
                q_spec = (q_spec * mod).clamp(min=0.0)
                mx = q_spec.max()
                if mx.item() > 1e-6:
                    q_spec = q_spec / mx
            if torch.rand(1).item() < 0.30:
                # Mild Gaussian detector noise
                noise_std = 0.005 + 0.015 * torch.rand(1).item()
                q_spec = (q_spec + torch.randn_like(q_spec) * noise_std).clamp(0.0, 1.0)

        if self.high_q_cut_prob > 0.0 and torch.rand(1).item() < self.high_q_cut_prob:
            # Random high-q angular cutoff matching RRUFF (2theta <= 90 deg -> q <= 0.917 -> bin ~1650)
            cut_bin = int(torch.randint(1550, 1780, (1,)).item())
            q_spec[cut_bin:] = 0.0
            # Mask peak tokens above cut_q
            cut_q_norm = cut_bin / float(self.q_len - 1)
            over = peaks[:, 0] > cut_q_norm
            if over.any():
                peaks[over] = 0.0

        return q_spec, peaks, label


@torch.no_grad()
def collect_logits(model, loader, device):
    model.eval()
    all_logits = []
    all_labels = []
    all_gates = []
    for q_spec, peaks, labels in loader:
        q_spec = q_spec.to(device, non_blocking=True)
        peaks = peaks.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(q_spec, peaks)
        all_logits.append(out["sg_logits"].float().cpu().numpy())
        all_labels.append(labels.numpy())
        if "gate_mean" in out and out["gate_mean"] is not None:
            all_gates.append(out["gate_mean"].float().cpu().numpy())
    logits = np.concatenate(all_logits, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    gate_mean = float(np.mean(np.concatenate(all_gates))) if all_gates else None
    return logits, labels, gate_mean


def build_warmup_cosine_scheduler(optimizer, total_epochs, warmup_epochs=2, min_lr_ratio=0.01):
    def lr_lambda(ep_idx):
        if ep_idx < warmup_epochs:
            return float(ep_idx + 1) / float(max(1, warmup_epochs))
        progress = float(ep_idx - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + np.cos(np.pi * progress))

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def append_or_rewrite_csv(rows, csv_path):
    if not rows:
        return
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def train_and_eval_one(
    run_name,
    model_key,
    q_arr,
    tok_arr,
    labels_arr,
    train_idx,
    val_idx,
    test_idx,
    output_dir,
    epochs=20,
    batch_size=512,
    lr=1e-3,
    weight_decay=1e-2,
    warmup_epochs=2,
    patience=8,
    seed=42,
    num_workers=8,
    train_aug=False,
    high_q_cut_prob=0.0,
    init_ckpt=None,
    backbone_lr_mult=0.25,
    device="cuda:0",
):
    run_dir = os.path.join(output_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)
    summary_path = os.path.join(run_dir, "summary.json")
    ckpt_path = os.path.join(run_dir, "best_checkpoint.pth")

    if os.path.exists(summary_path):
        with open(summary_path) as f:
            cached = json.load(f)
        m = cached["test_metrics"]
        print(
            f"==> [{run_name}] RESUMED | best_ep={cached['best_epoch']} | "
            f"SG_acc={m['sg_acc']:.4f} WF1={m['sg_wf1']:.4f} MF1={m['sg_mf1']:.4f} "
            f"Top3={m['sg_top3']:.4f} CS={m['cs_acc']:.4f} Ext={m['ext_acc']:.4f}",
            flush=True,
        )
        return cached

    set_global_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    tables = get_crystallographic_tables()
    model = build_candidate_model(model_key, num_ext=tables["num_ext"]).to(device)
    n_params_m = sum(p.numel() for p in model.parameters()) / 1e6

    if init_ckpt is not None:
        state = torch.load(init_ckpt, map_location=device, weights_only=True)
        model.load_state_dict(state, strict=True)

    train_ds = QSpaceDataset(q_arr, tok_arr, labels_arr, train_idx, train_aug=train_aug, high_q_cut_prob=high_q_cut_prob)
    val_ds = QSpaceDataset(q_arr, tok_arr, labels_arr, val_idx, train_aug=False, high_q_cut_prob=0.0)
    test_ds = QSpaceDataset(q_arr, tok_arr, labels_arr, test_idx, train_aug=False, high_q_cut_prob=0.0)

    gen = torch.Generator()
    gen.manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
        generator=gen,
        drop_last=(len(train_ds) > batch_size * 4),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=min(batch_size * 2, 1024),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=min(batch_size * 2, 1024),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    criterion = HierarchicalXRDLoss(use_hierarchy=True, use_topo=True).to(device)

    if init_ckpt is not None:
        head_params, bb_params = [], []
        for name, param in model.named_parameters():
            if "head" in name:
                head_params.append(param)
            else:
                bb_params.append(param)
        optimizer = optim.AdamW(
            [
                {"params": bb_params, "lr": lr * backbone_lr_mult},
                {"params": head_params, "lr": lr},
            ],
            weight_decay=weight_decay,
        )
    else:
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    scheduler = build_warmup_cosine_scheduler(optimizer, total_epochs=epochs, warmup_epochs=warmup_epochs)

    best_val_wf1 = -1.0
    best_epoch = 0
    no_improve = 0
    best_state_cpu = None
    history = []

    print(
        f"\n=== [{run_name}] model={model_key} ({n_params_m:.2f}M) | "
        f"tr={len(train_idx)} val={len(val_idx)} te={len(test_idx)} | ep={epochs} bs={batch_size} lr={lr} ===",
        flush=True,
    )
    t_all = time.time()
    log_every = 1 if len(train_idx) > 10000 else 10

    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        tr_loss, tr_corr, tr_n = 0.0, 0, 0
        for q_spec, peaks, labels in train_loader:
            q_spec = q_spec.to(device, non_blocking=True)
            peaks = peaks.to(device, non_blocking=True)
            labels_dev = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(q_spec, peaks)
                loss = criterion(out, labels_dev)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            nb = labels_dev.size(0)
            tr_loss += float(loss.item()) * nb
            tr_corr += int((out["sg_logits"].argmax(dim=-1) == labels_dev).sum().item())
            tr_n += nb
        scheduler.step()

        val_logits, val_labels, _ = collect_logits(model, val_loader, device)
        val_preds = np.argmax(val_logits, axis=1)
        val_acc = float(np.mean(val_preds == val_labels))
        from sklearn.metrics import f1_score as _f1

        val_wf1 = float(_f1(val_labels, val_preds, average="weighted", zero_division=0))
        val_mf1 = float(_f1(val_labels, val_preds, average="macro", zero_division=0))
        ep_sec = time.time() - ep_t0
        history.append(
            {
                "epoch": ep,
                "tr_loss": tr_loss / max(1, tr_n),
                "tr_acc": tr_corr / max(1, tr_n),
                "val_acc": val_acc,
                "val_wf1": val_wf1,
                "val_mf1": val_mf1,
                "ep_sec": round(ep_sec, 1),
            }
        )
        if ep % log_every == 0 or ep == 1 or ep == epochs:
            print(
                f"  [{run_name}] ep={ep:03d}/{epochs} ({ep_sec:.1f}s) | "
                f"tr_loss={tr_loss/max(1,tr_n):.4f} tr_acc={tr_corr/max(1,tr_n):.4f} | "
                f"val_acc={val_acc:.4f} val_wf1={val_wf1:.4f} val_mf1={val_mf1:.4f}",
                flush=True,
            )

        if val_wf1 > best_val_wf1 + 1e-5:
            best_val_wf1 = val_wf1
            best_epoch = ep
            no_improve = 0
            best_state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  Early stop at ep={ep} (best_ep={best_epoch}, best_val_wf1={best_val_wf1:.4f})", flush=True)
                break

    elapsed = time.time() - t_all
    model.load_state_dict(best_state_cpu)
    torch.save(best_state_cpu, ckpt_path)

    val_logits, val_labels, _ = collect_logits(model, val_loader, device)
    opt_temp = fit_temperature(val_logits, val_labels)
    test_logits, test_labels, test_gate = collect_logits(model, test_loader, device)
    test_metrics = compute_full_xrd_metrics(test_logits, test_labels, temperature=opt_temp, gate_mean=test_gate)

    summary = {
        "run_name": run_name,
        "model_key": model_key,
        "params_m": round(n_params_m, 3),
        "seed": seed,
        "init_ckpt": init_ckpt or "",
        "num_train": len(train_idx),
        "num_val": len(val_idx),
        "num_test": len(test_idx),
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "best_val_wf1": round(best_val_wf1, 6),
        "elapsed_sec": round(elapsed, 1),
        "test_metrics": test_metrics,
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(run_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)

    print(
        f"==> [{run_name}] DONE ({elapsed/60:.2f} min) | best_ep={best_epoch} | "
        f"SG_acc={test_metrics['sg_acc']:.4f} WF1={test_metrics['sg_wf1']:.4f} MF1={test_metrics['sg_mf1']:.4f} "
        f"Top3={test_metrics['sg_top3']:.4f} Top5={test_metrics['sg_top5']:.4f} | "
        f"CS={test_metrics['cs_acc']:.4f} Ext={test_metrics['ext_acc']:.4f} Dist={test_metrics['mean_cryst_dist']:.3f} | "
        f"ECE={test_metrics['ece']:.4f}->{test_metrics['ece_tscaled']:.4f} AUROC={test_metrics['entropy_auroc']:.4f} Acc@80={test_metrics['retained_acc_80cov']:.4f}",
        flush=True,
    )
    del model, optimizer
    torch.cuda.empty_cache()
    return summary


def summary_to_row(s: dict) -> dict:
    m = s["test_metrics"]
    return {
        "run_name": s["run_name"],
        "model_key": s["model_key"],
        "params_m": s["params_m"],
        "seed": s["seed"],
        "best_epoch": s["best_epoch"],
        "best_val_wf1": s["best_val_wf1"],
        "sg_acc": round(m["sg_acc"], 6),
        "sg_wf1": round(m["sg_wf1"], 6),
        "sg_mf1": round(m["sg_mf1"], 6),
        "sg_top3": round(m["sg_top3"], 6),
        "sg_top5": round(m["sg_top5"], 6),
        "cs_acc": round(m["cs_acc"], 6),
        "cent_acc": round(m["cent_acc"], 6),
        "ext_acc": round(m["ext_acc"], 6),
        "mean_cryst_dist": round(m["mean_cryst_dist"], 4),
        "ece": round(m["ece"], 6),
        "ece_tscaled": round(m["ece_tscaled"], 6),
        "entropy_auroc": round(m["entropy_auroc"], 6),
        "retained_acc_80cov": round(m["retained_acc_80cov"], 6),
        "gate_mean": round(m["gate_mean"], 4) if m["gate_mean"] is not None else "",
        "elapsed_sec": s["elapsed_sec"],
    }


def run_zero_shot_eval(model_key, ckpt_path, ds_name, q_arr, tok_arr, labels_arr, val_idx, test_idx, device="cuda:0"):
    tables = get_crystallographic_tables()
    model = build_candidate_model(model_key, num_ext=tables["num_ext"]).to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)

    val_loader = DataLoader(QSpaceDataset(q_arr, tok_arr, labels_arr, val_idx), batch_size=256, shuffle=False)
    test_loader = DataLoader(QSpaceDataset(q_arr, tok_arr, labels_arr, test_idx), batch_size=256, shuffle=False)

    val_logits, val_labels, _ = collect_logits(model, val_loader, device)
    temp = fit_temperature(val_logits, val_labels)
    test_logits, test_labels, test_gate = collect_logits(model, test_loader, device)
    m = compute_full_xrd_metrics(test_logits, test_labels, temperature=temp, gate_mean=test_gate)
    print(
        f"  [Zero-Shot {model_key} -> {ds_name}] SG_acc={m['sg_acc']:.4f} WF1={m['sg_wf1']:.4f} "
        f"Top3={m['sg_top3']:.4f} Top5={m['sg_top5']:.4f} CS={m['cs_acc']:.4f} Ext={m['ext_acc']:.4f} "
        f"ECE={m['ece']:.4f}->{m['ece_tscaled']:.4f} (T={temp:.2f}) AUROC={m['entropy_auroc']:.4f}",
        flush=True,
    )
    del model
    torch.cuda.empty_cache()
    return {
        "run_name": f"zeroshot_{model_key}_to_{ds_name}",
        "model_key": model_key,
        "dataset": ds_name,
        "sg_acc": round(m["sg_acc"], 6),
        "sg_wf1": round(m["sg_wf1"], 6),
        "sg_mf1": round(m["sg_mf1"], 6),
        "sg_top3": round(m["sg_top3"], 6),
        "sg_top5": round(m["sg_top5"], 6),
        "cs_acc": round(m["cs_acc"], 6),
        "ext_acc": round(m["ext_acc"], 6),
        "mean_cryst_dist": round(m["mean_cryst_dist"], 4),
        "ece": round(m["ece"], 6),
        "ece_tscaled": round(m["ece_tscaled"], 6),
        "temperature": round(temp, 4),
        "entropy_auroc": round(m["entropy_auroc"], 6),
        "retained_acc_80cov": round(m["retained_acc_80cov"], 6),
    }


def main():
    parser = argparse.ArgumentParser(description="Multi-architecture unified XRD space group benchmark.")
    parser.add_argument("--stages", nargs="+", default=["sim", "exp_scratch", "sim2real"])
    parser.add_argument("--models", nargs="+", default=list(MODEL_REGISTRY.keys()))
    parser.add_argument("--sim-epochs", type=int, default=20)
    parser.add_argument("--sim-bs", type=int, default=512)
    parser.add_argument("--exp-epochs", type=int, default=160)
    parser.add_argument("--ft-epochs", type=int, default=80)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 0, 1])
    parser.add_argument("--output-dir", default="reproduction_outputs/bench_results")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    caches = prepare_all_q_caches()
    os.makedirs(args.output_dir, exist_ok=True)

    # Load exact leak-free splits
    with open("reproduction_outputs/simulated/sim_mpid_split_seed42.json") as f:
        sim_split = json.load(f)
    with open("revision_results/missing_ablation_training/configs/splits/raw_no_aug_train_val_test_seed42.json") as f:
        op_raw_split = json.load(f)
    with open("reproduction_outputs/rruff/rruff_split_seed42.json") as f:
        rr_split = json.load(f)

    # Load experimental q-space caches
    op_q = np.load(caches["opxrd_raw_q"])
    op_tok = np.load(caches["opxrd_raw_tok"])
    op_y = np.load("experiment_xrd.npz")["labels230"].astype(np.int64)

    rr_q = np.load(caches["rruff_q"])
    rr_tok = np.load(caches["rruff_tok"])
    rr_y = np.load("rruff_xrd.npz")["labels230"].astype(np.int64)

    for stage in args.stages:
        if stage == "sim":
            print("\n" + "#" * 78, flush=True)
            print("STAGE SIM: 745k Simulated Unseen-Crystal Benchmark (mpid-grouped, 0% crystal leak)", flush=True)
            print("#" * 78, flush=True)
            sim_q = np.load(caches["sim_q"])
            sim_tok = np.load(caches["sim_tok"])
            sim_y = np.load("reproduction_outputs/cache/sim/labels230.npy")

            sim_rows = []
            sim_out_dir = os.path.join(args.output_dir, "sim_mpid")
            for mk in args.models:
                model_lr = 1.5e-3 if mk.startswith("m1_") or mk.startswith("m4_") else 1.0e-3
                s = train_and_eval_one(
                    run_name=f"sim_{mk}_seed42",
                    model_key=mk,
                    q_arr=sim_q,
                    tok_arr=sim_tok,
                    labels_arr=sim_y,
                    train_idx=sim_split["train_indices"],
                    val_idx=sim_split["val_indices"],
                    test_idx=sim_split["test_indices"],
                    output_dir=sim_out_dir,
                    epochs=args.sim_epochs,
                    batch_size=args.sim_bs,
                    lr=model_lr,
                    weight_decay=1e-2,
                    warmup_epochs=2,
                    patience=6,
                    seed=42,
                    num_workers=8,
                    train_aug=False,
                    high_q_cut_prob=0.20,
                    device=args.device,
                )
                sim_rows.append(summary_to_row(s))
                append_or_rewrite_csv(sim_rows, os.path.join(sim_out_dir, "sim_candidates_summary.csv"))
            del sim_q, sim_tok, sim_y

        elif stage == "exp_scratch":
            print("\n" + "#" * 78, flush=True)
            print("STAGE EXP_SCRATCH: Strict Leak-Free Experimental In-Domain Benchmark (opXRD & RRUFF)", flush=True)
            print("#" * 78, flush=True)
            exp_out_dir = os.path.join(args.output_dir, "exp_scratch")
            op_rows, rr_rows = [], []
            for mk in args.models:
                for seed in args.seeds:
                    s_op = train_and_eval_one(
                        run_name=f"opxrd_scratch_{mk}_seed{seed}",
                        model_key=mk,
                        q_arr=op_q,
                        tok_arr=op_tok,
                        labels_arr=op_y,
                        train_idx=op_raw_split["train_indices"],
                        val_idx=op_raw_split["val_indices"],
                        test_idx=op_raw_split["test_indices"],
                        output_dir=exp_out_dir,
                        epochs=args.exp_epochs,
                        batch_size=32,
                        lr=5e-4,
                        weight_decay=2e-2,
                        warmup_epochs=5,
                        patience=25,
                        seed=seed,
                        num_workers=0,
                        train_aug=True,
                        device=args.device,
                    )
                    op_rows.append(summary_to_row(s_op))
                    append_or_rewrite_csv(op_rows, os.path.join(exp_out_dir, "opxrd_scratch_summary.csv"))

                    s_rr = train_and_eval_one(
                        run_name=f"rruff_scratch_{mk}_seed{seed}",
                        model_key=mk,
                        q_arr=rr_q,
                        tok_arr=rr_tok,
                        labels_arr=rr_y,
                        train_idx=rr_split["train_indices"],
                        val_idx=rr_split["val_indices"],
                        test_idx=rr_split["test_indices"],
                        output_dir=exp_out_dir,
                        epochs=args.exp_epochs,
                        batch_size=32,
                        lr=5e-4,
                        weight_decay=2e-2,
                        warmup_epochs=5,
                        patience=25,
                        seed=seed,
                        num_workers=0,
                        train_aug=True,
                        device=args.device,
                    )
                    rr_rows.append(summary_to_row(s_rr))
                    append_or_rewrite_csv(rr_rows, os.path.join(exp_out_dir, "rruff_scratch_summary.csv"))

        elif stage == "sim2real":
            print("\n" + "#" * 78, flush=True)
            print("STAGE SIM2REAL: 745k Pretrained -> opXRD & RRUFF Zero-Shot + Fine-Tune", flush=True)
            print("#" * 78, flush=True)
            sim_out_dir = os.path.join(args.output_dir, "sim_mpid")
            s2r_out_dir = os.path.join(args.output_dir, "sim2real")
            os.makedirs(s2r_out_dir, exist_ok=True)
            zs_rows, ft_op_rows, ft_rr_rows = [], [], []

            for mk in args.models:
                ckpt_path = os.path.join(sim_out_dir, f"sim_{mk}_seed42", "best_checkpoint.pth")
                if not os.path.exists(ckpt_path):
                    print(f"Skipping sim2real for {mk}: checkpoint not found at {ckpt_path}", flush=True)
                    continue
                zs_rows.append(
                    run_zero_shot_eval(
                        mk, ckpt_path, "opxrd_raw", op_q, op_tok, op_y,
                        op_raw_split["val_indices"], op_raw_split["test_indices"], device=args.device
                    )
                )
                zs_rows.append(
                    run_zero_shot_eval(
                        mk, ckpt_path, "rruff", rr_q, rr_tok, rr_y,
                        rr_split["val_indices"], rr_split["test_indices"], device=args.device
                    )
                )
                append_or_rewrite_csv(zs_rows, os.path.join(s2r_out_dir, "zeroshot_summary.csv"))

                for seed in args.seeds:
                    s_op = train_and_eval_one(
                        run_name=f"opxrd_ft_{mk}_seed{seed}",
                        model_key=mk,
                        q_arr=op_q,
                        tok_arr=op_tok,
                        labels_arr=op_y,
                        train_idx=op_raw_split["train_indices"],
                        val_idx=op_raw_split["val_indices"],
                        test_idx=op_raw_split["test_indices"],
                        output_dir=s2r_out_dir,
                        epochs=args.ft_epochs,
                        batch_size=32,
                        lr=5e-4,
                        weight_decay=2e-2,
                        warmup_epochs=3,
                        patience=20,
                        seed=seed,
                        num_workers=0,
                        train_aug=True,
                        init_ckpt=ckpt_path,
                        backbone_lr_mult=0.25,
                        device=args.device,
                    )
                    ft_op_rows.append(summary_to_row(s_op))
                    append_or_rewrite_csv(ft_op_rows, os.path.join(s2r_out_dir, "opxrd_ft_summary.csv"))

                    s_rr = train_and_eval_one(
                        run_name=f"rruff_ft_{mk}_seed{seed}",
                        model_key=mk,
                        q_arr=rr_q,
                        tok_arr=rr_tok,
                        labels_arr=rr_y,
                        train_idx=rr_split["train_indices"],
                        val_idx=rr_split["val_indices"],
                        test_idx=rr_split["test_indices"],
                        output_dir=s2r_out_dir,
                        epochs=args.ft_epochs,
                        batch_size=32,
                        lr=5e-4,
                        weight_decay=2e-2,
                        warmup_epochs=3,
                        patience=20,
                        seed=seed,
                        num_workers=0,
                        train_aug=True,
                        init_ckpt=ckpt_path,
                        backbone_lr_mult=0.25,
                        device=args.device,
                    )
                    ft_rr_rows.append(summary_to_row(s_rr))
                    append_or_rewrite_csv(ft_rr_rows, os.path.join(s2r_out_dir, "rruff_ft_summary.csv"))

    with open(os.path.join(args.output_dir, "ALL_BENCH_DONE.ok"), "w") as f:
        f.write("OK\n")
    print("\n=== ALL MULTI-ARCHITECTURE BENCHMARK STAGES COMPLETED ===", flush=True)


if __name__ == "__main__":
    main()
