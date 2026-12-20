import argparse
import collections
import csv
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from utils.data_augmentation import data_augmentation
from xrd_bench.data_prep_hi import (
    Q_GRID_HI,
    _resample_d_chunk_to_q_len,
    prepare_hi_res_caches,
    resample_rruff_to_q_len,
)
from xrd_bench.losses import compute_full_xrd_metrics
from xrd_bench.recip_mamba import (
    CrystalPairedBatchSampler,
    RecipMamba,
    RecipMambaJointLoss,
    gpu_physics_xrd_augment,
)
from xrd_bench.run_recip_mamba import (
    QOnlyXRDDataset,
    build_warmup_cosine,
    compute_log_prior,
)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_ece(confidences, accuracies, num_bins=10):
    bins = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    n_samples = len(confidences)
    for i in range(num_bins):
        if i == num_bins - 1:
            mask = (confidences >= bins[i]) & (confidences <= bins[i + 1])
        else:
            mask = (confidences >= bins[i]) & (confidences < bins[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / n_samples) * abs(float(np.mean(accuracies[mask])) - float(np.mean(confidences[mask])))
    return float(ece)


def enable_dropout_only(model):
    for mod in model.modules():
        if isinstance(mod, (nn.Dropout, nn.Dropout1d, nn.Dropout2d)):
            mod.train()


def augment_one_shot_classes_author(intensities, labels, length, seed=42):
    set_seed(seed)
    augment = data_augmentation(
        settings=(0, 1, length, 230, "cpu", 0.8, 32),
        settings_aug=(50, 10 if length == 5000 else 5, 0.1, 0.2, 0.2),
    )
    class_counts = collections.Counter(labels.tolist())
    one_shot_classes = {lbl for lbl, cnt in class_counts.items() if cnt == 1}
    if not one_shot_classes:
        return intensities, labels
    new_x, new_y = [], []
    for idx in range(len(labels)):
        lbl = int(labels[idx])
        if lbl in one_shot_classes:
            orig_t = torch.tensor(intensities[idx], dtype=torch.float32)
            aug_t = augment.forward(orig_t)
            aug_np = np.clip(aug_t.detach().cpu().numpy(), 0.0, None).astype(intensities.dtype)
            new_x.append(aug_np)
            new_y.append(lbl)
    if new_x:
        intensities = np.concatenate([intensities, np.asarray(new_x, dtype=intensities.dtype)], axis=0)
        labels = np.concatenate([labels, np.asarray(new_y, dtype=labels.dtype)], axis=0)
    return intensities, labels


def save_csv(rows, csv_path):
    if not rows:
        return
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def build_flagship_recipmamba(device: torch.device) -> RecipMamba:
    return RecipMamba(
        seq_len=4096,
        d_model=256,
        n_layers=4,
        use_kan=True,
        use_tophat=True,
        drop=0.15,
        drop_path=0.12,
    ).to(device)


@torch.no_grad()
def eval_exp_aligned(model, loader, criterion, device, mc_passes: int = 0):
    model.eval()
    if mc_passes > 0:
        enable_dropout_only(model)
    total_loss = 0.0
    total_n = 0
    all_logits = []
    all_probs = []
    all_labels = []
    for q, y, _ in loader:
        q = q.to(device, non_blocking=True)
        y_dev = y.to(device, non_blocking=True)
        if mc_passes > 0:
            probs_list = []
            for _ in range(mc_passes):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(q)
                probs_list.append(F.softmax(out["sg_logits"].float(), dim=-1))
            probs = torch.stack(probs_list, dim=0).mean(dim=0)
            loss_val = float(F.nll_loss(torch.log(probs.clamp(min=1e-9)), y_dev).item())
            logits_eff = torch.log(probs.clamp(min=1e-9))
        else:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(q)
                loss = criterion(out, y_dev)
            loss_val = float(loss.item())
            logits_eff = out["sg_logits"].float()
            probs = F.softmax(logits_eff, dim=-1)
        bs = y_dev.size(0)
        total_loss += loss_val * bs
        total_n += bs
        all_logits.append(logits_eff.cpu().numpy())
        all_probs.append(probs.cpu().numpy())
        all_labels.append(y.numpy())

    logits_np = np.concatenate(all_logits, axis=0)
    probs_np = np.concatenate(all_probs, axis=0)
    y_true = np.concatenate(all_labels, axis=0)
    full_m = compute_full_xrd_metrics(logits_np, y_true, temperature=1.0)
    preds = np.argmax(probs_np, axis=1)
    conf = np.max(probs_np, axis=1)
    ent = -np.sum(probs_np * np.log(np.clip(probs_np, 1e-9, 1.0)), axis=1)
    corr = preds == y_true
    err = (~corr).astype(np.int32)
    ece10 = compute_ece(conf, corr.astype(np.float32), num_bins=10)
    auroc = float(roc_auc_score(err, ent)) if 0 < err.sum() < len(err) else float("nan")
    order = np.argsort(ent)
    k80 = max(1, int(round(len(y_true) * 0.80)))
    acc80 = float(np.mean(corr[order[:k80]]))
    return {
        "loss": total_loss / max(1, total_n),
        "accuracy": float(accuracy_score(y_true, preds)),
        "weighted_f1": float(f1_score(y_true, preds, average="weighted", zero_division=0)),
        "macro_f1": float(f1_score(y_true, preds, average="macro", zero_division=0)),
        "top3_accuracy": float(full_m["sg_top3"]),
        "top5_accuracy": float(full_m["sg_top5"]),
        "cs_acc": float(full_m["cs_acc"]),
        "cent_acc": float(full_m["cent_acc"]),
        "ext_acc": float(full_m["ext_acc"]),
        "mean_cryst_dist": float(full_m["mean_cryst_dist"]),
        "ece": float(ece10),
        "entropy_auroc": float(auroc),
        "retained_acc_80cov": float(acc80),
    }


def run_exp_author_single(
    exp_name: str,
    dataset_name: str,
    mode_name: str,
    q_arr: np.ndarray,
    labels_arr: np.ndarray,
    train_idx,
    test_idx,
    output_dir: str,
    seed: int = 42,
    epochs: int = 120,
    batch_size: int = 32,
    lr: float = 5e-4,
    init_ckpt: str = None,
    backbone_lr_mult: float = 0.25,
    run_mc: bool = False,
    device: str = "cuda:0",
) -> dict:
    run_dir = os.path.join(output_dir, "exp_runs", f"{exp_name}_seed{seed}")
    os.makedirs(run_dir, exist_ok=True)
    summary_path = os.path.join(run_dir, "summary.json")
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            row = json.load(f)
        print(
            f"[SKIP cached] {exp_name} seed={seed} | last_acc={row['last_acc']:.4f} "
            f"best_loss_acc={row['best_loss_acc']:.4f} best_acc={row['best_acc']:.4f}",
            flush=True,
        )
        return row

    set_seed(seed)
    dev = torch.device(device)
    model = build_flagship_recipmamba(dev)
    if init_ckpt is not None:
        ckpt = torch.load(init_ckpt, map_location="cpu", weights_only=False)
        state = ckpt["model_state"] if "model_state" in ckpt else ckpt
        model.load_state_dict(state, strict=False)

    criterion = RecipMambaJointLoss(
        class_log_prior=None,
        tau_la=0.0,
        w_con=0.0,
        use_hierarchy=True,
        use_topo=True,
    ).to(dev)

    if init_ckpt is not None and backbone_lr_mult != 1.0:
        head_params, bb_params = [], []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith("head."):
                head_params.append(param)
            else:
                bb_params.append(param)
        optimizer = torch.optim.AdamW(
            [
                {"params": bb_params, "lr": lr * backbone_lr_mult},
                {"params": head_params, "lr": lr},
            ],
            weight_decay=2e-2,
        )
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)

    warmup_ep = 3 if init_ckpt is not None else 5
    scheduler = build_warmup_cosine(optimizer, epochs, warmup_epochs=warmup_ep, min_ratio=0.01)

    train_ds = QOnlyXRDDataset(q_arr, labels_arr, train_idx)
    test_ds = QOnlyXRDDataset(q_arr, labels_arr, test_idx)
    gen = torch.Generator()
    gen.manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=0,
        pin_memory=True,
        generator=gen,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=128,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    best_loss = float("inf")
    best_loss_ep = 0
    best_loss_m = None

    best_acc = -1.0
    best_acc_ep = 0
    best_acc_m = None
    best_acc_state = None
    last_m = None

    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        for q, y, _ in train_loader:
            q = q.to(dev, non_blocking=True)
            y = y.to(dev, non_blocking=True)
            q = gpu_physics_xrd_augment(q, is_sim=False)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(q)
                loss = criterion(out, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        tm = eval_exp_aligned(model, test_loader, criterion, dev, mc_passes=0)
        last_m = tm
        if tm["loss"] < best_loss:
            best_loss = tm["loss"]
            best_loss_ep = ep
            best_loss_m = tm
        if tm["accuracy"] > best_acc or (
            abs(tm["accuracy"] - best_acc) < 1e-12
            and best_acc_m is not None
            and tm["weighted_f1"] > best_acc_m["weighted_f1"]
        ):
            best_acc = tm["accuracy"]
            best_acc_ep = ep
            best_acc_m = tm
            best_acc_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    elapsed = time.time() - t0
    mc_m = None
    if run_mc and best_acc_state is not None:
        model.load_state_dict(best_acc_state)
        torch.save({"model_state": best_acc_state, "best_acc_ep": best_acc_ep}, os.path.join(run_dir, "best_acc_ckpt.pth"))
        mc_m = eval_exp_aligned(model, test_loader, criterion, dev, mc_passes=50)

    row = {
        "exp_name": exp_name,
        "dataset": dataset_name,
        "mode": mode_name,
        "seed": seed,
        "num_train": len(train_idx),
        "num_test": len(test_idx),
        "epochs": epochs,
        "last_acc": round(last_m["accuracy"], 6),
        "last_wf1": round(last_m["weighted_f1"], 6),
        "last_mf1": round(last_m["macro_f1"], 6),
        "last_top3": round(last_m["top3_accuracy"], 6),
        "best_loss_ep": best_loss_ep,
        "best_loss_acc": round(best_loss_m["accuracy"], 6),
        "best_loss_wf1": round(best_loss_m["weighted_f1"], 6),
        "best_loss_mf1": round(best_loss_m["macro_f1"], 6),
        "best_loss_top3": round(best_loss_m["top3_accuracy"], 6),
        "best_loss_ece": round(best_loss_m["ece"], 6),
        "best_loss_auroc": round(best_loss_m["entropy_auroc"], 6),
        "best_loss_acc80": round(best_loss_m["retained_acc_80cov"], 6),
        "best_acc_ep": best_acc_ep,
        "best_acc": round(best_acc_m["accuracy"], 6),
        "best_acc_wf1": round(best_acc_m["weighted_f1"], 6),
        "best_acc_mf1": round(best_acc_m["macro_f1"], 6),
        "best_acc_top3": round(best_acc_m["top3_accuracy"], 6),
        "best_acc_top5": round(best_acc_m["top5_accuracy"], 6),
        "best_acc_cs": round(best_acc_m["cs_acc"], 6),
        "best_acc_auroc": round(best_acc_m["entropy_auroc"], 6),
        "best_acc_acc80": round(best_acc_m["retained_acc_80cov"], 6),
        "mc50_acc": round(mc_m["accuracy"], 6) if mc_m else "",
        "mc50_wf1": round(mc_m["weighted_f1"], 6) if mc_m else "",
        "mc50_mf1": round(mc_m["macro_f1"], 6) if mc_m else "",
        "mc50_top3": round(mc_m["top3_accuracy"], 6) if mc_m else "",
        "mc50_ece": round(mc_m["ece"], 6) if mc_m else "",
        "mc50_auroc": round(mc_m["entropy_auroc"], 6) if mc_m else "",
        "mc50_acc80": round(mc_m["retained_acc_80cov"], 6) if mc_m else "",
        "elapsed_sec": round(elapsed, 2),
    }
    with open(summary_path, "w") as f:
        json.dump(row, f, indent=2)

    print(
        f"[{exp_name} | seed={seed}] ({elapsed:.1f}s) | "
        f"last={row['last_acc']:.4f} | "
        f"best_loss(ep={best_loss_ep}): acc={row['best_loss_acc']:.4f} wf1={row['best_loss_wf1']:.4f} top3={row['best_loss_top3']:.4f} | "
        f"best_acc(ep={best_acc_ep}): acc={row['best_acc']:.4f} wf1={row['best_acc_wf1']:.4f} mf1={row['best_acc_mf1']:.4f} top3={row['best_acc_top3']:.4f}",
        flush=True,
    )
    if mc_m:
        print(
            f"   -> MC-50: acc={mc_m['accuracy']:.4f} wf1={mc_m['weighted_f1']:.4f} mf1={mc_m['macro_f1']:.4f} "
            f"top3={mc_m['top3_accuracy']:.4f} ece={mc_m['ece']:.4f} auroc={mc_m['entropy_auroc']:.4f} acc80={mc_m['retained_acc_80cov']:.4f}",
            flush=True,
        )
    return row


def run_stage_exp(output_dir: str, init_ckpt: str, device: str = "cuda:0"):
    print("\n" + "=" * 80, flush=True)
    print("STAGE 1: opXRD & RRUFF under EXACT DFUN Author-Original 80/20 Split Protocol", flush=True)
    print("=" * 80, flush=True)

    op_npz = np.load("revision_results/configs/opxrd_legacy_augmented_seed42.npz")
    op_x_d = op_npz["features"].astype(np.float32)
    op_y0 = op_npz["labels230"].astype(np.int64)
    with open("revision_results/configs/final_gate_fls_eval_split_indices.json") as f:
        op_test_idx = sorted(json.load(f)["indices"])
    op_test_set = set(op_test_idx)
    op_train_idx = [i for i in range(len(op_y0)) if i not in op_test_set]
    op_q4096 = _resample_d_chunk_to_q_len(op_x_d, Q_GRID_HI)
    print(f"opXRD author-original split: total={len(op_y0)}, train={len(op_train_idx)}, test={len(op_test_idx)}, q_shape={op_q4096.shape}", flush=True)

    rr_npz = np.load("rruff_xrd.npz")
    rr_x_raw = rr_npz["features"].astype(np.float32)
    rr_y_raw = rr_npz["labels230"].astype(np.int64)
    rr_x_aug, rr_y_aug = augment_one_shot_classes_author(rr_x_raw, rr_y_raw, length=8500, seed=42)
    rr_indices = list(range(len(rr_y_aug)))
    rr_train_idx, rr_test_idx = train_test_split(
        rr_indices, test_size=0.2, stratify=rr_y_aug, random_state=42
    )
    rr_y0 = rr_y_aug.astype(np.int64)
    rr_q4096 = resample_rruff_to_q_len(rr_x_aug.astype(np.float32), Q_GRID_HI)
    print(f"RRUFF author-original split: total={len(rr_y0)}, train={len(rr_train_idx)}, test={len(rr_test_idx)}, q_shape={rr_q4096.shape}", flush=True)

    rows = []
    csv_path = os.path.join(output_dir, "exp_author_align_summary.csv")

    for seed in [42, 0, 1]:
        rows.append(
            run_exp_author_single(
                exp_name="opxrd_author80_20_recipmamba_scratch",
                dataset_name="opxrd_author80_20",
                mode_name="scratch",
                q_arr=op_q4096,
                labels_arr=op_y0,
                train_idx=op_train_idx,
                test_idx=op_test_idx,
                output_dir=output_dir,
                seed=seed,
                epochs=120,
                batch_size=32,
                lr=5e-4,
                init_ckpt=None,
                run_mc=(seed == 42),
                device=device,
            )
        )
        save_csv(rows, csv_path)

    for seed in [42, 0, 1]:
        rows.append(
            run_exp_author_single(
                exp_name="opxrd_author80_20_recipmamba_ft745k",
                dataset_name="opxrd_author80_20",
                mode_name="ft_745k",
                q_arr=op_q4096,
                labels_arr=op_y0,
                train_idx=op_train_idx,
                test_idx=op_test_idx,
                output_dir=output_dir,
                seed=seed,
                epochs=90,
                batch_size=32,
                lr=5e-4,
                init_ckpt=init_ckpt,
                backbone_lr_mult=0.25,
                run_mc=(seed == 42),
                device=device,
            )
        )
        save_csv(rows, csv_path)

    for seed in [42, 0, 1]:
        rows.append(
            run_exp_author_single(
                exp_name="rruff_author80_20_recipmamba_scratch",
                dataset_name="rruff_author80_20",
                mode_name="scratch",
                q_arr=rr_q4096,
                labels_arr=rr_y0,
                train_idx=rr_train_idx,
                test_idx=rr_test_idx,
                output_dir=output_dir,
                seed=seed,
                epochs=120,
                batch_size=32,
                lr=5e-4,
                init_ckpt=None,
                run_mc=(seed == 42),
                device=device,
            )
        )
        save_csv(rows, csv_path)

    for seed in [42, 0, 1]:
        rows.append(
            run_exp_author_single(
                exp_name="rruff_author80_20_recipmamba_ft745k",
                dataset_name="rruff_author80_20",
                mode_name="ft_745k",
                q_arr=rr_q4096,
                labels_arr=rr_y0,
                train_idx=rr_train_idx,
                test_idx=rr_test_idx,
                output_dir=output_dir,
                seed=seed,
                epochs=90,
                batch_size=32,
                lr=5e-4,
                init_ckpt=init_ckpt,
                backbone_lr_mult=0.25,
                run_mc=(seed == 42),
                device=device,
            )
        )
        save_csv(rows, csv_path)

    with open(os.path.join(output_dir, "EXP_ALIGN_DONE.ok"), "w") as f:
        f.write("OK\n")
    print(f"\n=== STAGE 1 DONE -> {csv_path} ===", flush=True)
    return rows


@torch.no_grad()
def eval_sim_author_fast(model, loader, device, eval_offset=None):
    model.eval()
    all_y, all_p, all_top3, all_top5, all_conf, all_ent = [], [], [], [], [], []
    for q, y, _ in loader:
        q = q.to(device, non_blocking=True)
        y_dev = y.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(q)
        lg = out["sg_logits"].float()
        if eval_offset is not None:
            lg = lg + eval_offset
        probs = F.softmax(lg, dim=-1)
        conf, preds = torch.max(probs, dim=-1)
        top5 = torch.topk(probs, k=5, dim=-1).indices
        top3_hit = (top5[:, :3] == y_dev.unsqueeze(1)).any(dim=1)
        top5_hit = (top5 == y_dev.unsqueeze(1)).any(dim=1)
        ent = -torch.sum(probs * torch.log(probs.clamp(min=1e-9)), dim=-1)
        all_y.append(y.numpy())
        all_p.append(preds.cpu().numpy())
        all_top3.append(top3_hit.cpu().numpy())
        all_top5.append(top5_hit.cpu().numpy())
        all_conf.append(conf.cpu().numpy())
        all_ent.append(ent.cpu().numpy())

    y_true = np.concatenate(all_y)
    preds = np.concatenate(all_p)
    conf = np.concatenate(all_conf)
    ent = np.concatenate(all_ent)
    corr = preds == y_true
    err = (~corr).astype(np.int32)
    ece = compute_ece(conf, corr.astype(np.float32), num_bins=10)
    auroc = float(roc_auc_score(err, ent)) if 0 < err.sum() < len(err) else float("nan")
    order = np.argsort(ent)
    k80 = max(1, int(round(len(y_true) * 0.80)))
    acc80 = float(np.mean(corr[order[:k80]]))
    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "weighted_f1": float(f1_score(y_true, preds, average="weighted", zero_division=0)),
        "macro_f1": float(f1_score(y_true, preds, average="macro", zero_division=0)),
        "top3_accuracy": float(np.mean(np.concatenate(all_top3))),
        "top5_accuracy": float(np.mean(np.concatenate(all_top5))),
        "ece": float(ece),
        "entropy_auroc": float(auroc),
        "retained_acc_80cov": float(acc80),
    }


def run_stage_sim(output_dir: str, epochs: int = 30, batch_size: int = 512, lr: float = 1e-3, device: str = "cuda:0"):
    print("\n" + "=" * 80, flush=True)
    print("STAGE 2: 745k Simulated under EXACT DFUN Author-Original Pattern-Level 80/20 Split", flush=True)
    print("=" * 80, flush=True)

    run_dir = os.path.join(output_dir, "sim_pat80_20_recipmamba")
    os.makedirs(run_dir, exist_ok=True)
    summary_path = os.path.join(run_dir, "summary.json")
    csv_path = os.path.join(output_dir, "sim_author_align_summary.csv")
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            row = json.load(f)
        print(f"[SKIP cached] sim_pat80_20_recipmamba: acc={row['test_accuracy']:.4f} top3={row['test_top3_accuracy']:.4f}", flush=True)
        save_csv([row], csv_path)
        return row

    caches = prepare_hi_res_caches()
    names_arr = np.load("reproduction_outputs/cache/sim/names.npy")
    n_total = len(names_arr)
    train_idx, test_idx = train_test_split(list(range(n_total)), test_size=0.2, random_state=42)

    train_mpids = set(str(names_arr[i]).split("_")[0] for i in train_idx)
    test_mpids_list = [str(names_arr[i]).split("_")[0] for i in test_idx]
    leaked_patterns = sum(1 for m in test_mpids_list if m in train_mpids)
    leaked_pct = round(100.0 * leaked_patterns / len(test_idx), 3)
    print(
        f"Pattern-level 80/20 split: train={len(train_idx)}, test={len(test_idx)} | "
        f"leaked_test_patterns={leaked_patterns}/{len(test_idx)} ({leaked_pct}%)",
        flush=True,
    )

    sim_q = np.load(caches["sim_q4096"])
    sim_y = np.load("reproduction_outputs/cache/sim/labels230.npy")
    sim_mpid = np.load(caches["sim_mpid_int"])

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    set_seed(42)
    dev = torch.device(device)
    model = build_flagship_recipmamba(dev)
    n_params = sum(p.numel() for p in model.parameters())

    tau_la = 0.25
    w_con = 0.15
    log_prior_np = compute_log_prior(sim_y, train_idx)
    log_prior_t = torch.tensor(log_prior_np, device=dev, dtype=torch.float32)
    eval_offset = (tau_la * log_prior_t).view(1, -1)

    criterion = RecipMambaJointLoss(
        class_log_prior=log_prior_t,
        tau_la=tau_la,
        w_con=w_con,
        con_temp=0.10,
        use_hierarchy=True,
        use_topo=True,
    ).to(dev)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1.5e-2)
    scheduler = build_warmup_cosine(optimizer, epochs, warmup_epochs=2, min_ratio=0.01)

    tr_ds = QOnlyXRDDataset(sim_q, sim_y, train_idx, mpid_arr=sim_mpid)
    te_ds = QOnlyXRDDataset(sim_q, sim_y, test_idx)
    tr_mpids = sim_mpid[np.asarray(train_idx, dtype=np.int64)]
    sampler = CrystalPairedBatchSampler(tr_mpids, batch_size=batch_size, seed=42)
    train_loader = DataLoader(
        tr_ds,
        batch_sampler=sampler,
        num_workers=8,
        pin_memory=True,
        persistent_workers=True,
    )
    test_loader = DataLoader(
        te_ds,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=8,
        pin_memory=True,
        persistent_workers=True,
    )

    print(
        f"\n=== Training sim_pat80_20_recipmamba ({n_params/1e6:.2f}M, L=4096) | "
        f"epochs={epochs} bs={batch_size} lr={lr} con={w_con} la={tau_la} ===",
        flush=True,
    )

    best_acc = -1.0
    best_ep = 0
    best_m = None
    t_all = time.time()

    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        tr_loss, tr_corr, tr_n = 0.0, 0, 0
        for q, y, m in train_loader:
            q = q.to(dev, non_blocking=True)
            y = y.to(dev, non_blocking=True)
            m = m.to(dev, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(q)
                loss = criterion(out, y, mpids=m)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            nb = y.size(0)
            tr_loss += float(loss.item()) * nb
            pred_lg = out["sg_logits"].float() + eval_offset
            tr_corr += int((pred_lg.argmax(dim=-1) == y).sum().item())
            tr_n += nb
        scheduler.step()

        tm = eval_sim_author_fast(model, test_loader, dev, eval_offset=eval_offset)
        ep_sec = time.time() - ep_t0
        print(
            f"  [sim_pat80_20_recipmamba] ep={ep:02d}/{epochs} ({ep_sec:.1f}s) | "
            f"tr_loss={tr_loss/max(1,tr_n):.4f} tr_acc={tr_corr/max(1,tr_n):.4f} | "
            f"test_acc={tm['accuracy']:.4f} test_wf1={tm['weighted_f1']:.4f} "
            f"test_mf1={tm['macro_f1']:.4f} top3={tm['top3_accuracy']:.4f} top5={tm['top5_accuracy']:.4f} "
            f"ece={tm['ece']:.4f} acc80={tm['retained_acc_80cov']:.4f}",
            flush=True,
        )
        if tm["accuracy"] > best_acc:
            best_acc = tm["accuracy"]
            best_ep = ep
            best_m = tm
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "log_prior": log_prior_np,
                    "tau_la": tau_la,
                    "best_epoch": ep,
                    "best_test_acc": best_acc,
                },
                os.path.join(run_dir, "best_checkpoint.pth"),
            )

    elapsed = time.time() - t_all
    row = {
        "exp_name": "sim_pat80_20_recipmamba_full",
        "split": "pattern_random_80_20_leaked",
        "leaked_test_pattern_pct": leaked_pct,
        "epochs": epochs,
        "best_epoch": best_ep,
        "test_accuracy": round(best_m["accuracy"], 6),
        "test_weighted_f1": round(best_m["weighted_f1"], 6),
        "test_macro_f1": round(best_m["macro_f1"], 6),
        "test_top3_accuracy": round(best_m["top3_accuracy"], 6),
        "test_top5_accuracy": round(best_m["top5_accuracy"], 6),
        "test_ece": round(best_m["ece"], 6),
        "test_entropy_auroc": round(best_m["entropy_auroc"], 6),
        "test_retained_acc_80cov": round(best_m["retained_acc_80cov"], 6),
        "elapsed_sec": round(elapsed, 1),
    }
    with open(summary_path, "w") as f:
        json.dump(row, f, indent=2)
    save_csv([row], csv_path)
    print(f"\n=== STAGE 2 DONE -> {csv_path} ===", flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description="RecipMamba alignment under exact DFUN author-original 80/20 splits.")
    parser.add_argument("--stage", choices=["exp", "sim", "all"], default="all")
    parser.add_argument("--sim-epochs", type=int, default=30)
    parser.add_argument("--output-dir", default="reproduction_outputs/author_align")
    parser.add_argument(
        "--init-ckpt",
        default="reproduction_outputs/recip_mamba/sim_mpid/sim_recipmamba_full_seed42/best_checkpoint.pth",
    )
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    if args.stage in ("exp", "all"):
        run_stage_exp(args.output_dir, init_ckpt=args.init_ckpt, device=args.device)
    if args.stage in ("sim", "all"):
        run_stage_sim(args.output_dir, epochs=args.sim_epochs, device=args.device)
    with open(os.path.join(args.output_dir, "ALL_AUTHOR_ALIGN_DONE.ok"), "w") as f:
        f.write("OK\n")
    print("\n=== ALL DFUN AUTHOR-PROTOCOL ALIGNMENT EXPERIMENTS FINISHED ===", flush=True)


if __name__ == "__main__":
    main()
