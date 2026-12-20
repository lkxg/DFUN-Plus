import argparse
import collections
import csv
import json
import os
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset

from models import NoPoolCNN
from models.modules.FocalLoss_LabelSmoothing import FocalLossWithLabelSmoothing
from reproduce_exp import (
    DFUNModel,
    compute_ece,
    enable_dropout_only,
    get_or_build_physical_features,
    set_global_seed,
)
from reproduce_sim import SimMmapDataset, StabilizedDFUNModel, prepare_sim_cache
from utils.data_augmentation import data_augmentation


def augment_one_shot_classes_author(intensities, labels, length, seed=42):
    set_global_seed(seed)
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


def fast_author_augment(xrd, block_size=50, max_shift=10, p_elim=0.1, p_scale=0.2, p_shift=0.2):
    """Mathematically equivalent vectorized version of utils.data_augmentation.data_augmentation.forward."""
    n_points = xrd.numel()
    if torch.rand(1).item() < p_elim:
        win = torch.from_numpy(np.random.choice([0, 0, 1], block_size)).to(xrd.dtype)
        mask = win.repeat(n_points // block_size + 1)[:n_points]
        xrd = xrd * mask
    if torch.rand(1).item() < p_scale:
        xrd = xrd.clone()
        n_blocks = n_points // block_size
        if n_blocks > 0:
            apply_mask = torch.rand(n_blocks) < 0.1
            if apply_mask.any():
                factors = torch.ones(n_blocks, dtype=xrd.dtype)
                factors[apply_mask] = torch.rand(int(apply_mask.sum().item()), dtype=xrd.dtype) * 0.6 + 0.7
                xrd[: n_blocks * block_size] *= factors.repeat_interleave(block_size)
    if torch.rand(1).item() < p_shift:
        cut = int(torch.randint(-max_shift, max_shift + 1, (1,)).item())
        if cut > 0:
            xrd = torch.cat([xrd[cut:], torch.zeros(cut, dtype=xrd.dtype)], dim=0)
        elif cut < 0:
            abs_cut = -cut
            xrd = torch.cat([torch.zeros(abs_cut, dtype=xrd.dtype), xrd[:-abs_cut]], dim=0)
    max_i = torch.max(xrd)
    min_i = torch.min(xrd)
    denom = max_i - min_i
    if denom.item() > 0:
        xrd = (xrd - min_i) / denom * 100.0
    return xrd


class AuthorExpDataset(Dataset):
    def __init__(self, features, phys_features, labels0, indices, few_shot_aug=False, length=5000):
        self.features = features
        self.phys_features = phys_features
        self.labels0 = labels0
        self.indices = np.asarray(indices, dtype=np.int64)
        self.few_shot_aug = few_shot_aug
        self.few_shot_classes = set()
        self.max_shift = 10 if length == 5000 else 5
        if few_shot_aug:
            counts = collections.Counter(self.labels0[self.indices].tolist())
            self.few_shot_classes = {lbl for lbl, cnt in counts.items() if cnt <= 3}

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item_idx):
        real_idx = self.indices[item_idx]
        x_t = torch.tensor(self.features[real_idx], dtype=torch.float32)
        p_t = torch.tensor(self.phys_features[real_idx], dtype=torch.float32)
        lbl = int(self.labels0[real_idx])
        if self.few_shot_aug and lbl in self.few_shot_classes:
            x_t = fast_author_augment(x_t, block_size=50, max_shift=self.max_shift).float()
        return x_t, p_t, lbl


@torch.no_grad()
def eval_exp_model(model, loader, criterion, device, mc_passes=0):
    model.eval()
    if mc_passes > 0:
        enable_dropout_only(model)
    total_loss = 0.0
    total_n = 0
    all_labels, all_probs, all_gates = [], [], []
    for raw_xrd, phys_feats, labels in loader:
        raw_xrd = raw_xrd.to(device, non_blocking=True)
        phys_feats = phys_feats.to(device, non_blocking=True)
        labels_dev = labels.to(device, non_blocking=True)
        if mc_passes > 0:
            p_list, g_list = [], []
            for _ in range(mc_passes):
                logits, g_val = model(raw_xrd, phys_feats, return_gate=True)
                p_list.append(F.softmax(logits, dim=1))
                if g_val is not None:
                    g_list.append(g_val)
            probs = torch.stack(p_list, dim=0).mean(dim=0)
            loss_val = float(F.nll_loss(torch.log(probs.clamp(min=1e-9)), labels_dev).item())
            gate_out = torch.stack(g_list, dim=0).mean(dim=0) if g_list else None
        else:
            logits, gate_out = model(raw_xrd, phys_feats, return_gate=True)
            loss_val = float(criterion(logits, labels_dev).item())
            probs = F.softmax(logits, dim=1)
        bs = labels_dev.size(0)
        total_loss += loss_val * bs
        total_n += bs
        all_labels.append(labels.numpy())
        all_probs.append(probs.cpu().numpy())
        if gate_out is not None:
            all_gates.append(gate_out.cpu().numpy())

    y_true = np.concatenate(all_labels, axis=0)
    probs = np.concatenate(all_probs, axis=0)
    preds = np.argmax(probs, axis=1)
    conf = np.max(probs, axis=1)
    ent = -np.sum(probs * np.log(np.clip(probs, 1e-9, 1.0)), axis=1)
    top3 = np.argsort(probs, axis=1)[:, -3:]
    top3_acc = float(np.mean([y_true[i] in top3[i] for i in range(len(y_true))]))
    corr = preds == y_true
    err = (~corr).astype(np.int32)
    ece = compute_ece(conf, corr.astype(np.float32), num_bins=10)
    auroc = float(roc_auc_score(err, ent)) if 0 < err.sum() < len(err) else float("nan")
    order = np.argsort(ent)
    k80 = max(1, int(round(len(y_true) * 0.80)))
    acc80 = float(np.mean(corr[order[:k80]]))
    return {
        "loss": total_loss / total_n,
        "accuracy": float(accuracy_score(y_true, preds)),
        "weighted_f1": float(f1_score(y_true, preds, average="weighted", zero_division=0)),
        "macro_f1": float(f1_score(y_true, preds, average="macro", zero_division=0)),
        "top3_accuracy": top3_acc,
        "ece": ece,
        "entropy_auroc": auroc,
        "retained_acc_80cov": acc80,
        "gate_mean": float(np.mean(np.concatenate(all_gates))) if all_gates else None,
    }


def run_author_exp_single(
    exp_name,
    features,
    phys_features,
    labels0,
    train_idx,
    test_idx,
    length,
    loss_name="fls",
    few_shot_aug=False,
    seed=42,
    epochs=120,
    batch_size=32,
    lr=5e-4,
    run_mc=False,
    device="cuda:0",
):
    set_global_seed(seed)
    train_ds = AuthorExpDataset(features, phys_features, labels0, train_idx, few_shot_aug=few_shot_aug, length=length)
    test_ds = AuthorExpDataset(features, phys_features, labels0, test_idx, few_shot_aug=False, length=length)
    gen = torch.Generator()
    gen.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True, generator=gen)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    model = DFUNModel(fusion_mode="gate", physical_features_length=45, num_classes=230).to(device)
    criterion = FocalLossWithLabelSmoothing(gamma=1.5, label_smoothing=0.1) if loss_name == "fls" else nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-7)

    best_loss = float("inf")
    best_loss_ep = 0
    best_loss_metrics = None
    best_loss_state = None

    best_acc = -1.0
    best_acc_ep = 0
    best_acc_metrics = None
    best_acc_state = None

    no_imp_p5 = 0
    p5_frozen = False
    p5_ep = 0
    p5_metrics = None

    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        for raw_xrd, phys_feats, labels in train_loader:
            raw_xrd = raw_xrd.to(device, non_blocking=True)
            phys_feats = phys_feats.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(raw_xrd, phys_feats)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
        scheduler.step()

        tm = eval_exp_model(model, test_loader, criterion, device, mc_passes=0)

        if tm["loss"] < best_loss:
            best_loss = tm["loss"]
            best_loss_ep = ep
            best_loss_metrics = tm
            best_loss_state = {k: v.detach().cpu().clone() for k, v in model.export_state_dict().items()}
            if not p5_frozen:
                no_imp_p5 = 0
                p5_ep = ep
                p5_metrics = tm
        else:
            if not p5_frozen:
                no_imp_p5 += 1
                if no_imp_p5 >= 5:
                    p5_frozen = True

        if tm["accuracy"] > best_acc:
            best_acc = tm["accuracy"]
            best_acc_ep = ep
            best_acc_metrics = tm
            best_acc_state = {k: v.detach().cpu().clone() for k, v in model.export_state_dict().items()}

    elapsed = time.time() - t0
    mc_metrics = None
    if run_mc and best_acc_state is not None:
        model.load_exported_state_dict(best_acc_state)
        mc_metrics = eval_exp_model(model, test_loader, criterion, device, mc_passes=50)

    row = {
        "exp_name": exp_name,
        "seed": seed,
        "loss": loss_name,
        "few_shot_aug": few_shot_aug,
        "num_train": len(train_idx),
        "num_test": len(test_idx),
        "p5_stop_ep": p5_ep,
        "p5_test_acc": round(p5_metrics["accuracy"], 6),
        "p5_test_wf1": round(p5_metrics["weighted_f1"], 6),
        "best_loss_ep": best_loss_ep,
        "best_loss_acc": round(best_loss_metrics["accuracy"], 6),
        "best_loss_wf1": round(best_loss_metrics["weighted_f1"], 6),
        "best_loss_mf1": round(best_loss_metrics["macro_f1"], 6),
        "best_loss_top3": round(best_loss_metrics["top3_accuracy"], 6),
        "best_loss_ece": round(best_loss_metrics["ece"], 6),
        "best_loss_auroc": round(best_loss_metrics["entropy_auroc"], 6),
        "best_loss_acc80": round(best_loss_metrics["retained_acc_80cov"], 6),
        "best_loss_gate": round(best_loss_metrics["gate_mean"], 6) if best_loss_metrics["gate_mean"] is not None else "",
        "best_acc_ep": best_acc_ep,
        "best_acc": round(best_acc_metrics["accuracy"], 6),
        "best_acc_wf1": round(best_acc_metrics["weighted_f1"], 6),
        "best_acc_mf1": round(best_acc_metrics["macro_f1"], 6),
        "mc50_acc": round(mc_metrics["accuracy"], 6) if mc_metrics else "",
        "mc50_wf1": round(mc_metrics["weighted_f1"], 6) if mc_metrics else "",
        "mc50_ece": round(mc_metrics["ece"], 6) if mc_metrics else "",
        "mc50_auroc": round(mc_metrics["entropy_auroc"], 6) if mc_metrics else "",
        "elapsed_sec": round(elapsed, 2),
    }
    print(
        f"[{exp_name} | seed={seed}] ({elapsed:.1f}s) | "
        f"p5(ep={p5_ep}): acc={row['p5_test_acc']:.4f} wf1={row['p5_test_wf1']:.4f} | "
        f"best_loss(ep={best_loss_ep}): acc={row['best_loss_acc']:.4f} wf1={row['best_loss_wf1']:.4f} ece={row['best_loss_ece']:.4f} | "
        f"best_acc(ep={best_acc_ep}): acc={row['best_acc']:.4f} wf1={row['best_acc_wf1']:.4f}",
        flush=True,
    )
    if mc_metrics:
        print(
            f"   -> MC-50 (best_acc ckpt): acc={mc_metrics['accuracy']:.4f} wf1={mc_metrics['weighted_f1']:.4f} "
            f"ece={mc_metrics['ece']:.4f} auroc={mc_metrics['entropy_auroc']:.4f} acc80={mc_metrics['retained_acc_80cov']:.4f}",
            flush=True,
        )
    return row


def run_group1_exp(output_dir, device="cuda:0"):
    print("\n" + "=" * 72, flush=True)
    print("GROUP 1: opXRD & RRUFF under Author Original 80/20 Protocol (bs=32, lr=5e-4)", flush=True)
    print("=" * 72, flush=True)

    op_npz = np.load("revision_results/configs/opxrd_legacy_augmented_seed42.npz")
    op_x = op_npz["features"].astype(np.float32)
    op_y0 = op_npz["labels230"].astype(np.int64)
    op_pf = np.load("reproduction_outputs/cache/opxrd_leg_pf_legacy.npy").astype(np.float32)
    with open("revision_results/configs/final_gate_fls_eval_split_indices.json") as f:
        op_test_idx = sorted(json.load(f)["indices"])
    op_test_set = set(op_test_idx)
    op_train_idx = [i for i in range(len(op_y0)) if i not in op_test_set]
    print(f"opXRD exact author split: total={len(op_y0)}, train={len(op_train_idx)}, test={len(op_test_idx)}", flush=True)

    rows = []
    for seed in [42, 0, 1]:
        rows.append(
            run_author_exp_single(
                "opxrd_author80_20_gate_fls",
                op_x, op_pf, op_y0, op_train_idx, op_test_idx,
                length=5000, loss_name="fls", few_shot_aug=False,
                seed=seed, epochs=120, batch_size=32, lr=5e-4,
                run_mc=(seed == 42), device=device,
            )
        )
    for seed in [42, 0, 1]:
        rows.append(
            run_author_exp_single(
                "opxrd_author80_20_gate_fls_fewshotaug",
                op_x, op_pf, op_y0, op_train_idx, op_test_idx,
                length=5000, loss_name="fls", few_shot_aug=True,
                seed=seed, epochs=120, batch_size=32, lr=5e-4,
                run_mc=(seed == 42), device=device,
            )
        )
    rows.append(
        run_author_exp_single(
            "opxrd_author80_20_gate_ce",
            op_x, op_pf, op_y0, op_train_idx, op_test_idx,
            length=5000, loss_name="ce", few_shot_aug=False,
            seed=42, epochs=120, batch_size=32, lr=5e-4,
            run_mc=False, device=device,
        )
    )

    rr_npz = np.load("rruff_xrd.npz")
    rr_x_raw = rr_npz["features"].astype(np.float32)
    rr_y_raw = rr_npz["labels230"].astype(np.int64)
    rr_x_aug, rr_y_aug = augment_one_shot_classes_author(rr_x_raw, rr_y_raw, length=8500, seed=42)
    rr_d_grid = np.linspace(5.0, 90.0, 8500)
    rr_pf_cache = os.path.join(output_dir, "rruff_author_aug_pf.npy")
    rr_pf = get_or_build_physical_features(rr_x_aug, rr_d_grid, rr_pf_cache, num_workers=16).astype(np.float32)
    rr_indices = list(range(len(rr_y_aug)))
    rr_train_idx, rr_test_idx = train_test_split(
        rr_indices, test_size=0.2, stratify=rr_y_aug, random_state=42
    )
    rr_y0 = rr_y_aug.astype(np.int64)
    print(f"RRUFF exact author split: total={len(rr_y0)}, train={len(rr_train_idx)}, test={len(rr_test_idx)}", flush=True)

    for seed in [42, 0, 1]:
        rows.append(
            run_author_exp_single(
                "rruff_author80_20_gate_fls_fewshotaug",
                rr_x_aug, rr_pf, rr_y0, rr_train_idx, rr_test_idx,
                length=8500, loss_name="fls", few_shot_aug=True,
                seed=seed, epochs=120, batch_size=32, lr=5e-4,
                run_mc=(seed == 42), device=device,
            )
        )
    rows.append(
        run_author_exp_single(
            "rruff_author80_20_gate_ce_fewshotaug",
            rr_x_aug, rr_pf, rr_y0, rr_train_idx, rr_test_idx,
            length=8500, loss_name="ce", few_shot_aug=True,
            seed=42, epochs=120, batch_size=32, lr=5e-4,
            run_mc=False, device=device,
        )
    )

    csv_path = os.path.join(output_dir, "exp_author_protocol_summary.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved Group 1 summary -> {csv_path}", flush=True)
    return rows


@torch.no_grad()
def eval_sim_fast(model, loader, criterion, device, is_dfun=True):
    model.eval()
    total_loss, total_n = 0.0, 0
    all_y, all_p, all_top3, all_conf, all_ent, all_g = [], [], [], [], [], []
    for batch in loader:
        if is_dfun:
            x, p, y = batch
            x = x.to(device, non_blocking=True)
            p = p.to(device, non_blocking=True)
            y_dev = y.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, g = model(x, p, return_gate=True)
                loss = criterion(logits.float(), y_dev)
            if g is not None:
                all_g.append(g.float().cpu().numpy())
        else:
            x, y = batch
            x = x.to(device, non_blocking=True)
            y_dev = y.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
                loss = criterion(logits.float(), y_dev)
        probs = F.softmax(logits.float(), dim=1)
        conf, preds = torch.max(probs, dim=1)
        top3 = torch.topk(probs, k=3, dim=1).indices
        top3_hit = (top3 == y_dev.unsqueeze(1)).any(dim=1)
        ent = -torch.sum(probs * torch.log(probs.clamp(min=1e-9)), dim=1)
        bs = y_dev.size(0)
        total_loss += float(loss.item()) * bs
        total_n += bs
        all_y.append(y.numpy())
        all_p.append(preds.cpu().numpy())
        all_top3.append(top3_hit.cpu().numpy())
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
    return {
        "loss": total_loss / total_n,
        "accuracy": float(accuracy_score(y_true, preds)),
        "weighted_f1": float(f1_score(y_true, preds, average="weighted", zero_division=0)),
        "macro_f1": float(f1_score(y_true, preds, average="macro", zero_division=0)),
        "top3_accuracy": float(np.mean(np.concatenate(all_top3))),
        "ece": ece,
        "entropy_auroc": auroc,
        "gate_mean": float(np.mean(np.concatenate(all_g))) if all_g else None,
    }


def run_group2_sim_pattern_split(output_dir, device="cuda:0"):
    print("\n" + "=" * 72, flush=True)
    print("GROUP 2: Simulated 745k under Author Original Pattern-Level Random 80/20 Split", flush=True)
    print("=" * 72, flush=True)

    feat_npy, names_npy, labels230_npy, pf_npy = prepare_sim_cache(
        "simulated_xrd_7.npz", "reproduction_outputs/cache/sim", num_workers=24
    )
    names_arr = np.load(names_npy)
    n_total = len(names_arr)
    train_idx, test_idx = train_test_split(list(range(n_total)), test_size=0.2, random_state=42)

    train_mpids = set(str(names_arr[i]).split("_")[0] for i in train_idx)
    test_mpids_list = [str(names_arr[i]).split("_")[0] for i in test_idx]
    leaked_patterns = sum(1 for m in test_mpids_list if m in train_mpids)
    leaked_unique = len(set(test_mpids_list) & train_mpids)
    print(
        f"Pattern-level 80/20 split: train={len(train_idx)}, test={len(test_idx)} | "
        f"TEST patterns whose exact crystal (mpid) is also in TRAIN: "
        f"{leaked_patterns}/{len(test_idx)} ({100.0 * leaked_patterns / len(test_idx):.3f}%), "
        f"unique leaked crystals={leaked_unique}/{len(set(test_mpids_list))}",
        flush=True,
    )

    print("Loading simulated arrays into RAM...", flush=True)
    features_array = np.load(feat_npy)
    phys_array = np.load(pf_npy)
    labels_array = np.load(labels230_npy)

    tr_idx_np = np.asarray(train_idx, dtype=np.int64)
    phys_mean = phys_array[tr_idx_np].mean(axis=0, keepdims=True)
    phys_std = phys_array[tr_idx_np].std(axis=0, keepdims=True) + 1e-6
    phys_norm = np.clip((phys_array - phys_mean) / phys_std, -10.0, 10.0).astype(np.float32)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    @dataclass
    class _Args:
        task: str = "spg"

    configs = [
        ("sim_pat80_20_nopoolcnn", False, False, "ce", 30, 512, 1e-3),
        ("sim_pat80_20_dfun_gate_stable_fls", True, True, "fls", 30, 512, 1e-3),
        ("sim_pat80_20_dfun_orig_fls_lr5e4", True, False, "fls", 15, 512, 5e-4),
    ]

    sim_rows = []
    for name, is_dfun, use_stable, loss_name, epochs, bs, lr in configs:
        set_global_seed(42)
        if not is_dfun:
            model = NoPoolCNN.Model(_Args()).to(device)
            p_arr = phys_array
        elif use_stable:
            model = StabilizedDFUNModel(physical_features_length=45, num_classes=230).to(device)
            p_arr = phys_norm
        else:
            model = DFUNModel(fusion_mode="gate", physical_features_length=45, num_classes=230).to(device)
            p_arr = phys_array

        train_ds = SimMmapDataset(features_array, p_arr, labels_array, train_idx, include_phys=is_dfun)
        test_ds = SimMmapDataset(features_array, p_arr, labels_array, test_idx, include_phys=is_dfun)
        gen = torch.Generator()
        gen.manual_seed(42)
        train_loader = DataLoader(
            train_ds, batch_size=bs, shuffle=True, num_workers=8,
            pin_memory=True, persistent_workers=True, prefetch_factor=2, generator=gen,
        )
        test_loader = DataLoader(
            test_ds, batch_size=bs * 2, shuffle=False, num_workers=8,
            pin_memory=True, persistent_workers=True,
        )

        criterion = FocalLossWithLabelSmoothing(gamma=1.5, label_smoothing=0.1) if loss_name == "fls" else nn.CrossEntropyLoss()
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
        scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

        print(f"\n=== Training {name} (epochs={epochs}, bs={bs}, lr={lr}, loss={loss_name}) ===", flush=True)
        best_acc = -1.0
        best_m = None
        best_ep = 0
        t_start = time.time()
        for ep in range(1, epochs + 1):
            ep_t0 = time.time()
            model.train()
            tr_loss, tr_corr, tr_n = 0.0, 0, 0
            for batch in train_loader:
                optimizer.zero_grad(set_to_none=True)
                if is_dfun:
                    x, p, y = batch
                    x = x.to(device, non_blocking=True)
                    p = p.to(device, non_blocking=True)
                    y = y.to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        logits = model(x, p)
                        loss = criterion(logits.float(), y)
                else:
                    x, y = batch
                    x = x.to(device, non_blocking=True)
                    y = y.to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        logits = model(x)
                        loss = criterion(logits.float(), y)
                loss.backward()
                optimizer.step()
                n_b = y.size(0)
                tr_loss += float(loss.item()) * n_b
                tr_corr += int((logits.argmax(dim=1) == y).sum().item())
                tr_n += n_b
            scheduler.step()

            tm = eval_sim_fast(model, test_loader, criterion, device, is_dfun=is_dfun)
            ep_sec = time.time() - ep_t0
            g_str = f" gate={tm['gate_mean']:.4f}" if tm["gate_mean"] is not None else ""
            print(
                f"  [{name}] ep={ep:02d}/{epochs} ({ep_sec:.1f}s) | "
                f"tr_loss={tr_loss/tr_n:.4f} tr_acc={tr_corr/tr_n:.4f} | "
                f"test_acc={tm['accuracy']:.4f} test_wf1={tm['weighted_f1']:.4f} "
                f"test_mf1={tm['macro_f1']:.4f} top3={tm['top3_accuracy']:.4f}{g_str}",
                flush=True,
            )
            if tm["accuracy"] > best_acc:
                best_acc = tm["accuracy"]
                best_m = tm
                best_ep = ep

        elapsed = time.time() - t_start
        sim_rows.append(
            {
                "exp_name": name,
                "split": "pattern_random_80_20_leaked",
                "leaked_test_pattern_pct": round(100.0 * leaked_patterns / len(test_idx), 3),
                "epochs": epochs,
                "best_epoch": best_ep,
                "test_accuracy": round(best_m["accuracy"], 6),
                "test_weighted_f1": round(best_m["weighted_f1"], 6),
                "test_macro_f1": round(best_m["macro_f1"], 6),
                "test_top3_accuracy": round(best_m["top3_accuracy"], 6),
                "test_ece": round(best_m["ece"], 6),
                "test_entropy_auroc": round(best_m["entropy_auroc"], 6),
                "test_gate_mean": round(best_m["gate_mean"], 6) if best_m["gate_mean"] is not None else "",
                "elapsed_sec": round(elapsed, 1),
            }
        )
        del model, optimizer
        torch.cuda.empty_cache()

        csv_path = os.path.join(output_dir, "sim_author_protocol_summary.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(sim_rows[0].keys()))
            writer.writeheader()
            writer.writerows(sim_rows)
        print(f"Updated Group 2 summary -> {csv_path}", flush=True)

    return sim_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="reproduction_outputs/paper_protocol")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    run_group1_exp(args.output_dir, device=args.device)
    run_group2_sim_pattern_split(args.output_dir, device=args.device)
    with open(os.path.join(args.output_dir, "DONE.ok"), "w") as f:
        f.write("OK\n")
    print("\n=== ALL PAPER-PROTOCOL VERIFICATION EXPERIMENTS FINISHED ===", flush=True)


if __name__ == "__main__":
    main()
