import argparse
import collections
import json
import os
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from numpy.lib import format as npf
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset

from models.modules.FocalLoss_LabelSmoothing import FocalLossWithLabelSmoothing
from reproduce_baselines import build_baseline_model
from reproduce_exp import (
    DFUNModel,
    compute_ece,
    compute_selective_prediction_table,
    set_global_seed,
    write_csv_summary,
)
from utils.HybridFeatureDataset import extract_physical_features


_SIM_D_GRID = None


def _init_sim_pf_worker(d_grid):
    global _SIM_D_GRID
    _SIM_D_GRID = d_grid


def _extract_sim_pf_range(task):
    features_path, start_idx, end_idx = task
    mmap_feats = np.load(features_path, mmap_mode="r")
    chunk = np.asarray(mmap_feats[start_idx:end_idx], dtype=np.float32)
    out = np.empty((len(chunk), 45), dtype=np.float32)
    for row_idx in range(len(chunk)):
        out[row_idx] = extract_physical_features(_SIM_D_GRID, chunk[row_idx], num_peaks=10).astype(np.float32)
    return start_idx, end_idx, out


def prepare_sim_cache(npz_path, cache_dir, num_workers=24):
    os.makedirs(cache_dir, exist_ok=True)
    feat_npy = os.path.join(cache_dir, "features.npy")
    names_npy = os.path.join(cache_dir, "names.npy")
    labels230_npy = os.path.join(cache_dir, "labels230.npy")
    labels7_npy = os.path.join(cache_dir, "labels7.npy")
    pf_npy = os.path.join(cache_dir, "phys_features_asc.npy")

    if not all(os.path.exists(path) for path in [feat_npy, names_npy, labels230_npy, labels7_npy]):
        t0 = time.time()
        print(f"Unpacking {npz_path} into {cache_dir} for fast mmap access...", flush=True)
        with zipfile.ZipFile(npz_path, "r") as zf:
            for member in ["names.npy", "labels7.npy", "labels230.npy", "features.npy"]:
                target = os.path.join(cache_dir, member)
                if not os.path.exists(target):
                    with zf.open(member) as src, open(target, "wb") as dst:
                        while True:
                            buf = src.read(32 * 1024 * 1024)
                            if not buf:
                                break
                            dst.write(buf)
        print(f"Unpacked in {time.time() - t0:.1f}s.", flush=True)

    features_mmap = np.load(feat_npy, mmap_mode="r")
    num_samples = features_mmap.shape[0]

    if not os.path.exists(pf_npy):
        t0 = time.time()
        d_grid_asc = np.linspace(0.889, 17.659, 5000, dtype=np.float64)
        chunk_size = 4096
        tasks = [
            (feat_npy, start, min(start + chunk_size, num_samples))
            for start in range(0, num_samples, chunk_size)
        ]
        print(
            f"Precomputing 45-dim physical features for {num_samples} patterns using {num_workers} CPU workers...",
            flush=True,
        )
        phys_all = np.empty((num_samples, 45), dtype=np.float32)
        done = 0
        with ProcessPoolExecutor(
            max_workers=min(num_workers, os.cpu_count() or 1),
            initializer=_init_sim_pf_worker,
            initargs=(d_grid_asc,),
        ) as executor:
            for start_idx, end_idx, out_chunk in executor.map(_extract_sim_pf_range, tasks):
                phys_all[start_idx:end_idx] = out_chunk
                done += end_idx - start_idx
                if done % 163840 == 0 or done == num_samples:
                    print(f"  extracted {done}/{num_samples} ({time.time() - t0:.1f}s)", flush=True)
        np.save(pf_npy, phys_all)
        print(f"Saved physical features cache: {pf_npy} ({time.time() - t0:.1f}s)", flush=True)

    return feat_npy, names_npy, labels230_npy, pf_npy


def build_or_load_mpid_split(names_npy, labels230_npy, split_path, seed=42):
    if os.path.exists(split_path):
        with open(split_path) as handle:
            return json.load(handle)

    names = np.load(names_npy)
    labels = np.load(labels230_npy)

    mpid_to_indices = collections.defaultdict(list)
    mpid_to_label = {}
    for sample_idx in range(len(names)):
        parts = str(names[sample_idx]).split("_")
        mpid = parts[1] if len(parts) >= 2 else str(names[sample_idx])
        mpid_to_indices[mpid].append(sample_idx)
        if mpid not in mpid_to_label:
            mpid_to_label[mpid] = int(labels[sample_idx])

    class_to_mpids = collections.defaultdict(list)
    for mpid, cls_id in mpid_to_label.items():
        class_to_mpids[cls_id].append(mpid)

    rng = np.random.default_rng(seed)
    train_mpids, val_mpids, test_mpids = [], [], []
    for cls_id in sorted(class_to_mpids.keys()):
        mpids_cls = sorted(class_to_mpids[cls_id])
        rng.shuffle(mpids_cls)
        count = len(mpids_cls)
        if count == 1:
            train_mpids.extend(mpids_cls)
        elif count == 2:
            train_mpids.append(mpids_cls[0])
            test_mpids.append(mpids_cls[1])
        elif count == 3:
            train_mpids.append(mpids_cls[0])
            val_mpids.append(mpids_cls[1])
            test_mpids.append(mpids_cls[2])
        else:
            n_test = max(1, int(round(count * 0.20)))
            n_val = max(1, int(round(count * 0.10)))
            if count - n_test - n_val < 1:
                n_val = max(0, count - n_test - 1)
            test_mpids.extend(mpids_cls[:n_test])
            val_mpids.extend(mpids_cls[n_test : n_test + n_val])
            train_mpids.extend(mpids_cls[n_test + n_val :])

    train_indices = sorted(idx for mpid in train_mpids for idx in mpid_to_indices[mpid])
    val_indices = sorted(idx for mpid in val_mpids for idx in mpid_to_indices[mpid])
    test_indices = sorted(idx for mpid in test_mpids for idx in mpid_to_indices[mpid])

    assert len(set(train_mpids) & set(val_mpids)) == 0
    assert len(set(train_mpids) & set(test_mpids)) == 0
    assert len(set(val_mpids) & set(test_mpids)) == 0

    split_obj = {
        "protocol": "strict_mpid_grouped_70_10_20",
        "seed": seed,
        "num_structures_total": len(mpid_to_indices),
        "num_structures_train": len(train_mpids),
        "num_structures_val": len(val_mpids),
        "num_structures_test": len(test_mpids),
        "num_samples_train": len(train_indices),
        "num_samples_val": len(val_indices),
        "num_samples_test": len(test_indices),
        "train_indices": train_indices,
        "val_indices": val_indices,
        "test_indices": test_indices,
    }
    os.makedirs(os.path.dirname(os.path.abspath(split_path)), exist_ok=True)
    with open(split_path, "w") as handle:
        json.dump(split_obj, handle)
    print(
        f"Created mpid-grouped split: structures train={len(train_mpids)}, val={len(val_mpids)}, test={len(test_mpids)} | "
        f"patterns train={len(train_indices)}, val={len(val_indices)}, test={len(test_indices)}",
        flush=True,
    )
    return split_obj


class SimMmapDataset(Dataset):
    def __init__(self, features_array, phys_array, labels_array, indices, include_phys=True):
        self.features = features_array
        self.phys = phys_array
        self.labels = labels_array
        self.indices = np.asarray(indices, dtype=np.int64)
        self.include_phys = include_phys

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item_idx):
        real_idx = self.indices[item_idx]
        spectrum = torch.from_numpy(np.array(self.features[real_idx], dtype=np.float32, copy=True))
        label = int(self.labels[real_idx])
        if self.include_phys:
            phys_feat = torch.from_numpy(np.array(self.phys[real_idx], dtype=np.float32, copy=True))
            return spectrum, phys_feat, label
        return spectrum, label


class StabilizedDFUNModel(nn.Module):
    """DFUN with bounded adaptive gate g in [0.1, 0.9] to prevent dead-gate collapse."""
    def __init__(self, physical_features_length=45, num_classes=230):
        super().__init__()
        self.base = DFUNModel(
            fusion_mode="gate",
            physical_features_length=physical_features_length,
            num_classes=num_classes,
        )

    def forward(self, raw_xrd, phys_feats, return_gate=False):
        x_xrd = F.interpolate(raw_xrd.unsqueeze(1), size=8500, mode="linear", align_corners=False)
        xrd_features = self.base.core.cnn_branch(x_xrd).reshape(x_xrd.shape[0], -1)
        phys_features = self.base.core.mlp_branch(phys_feats)
        gate_input = torch.cat((xrd_features, phys_features), dim=1)
        raw_gate = self.base.core.gating_network(gate_input)
        gate_weight = 0.1 + 0.8 * raw_gate
        merged = torch.cat((gate_weight * xrd_features, (1.0 - gate_weight) * phys_features), dim=1)
        logits = self.base.core.classifier_head(merged)
        if return_gate:
            return logits, gate_weight.squeeze(-1)
        return logits

    def export_state_dict(self):
        return self.base.export_state_dict()

    def load_exported_state_dict(self, state_dict):
        return self.base.load_exported_state_dict(state_dict)


@torch.no_grad()
def evaluate_sim_model(model, data_loader, criterion, device, is_dfun=True):
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_labels = []
    all_preds = []
    all_top3_hits = []
    all_conf = []
    all_ent = []
    brier_sum = 0.0
    all_gates = []

    for batch in data_loader:
        if is_dfun:
            spectra, phys_feats, labels = batch
            spectra = spectra.to(device, non_blocking=True)
            phys_feats = phys_feats.to(device, non_blocking=True)
            labels_dev = labels.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, gate_val = model(spectra, phys_feats, return_gate=True)
                loss_val = criterion(logits.float(), labels_dev)
            if gate_val is not None:
                all_gates.append(gate_val.float().cpu().numpy())
        else:
            spectra, labels = batch
            spectra = spectra.to(device, non_blocking=True)
            labels_dev = labels.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(spectra)
                loss_val = criterion(logits.float(), labels_dev)

        probs = F.softmax(logits.float(), dim=1)
        conf, preds = torch.max(probs, dim=1)
        top3 = torch.topk(probs, k=3, dim=1).indices
        top3_hit = (top3 == labels_dev.unsqueeze(1)).any(dim=1)
        ent = -torch.sum(probs * torch.log(probs.clamp(min=1e-9)), dim=1)
        prob_true = probs.gather(1, labels_dev.unsqueeze(1)).squeeze(1)
        brier_batch = torch.sum(probs * probs, dim=1) - 2.0 * prob_true + 1.0

        batch_n = labels_dev.size(0)
        total_loss += float(loss_val.item()) * batch_n
        total_samples += batch_n
        brier_sum += float(brier_batch.sum().item())
        all_labels.append(labels.numpy())
        all_preds.append(preds.cpu().numpy())
        all_top3_hits.append(top3_hit.cpu().numpy())
        all_conf.append(conf.cpu().numpy())
        all_ent.append(ent.cpu().numpy())

    true_labels = np.concatenate(all_labels, axis=0)
    preds = np.concatenate(all_preds, axis=0)
    top3_hits = np.concatenate(all_top3_hits, axis=0)
    confidences = np.concatenate(all_conf, axis=0)
    entropies = np.concatenate(all_ent, axis=0)
    correct_flags = preds == true_labels
    error_flags = (~correct_flags).astype(np.int32)

    ece = compute_ece(confidences, correct_flags.astype(np.float32), num_bins=10)
    entropy_auroc = float(roc_auc_score(error_flags, entropies)) if 0 < error_flags.sum() < len(error_flags) else float("nan")
    maxprob_auroc = float(roc_auc_score(error_flags, 1.0 - confidences)) if 0 < error_flags.sum() < len(error_flags) else float("nan")

    sorted_order = np.argsort(entropies)
    keep80 = max(1, int(round(len(true_labels) * 0.80)))
    ret_idx = sorted_order[:keep80]
    ret_acc_80 = float(np.mean(correct_flags[ret_idx]))
    ret_wf1_80 = float(f1_score(true_labels[ret_idx], preds[ret_idx], average="weighted", zero_division=0))

    metrics = {
        "loss": total_loss / total_samples,
        "accuracy": float(accuracy_score(true_labels, preds)),
        "weighted_f1": float(f1_score(true_labels, preds, average="weighted", zero_division=0)),
        "macro_f1": float(f1_score(true_labels, preds, average="macro", zero_division=0)),
        "top3_accuracy": float(np.mean(top3_hits)),
        "ece": ece,
        "brier_score": brier_sum / total_samples,
        "mean_entropy": float(np.mean(entropies)),
        "mean_entropy_correct": float(np.mean(entropies[correct_flags])) if np.any(correct_flags) else float("nan"),
        "mean_entropy_incorrect": float(np.mean(entropies[~correct_flags])) if np.any(~correct_flags) else float("nan"),
        "entropy_auroc": entropy_auroc,
        "maxprob_auroc": maxprob_auroc,
        "retained_acc_80cov": ret_acc_80,
        "retained_wf1_80cov": ret_wf1_80,
        "num_samples": int(total_samples),
        "num_classes_eval": int(len(np.unique(true_labels))),
        "gate_mean": float(np.mean(np.concatenate(all_gates))) if all_gates else None,
    }
    return metrics


def train_sim_model(
    model_key,
    features_array,
    phys_array,
    labels_array,
    split_obj,
    epochs=20,
    batch_size=512,
    lr=1e-3,
    patience=5,
    num_workers=8,
    seed=42,
    device="cuda:0",
    output_dir="reproduction_outputs/simulated",
):
    set_global_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    run_dir = os.path.join(output_dir, f"sim_{model_key}_seed{seed}")
    os.makedirs(run_dir, exist_ok=True)
    summary_path = os.path.join(run_dir, "summary.json")
    if os.path.exists(summary_path):
        with open(summary_path) as handle:
            cached_summary = json.load(handle)
        sp = cached_summary["test_single_pass"]
        print(
            f"==> [sim_{model_key}] RESUMED | best_ep={cached_summary['best_epoch']} | "
            f"TEST acc={sp['accuracy']:.4f} wf1={sp['weighted_f1']:.4f} mf1={sp['macro_f1']:.4f}",
            flush=True,
        )
        return cached_summary

    is_dfun = model_key.startswith("dfun")
    loss_name = "fls" if model_key.endswith("_fls") else "ce"

    use_phys_norm = model_key in ("dfun_concat_fls", "dfun_gate_stable_fls")
    phys_input = phys_array
    if use_phys_norm:
        tr_idx = np.asarray(split_obj["train_indices"], dtype=np.int64)
        phys_mean = phys_array[tr_idx].mean(axis=0, keepdims=True)
        phys_std = phys_array[tr_idx].std(axis=0, keepdims=True) + 1e-6
        phys_input = np.clip((phys_array - phys_mean) / phys_std, -10.0, 10.0).astype(np.float32)

    if model_key == "dfun_concat_fls":
        model = DFUNModel(fusion_mode="concat", physical_features_length=45, num_classes=230).to(device)
    elif model_key == "dfun_gate_stable_fls":
        model = StabilizedDFUNModel(physical_features_length=45, num_classes=230).to(device)
    elif is_dfun:
        model = DFUNModel(fusion_mode="gate", physical_features_length=45, num_classes=230).to(device)
    else:
        model = build_baseline_model(model_key).to(device)

    train_ds = SimMmapDataset(features_array, phys_input, labels_array, split_obj["train_indices"], include_phys=is_dfun)
    val_ds = SimMmapDataset(features_array, phys_input, labels_array, split_obj["val_indices"], include_phys=is_dfun)
    test_ds = SimMmapDataset(features_array, phys_input, labels_array, split_obj["test_indices"], include_phys=is_dfun)

    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
        generator=generator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    criterion = FocalLossWithLabelSmoothing(gamma=1.5, label_smoothing=0.1) if loss_name == "fls" else nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    best_val_wf1 = -1.0
    best_epoch = 0
    no_improve = 0
    best_ckpt = os.path.join(run_dir, "best_checkpoint.pth")
    best_state_cpu = None
    history = []

    print(f"\n=== Training Simulated Benchmark: {model_key} (loss={loss_name}, bs={batch_size}, lr={lr}, epochs={epochs}) ===", flush=True)
    start_all = time.time()
    for epoch in range(1, epochs + 1):
        ep_start = time.time()
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            if is_dfun:
                spectra, phys_feats, batch_labels = batch
                spectra = spectra.to(device, non_blocking=True)
                phys_feats = phys_feats.to(device, non_blocking=True)
                batch_labels = batch_labels.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(spectra, phys_feats)
                    loss = criterion(logits.float(), batch_labels)
            else:
                spectra, batch_labels = batch
                spectra = spectra.to(device, non_blocking=True)
                batch_labels = batch_labels.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(spectra)
                    loss = criterion(logits.float(), batch_labels)

            loss.backward()
            optimizer.step()

            preds = torch.argmax(logits, dim=1)
            batch_n = batch_labels.size(0)
            running_loss += float(loss.item()) * batch_n
            running_correct += int((preds == batch_labels).sum().item())
            running_total += batch_n

        scheduler.step()
        val_metrics = evaluate_sim_model(model, val_loader, criterion, device, is_dfun=is_dfun)
        ep_sec = time.time() - ep_start
        history.append(
            {
                "epoch": epoch,
                "train_loss": running_loss / running_total,
                "train_acc": running_correct / running_total,
                "val_loss": val_metrics["loss"],
                "val_acc": val_metrics["accuracy"],
                "val_wf1": val_metrics["weighted_f1"],
                "val_mf1": val_metrics["macro_f1"],
                "epoch_sec": round(ep_sec, 1),
            }
        )
        print(
            f"  [{model_key}] ep={epoch:02d}/{epochs} ({ep_sec:.1f}s) | "
            f"tr_loss={running_loss/running_total:.4f} tr_acc={running_correct/running_total:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} val_wf1={val_metrics['weighted_f1']:.4f} val_mf1={val_metrics['macro_f1']:.4f}",
            flush=True,
        )

        if val_metrics["weighted_f1"] > best_val_wf1 + 1e-5:
            best_val_wf1 = val_metrics["weighted_f1"]
            best_epoch = epoch
            no_improve = 0
            state_to_save = model.export_state_dict() if is_dfun else model.state_dict()
            best_state_cpu = {
                key: tensor.detach().cpu().clone()
                for key, tensor in state_to_save.items()
            }
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  Early stopping at epoch {epoch} (best_epoch={best_epoch})", flush=True)
                break

    elapsed_total = time.time() - start_all
    if is_dfun:
        model.load_exported_state_dict(best_state_cpu)
    else:
        model.load_state_dict(best_state_cpu)

    if model_key == "newnet":
        save_state = {
            key: (tensor.to(torch.bfloat16) if tensor.is_floating_point() else tensor)
            for key, tensor in best_state_cpu.items()
        }
        torch.save(save_state, best_ckpt)
    else:
        torch.save(best_state_cpu, best_ckpt)

    test_metrics = evaluate_sim_model(model, test_loader, criterion, device, is_dfun=is_dfun)
    summary = {
        "exp_name": f"sim_{model_key}",
        "seed": seed,
        "fusion_mode": model_key,
        "loss": loss_name,
        "online_aug": False,
        "num_train": len(split_obj["train_indices"]),
        "num_val": len(split_obj["val_indices"]),
        "num_test": len(split_obj["test_indices"]),
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "best_val_wf1": best_val_wf1,
        "elapsed_sec": round(elapsed_total, 2),
        "test_single_pass": test_metrics,
        "test_mc_dropout": None,
    }
    with open(os.path.join(run_dir, "summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
    with open(os.path.join(run_dir, "history.json"), "w") as handle:
        json.dump(history, handle, indent=2)

    print(
        f"==> [sim_{model_key}] DONE ({elapsed_total/60:.1f} min) | best_ep={best_epoch} | "
        f"TEST acc={test_metrics['accuracy']:.4f} wf1={test_metrics['weighted_f1']:.4f} "
        f"mf1={test_metrics['macro_f1']:.4f} top3={test_metrics['top3_accuracy']:.4f} "
        f"ece={test_metrics['ece']:.4f} auroc={test_metrics['entropy_auroc']:.4f} "
        f"acc@80%={test_metrics['retained_acc_80cov']:.4f}",
        flush=True,
    )
    del model, optimizer
    torch.cuda.empty_cache()
    return summary


def main():
    parser = argparse.ArgumentParser(description="Large-scale simulated_xrd_7.npz benchmark (mpid-grouped no-leak split).")
    parser.add_argument("--npz-path", default="simulated_xrd_7.npz")
    parser.add_argument("--cache-dir", default="reproduction_outputs/cache/sim")
    parser.add_argument("--output-dir", default="reproduction_outputs/simulated")
    parser.add_argument("--models", nargs="+", default=["dfun_fls", "dfun_ce", "nopoolcnn", "patchtst", "newnet"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--newnet-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--pf-workers", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    feat_npy, names_npy, labels230_npy, pf_npy = prepare_sim_cache(args.npz_path, args.cache_dir, num_workers=args.pf_workers)
    split_path = os.path.join(args.output_dir, "sim_mpid_split_seed42.json")
    split_obj = build_or_load_mpid_split(names_npy, labels230_npy, split_path, seed=args.seed)

    print("Loading unpacked arrays into RAM (201GB available -> zero disk I/O bottleneck)...", flush=True)
    features_array = np.load(feat_npy)
    phys_array = np.load(pf_npy)
    labels_array = np.load(labels230_npy)

    summaries = []
    for model_key in args.models:
        model_epochs = args.newnet_epochs if model_key == "newnet" else args.epochs
        model_bs = args.batch_size
        model_lr = 5e-4 if model_key in ("patchtst", "newnet") else args.lr
        summaries.append(
            train_sim_model(
                model_key=model_key,
                features_array=features_array,
                phys_array=phys_array,
                labels_array=labels_array,
                split_obj=split_obj,
                epochs=model_epochs,
                batch_size=model_bs,
                lr=model_lr,
                patience=args.patience,
                num_workers=args.workers,
                seed=args.seed,
                device=args.device,
                output_dir=args.output_dir,
            )
        )
        write_csv_summary(summaries, os.path.join(args.output_dir, "simulated_summary.csv"))


if __name__ == "__main__":
    main()
