import argparse
import collections
import csv
import json
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset

from models import PhyNetCNN
from models.modules.FocalLoss_LabelSmoothing import FocalLossWithLabelSmoothing
from utils.HybridFeatureDataset import extract_physical_features


def set_global_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def get_d_grid(dataset_name, d_grid_order="legacy"):
    if dataset_name == "rruff":
        return np.linspace(5.0, 90.0, 8500, dtype=np.float64)
    asc_grid = np.linspace(0.889, 17.659, 5000, dtype=np.float64)
    if d_grid_order == "ascending":
        return asc_grid
    return np.flip(asc_grid).copy()


_EXTRACT_D_GRID = None
_EXTRACT_NUM_PEAKS = 10


def _init_extract_worker(d_grid, num_peaks):
    global _EXTRACT_D_GRID, _EXTRACT_NUM_PEAKS
    _EXTRACT_D_GRID = d_grid
    _EXTRACT_NUM_PEAKS = num_peaks


def _extract_chunk(intensities_chunk):
    output = np.empty((len(intensities_chunk), _EXTRACT_NUM_PEAKS * 4 + 5), dtype=np.float32)
    for row_idx in range(len(intensities_chunk)):
        output[row_idx] = extract_physical_features(
            _EXTRACT_D_GRID,
            intensities_chunk[row_idx],
            num_peaks=_EXTRACT_NUM_PEAKS,
        ).astype(np.float32)
    return output


def get_or_build_physical_features(intensities, d_grid, cache_path, num_workers=16, num_peaks=10):
    if os.path.exists(cache_path):
        cached = np.load(cache_path)
        if cached.shape == (len(intensities), num_peaks * 4 + 5):
            return cached.astype(np.float32, copy=False)

    os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
    worker_count = min(max(1, num_workers), os.cpu_count() or 1, len(intensities))
    chunks = np.array_split(intensities, worker_count)
    with ProcessPoolExecutor(
        max_workers=worker_count,
        initializer=_init_extract_worker,
        initargs=(d_grid, num_peaks),
    ) as executor:
        results = list(executor.map(_extract_chunk, chunks))
    physical_features = np.concatenate(results, axis=0).astype(np.float32)
    np.save(cache_path, physical_features)
    return physical_features


def safe_normalise_spectrum(spectrum):
    min_val = float(np.min(spectrum))
    max_val = float(np.max(spectrum))
    if max_val - min_val <= 1e-12:
        return np.zeros_like(spectrum, dtype=np.float32)
    return ((spectrum - min_val) / (max_val - min_val) * 100.0).astype(np.float32)


def apply_spectrum_augmentation(spectrum, rng, block_size=50, max_shift=10, elim_prob=0.1, scale_prob=0.2, shift_prob=0.2):
    augmented = spectrum.astype(np.float32, copy=True)
    length = len(augmented)

    if rng.random() < elim_prob:
        random_window = rng.choice(np.array([0.0, 0.0, 1.0], dtype=np.float32), size=block_size)
        mask = np.tile(random_window, length // block_size + 1)[:length]
        candidate = augmented * mask
        if np.max(candidate) > 0:
            augmented = candidate

    if rng.random() < scale_prob:
        num_blocks = length // block_size
        for block_idx in range(num_blocks):
            if rng.random() < 0.1:
                scale_factor = rng.uniform(0.7, 1.3)
                start_idx = block_idx * block_size
                augmented[start_idx : start_idx + block_size] *= scale_factor

    if rng.random() < shift_prob:
        shift = int(rng.integers(-max_shift, max_shift + 1))
        if shift > 0:
            shifted = np.zeros_like(augmented)
            shifted[:-shift] = augmented[shift:]
            augmented = shifted
        elif shift < 0:
            abs_shift = -shift
            shifted = np.zeros_like(augmented)
            shifted[abs_shift:] = augmented[:-abs_shift]
            augmented = shifted

    return safe_normalise_spectrum(augmented)


class CachedHybridDataset(Dataset):
    def __init__(
        self,
        intensities,
        physical_features,
        labels,
        indices,
        d_grid=None,
        online_aug=False,
        few_shot_threshold=3,
        aug_max_shift=10,
        seed=42,
    ):
        self.indices = np.asarray(indices, dtype=np.int64)
        self.intensities = np.asarray(intensities[self.indices], dtype=np.float32)
        self.physical_features = np.asarray(physical_features[self.indices], dtype=np.float32)
        self.labels = np.asarray(labels[self.indices], dtype=np.int64)
        self.d_grid = d_grid
        self.online_aug = online_aug
        self.aug_max_shift = aug_max_shift
        self.rng = np.random.default_rng(seed)

        class_counts = collections.Counter(self.labels.tolist())
        self.few_shot_classes = {
            int(cls_id) for cls_id, count in class_counts.items() if count <= few_shot_threshold
        }

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, item_idx):
        spectrum = self.intensities[item_idx]
        phys_feat = self.physical_features[item_idx]
        label = int(self.labels[item_idx])

        if self.online_aug and label in self.few_shot_classes:
            spectrum = apply_spectrum_augmentation(
                spectrum,
                self.rng,
                block_size=50,
                max_shift=self.aug_max_shift,
                elim_prob=0.1,
                scale_prob=0.2,
                shift_prob=0.2,
            )
            phys_feat = extract_physical_features(self.d_grid, spectrum, num_peaks=10).astype(np.float32)

        return (
            {
                "raw_xrd": torch.from_numpy(spectrum),
                "physical_features": torch.from_numpy(phys_feat),
            },
            label,
        )


class DFUNModel(nn.Module):
    def __init__(self, fusion_mode="gate", physical_features_length=45, num_classes=230):
        super().__init__()
        self.fusion_mode = fusion_mode
        if fusion_mode in ("gate", "concat"):
            self.core = PhyNetCNN.Model(
                physical_features_length=physical_features_length,
                num_classes=num_classes,
            )
        elif fusion_mode == "xrd_only":
            self.cnn_branch = nn.Sequential(
                nn.Conv1d(1, 40, 100, 5),
                nn.BatchNorm1d(40),
                nn.ReLU(),
                nn.Dropout(0.4),
                nn.Conv1d(40, 80, 50, 5),
                nn.BatchNorm1d(80),
                nn.ReLU(),
                nn.Dropout(0.4),
                nn.Conv1d(80, 80, 25, 2),
                nn.BatchNorm1d(80),
                nn.ReLU(),
                nn.Dropout(0.4),
            )
            self.classifier_head = nn.Sequential(
                nn.Linear(12160, 2300),
                nn.ReLU(),
                nn.Dropout(0.5),
                nn.Linear(2300, 1150),
                nn.ReLU(),
                nn.Dropout(0.5),
                nn.Linear(1150, num_classes),
            )
        elif fusion_mode == "peak_only":
            self.mlp_branch = nn.Sequential(
                nn.Linear(physical_features_length, 128),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(128, 64),
                nn.ReLU(),
            )
            self.classifier_head = nn.Sequential(
                nn.Linear(64, 256),
                nn.ReLU(),
                nn.Dropout(0.4),
                nn.Linear(256, num_classes),
            )
        else:
            raise ValueError(f"Unsupported fusion_mode: {fusion_mode}")

    def forward(self, raw_xrd, phys_feats, return_gate=False):
        if self.fusion_mode == "gate":
            x_xrd = F.interpolate(raw_xrd.unsqueeze(1), size=8500, mode="linear", align_corners=False)
            xrd_features = self.core.cnn_branch(x_xrd).reshape(x_xrd.shape[0], -1)
            phys_features = self.core.mlp_branch(phys_feats)
            gate_input = torch.cat((xrd_features, phys_features), dim=1)
            gate_weight = self.core.gating_network(gate_input)
            merged = torch.cat((gate_weight * xrd_features, (1.0 - gate_weight) * phys_features), dim=1)
            logits = self.core.classifier_head(merged)
            if return_gate:
                return logits, gate_weight.squeeze(-1)
            return logits

        if self.fusion_mode == "concat":
            x_xrd = F.interpolate(raw_xrd.unsqueeze(1), size=8500, mode="linear", align_corners=False)
            xrd_features = self.core.cnn_branch(x_xrd).reshape(x_xrd.shape[0], -1)
            phys_features = self.core.mlp_branch(phys_feats)
            merged = torch.cat((xrd_features, phys_features), dim=1)
            logits = self.core.classifier_head(merged)
            if return_gate:
                return logits, None
            return logits

        if self.fusion_mode == "xrd_only":
            x_xrd = F.interpolate(raw_xrd.unsqueeze(1), size=8500, mode="linear", align_corners=False)
            xrd_features = self.cnn_branch(x_xrd).reshape(x_xrd.shape[0], -1)
            logits = self.classifier_head(xrd_features)
            if return_gate:
                return logits, None
            return logits

        phys_features = self.mlp_branch(phys_feats)
        logits = self.classifier_head(phys_features)
        if return_gate:
            return logits, None
        return logits

    def export_state_dict(self):
        if self.fusion_mode in ("gate", "concat"):
            return self.core.state_dict()
        return self.state_dict()

    def load_exported_state_dict(self, state_dict):
        if self.fusion_mode in ("gate", "concat"):
            self.core.load_state_dict(state_dict)
        else:
            self.load_state_dict(state_dict)


def build_class_aware_split(labels, test_fraction=0.2, val_fraction=0.2, seed=42):
    rng = np.random.default_rng(seed)
    class_to_indices = collections.defaultdict(list)
    for sample_idx, label in enumerate(labels):
        class_to_indices[int(label)].append(sample_idx)

    train_indices = []
    val_indices = []
    test_indices = []

    for label in sorted(class_to_indices.keys()):
        cls_indices = list(class_to_indices[label])
        rng.shuffle(cls_indices)
        count = len(cls_indices)
        if count == 1:
            train_indices.extend(cls_indices)
        elif count == 2:
            train_indices.append(cls_indices[0])
            test_indices.append(cls_indices[1])
        elif count == 3:
            train_indices.append(cls_indices[0])
            val_indices.append(cls_indices[1])
            test_indices.append(cls_indices[2])
        else:
            n_test = max(1, int(round(count * test_fraction)))
            remaining = count - n_test
            n_val = max(1, int(round(remaining * val_fraction)))
            if remaining - n_val < 1:
                n_val = max(0, remaining - 1)
            test_indices.extend(cls_indices[:n_test])
            val_indices.extend(cls_indices[n_test : n_test + n_val])
            train_indices.extend(cls_indices[n_test + n_val :])

    return sorted(train_indices), sorted(val_indices), sorted(test_indices)


def enable_dropout_only(model):
    for module in model.modules():
        if isinstance(module, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d)):
            module.train()


def compute_ece(confidences, correct_flags, num_bins=10):
    bin_boundaries = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    for bin_idx in range(num_bins):
        in_bin = (confidences > bin_boundaries[bin_idx]) & (confidences <= bin_boundaries[bin_idx + 1])
        prop_in_bin = float(np.mean(in_bin))
        if prop_in_bin > 0.0:
            acc_in_bin = float(np.mean(correct_flags[in_bin]))
            conf_in_bin = float(np.mean(confidences[in_bin]))
            ece += abs(acc_in_bin - conf_in_bin) * prop_in_bin
    return float(ece)


def compute_selective_prediction_table(true_labels, probs, entropies, coverages=(1.0, 0.95, 0.90, 0.85, 0.80, 0.70, 0.60)):
    preds = np.argmax(probs, axis=1)
    top3_indices = np.argsort(probs, axis=1)[:, -3:]
    top3_hits = np.array([true_labels[idx] in top3_indices[idx] for idx in range(len(true_labels))], dtype=bool)
    sorted_order = np.argsort(entropies)
    total_samples = len(true_labels)
    rows = []
    for target_cov in coverages:
        keep_count = max(1, int(round(total_samples * target_cov)))
        retained_idx = sorted_order[:keep_count]
        rejected_idx = sorted_order[keep_count:]
        ret_true = true_labels[retained_idx]
        ret_pred = preds[retained_idx]
        ret_acc = float(accuracy_score(ret_true, ret_pred))
        ret_wf1 = float(f1_score(ret_true, ret_pred, average="weighted", zero_division=0))
        ret_mf1 = float(f1_score(ret_true, ret_pred, average="macro", zero_division=0))
        ret_top3 = float(np.mean(top3_hits[retained_idx]))
        rej_err = (
            float(np.mean(preds[rejected_idx] != true_labels[rejected_idx]))
            if len(rejected_idx) > 0
            else None
        )
        rows.append(
            {
                "target_coverage": target_cov,
                "actual_coverage": keep_count / total_samples,
                "num_retained": keep_count,
                "num_rejected": len(rejected_idx),
                "retained_accuracy": ret_acc,
                "retained_weighted_f1": ret_wf1,
                "retained_macro_f1": ret_mf1,
                "retained_top3_accuracy": ret_top3,
                "risk": 1.0 - ret_acc,
                "mean_entropy_retained": float(np.mean(entropies[retained_idx])),
                "mean_entropy_rejected": float(np.mean(entropies[rejected_idx])) if len(rejected_idx) > 0 else None,
                "error_rate_rejected": rej_err,
            }
        )
    return rows


@torch.no_grad()
def evaluate_model(model, data_loader, criterion, device, mc_passes=0):
    model.eval()
    if mc_passes > 0:
        enable_dropout_only(model)

    total_loss = 0.0
    total_samples = 0
    all_labels = []
    all_probs = []
    all_gates = []

    for inputs_dict, labels in data_loader:
        raw_xrd = inputs_dict["raw_xrd"].to(device, non_blocking=True)
        phys_feats = inputs_dict["physical_features"].to(device, non_blocking=True)
        labels_dev = labels.to(device, non_blocking=True)

        if mc_passes > 0:
            pass_probs = []
            pass_gates = []
            for _ in range(mc_passes):
                logits, gate_val = model(raw_xrd, phys_feats, return_gate=True)
                pass_probs.append(F.softmax(logits, dim=1))
                if gate_val is not None:
                    pass_gates.append(gate_val)
            mean_probs = torch.stack(pass_probs, dim=0).mean(dim=0)
            loss_val = float(F.nll_loss(torch.log(mean_probs.clamp(min=1e-9)), labels_dev).item())
            gate_out = torch.stack(pass_gates, dim=0).mean(dim=0) if pass_gates else None
        else:
            logits, gate_out = model(raw_xrd, phys_feats, return_gate=True)
            loss_val = float(criterion(logits, labels_dev).item())
            mean_probs = F.softmax(logits, dim=1)

        batch_size = labels_dev.size(0)
        total_loss += loss_val * batch_size
        total_samples += batch_size
        all_labels.append(labels.numpy())
        all_probs.append(mean_probs.cpu().numpy())
        if gate_out is not None:
            all_gates.append(gate_out.cpu().numpy())

    true_labels = np.concatenate(all_labels, axis=0)
    probs = np.concatenate(all_probs, axis=0)
    preds = np.argmax(probs, axis=1)
    confidences = np.max(probs, axis=1)
    entropies = -np.sum(probs * np.log(np.clip(probs, 1e-9, 1.0)), axis=1)
    correct_flags = preds == true_labels
    error_flags = (~correct_flags).astype(np.int32)

    top3_indices = np.argsort(probs, axis=1)[:, -3:]
    top3_acc = float(np.mean([true_labels[idx] in top3_indices[idx] for idx in range(len(true_labels))]))

    one_hot = np.eye(probs.shape[1], dtype=np.float32)[true_labels]
    brier_score = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))
    ece = compute_ece(confidences, correct_flags.astype(np.float32), num_bins=10)

    if 0 < error_flags.sum() < len(error_flags):
        entropy_auroc = float(roc_auc_score(error_flags, entropies))
        entropy_aupr = float(average_precision_score(error_flags, entropies))
        maxprob_auroc = float(roc_auc_score(error_flags, 1.0 - confidences))
        maxprob_aupr = float(average_precision_score(error_flags, 1.0 - confidences))
    else:
        entropy_auroc = entropy_aupr = maxprob_auroc = maxprob_aupr = float("nan")

    selective_table = compute_selective_prediction_table(true_labels, probs, entropies)
    cov80_row = next(row for row in selective_table if abs(row["target_coverage"] - 0.80) < 1e-6)

    metrics = {
        "loss": total_loss / total_samples,
        "accuracy": float(accuracy_score(true_labels, preds)),
        "weighted_f1": float(f1_score(true_labels, preds, average="weighted", zero_division=0)),
        "macro_f1": float(f1_score(true_labels, preds, average="macro", zero_division=0)),
        "top3_accuracy": top3_acc,
        "ece": ece,
        "brier_score": brier_score,
        "mean_entropy": float(np.mean(entropies)),
        "mean_entropy_correct": float(np.mean(entropies[correct_flags])) if np.any(correct_flags) else float("nan"),
        "mean_entropy_incorrect": float(np.mean(entropies[~correct_flags])) if np.any(~correct_flags) else float("nan"),
        "entropy_auroc": entropy_auroc,
        "entropy_aupr": entropy_aupr,
        "maxprob_auroc": maxprob_auroc,
        "maxprob_aupr": maxprob_aupr,
        "retained_acc_80cov": cov80_row["retained_accuracy"],
        "retained_wf1_80cov": cov80_row["retained_weighted_f1"],
        "num_samples": int(total_samples),
        "num_classes_eval": int(len(np.unique(true_labels))),
    }

    if all_gates:
        gates = np.concatenate(all_gates, axis=0)
        metrics["gate_mean"] = float(np.mean(gates))
        metrics["gate_median"] = float(np.median(gates))
        metrics["gate_std"] = float(np.std(gates))
    else:
        metrics["gate_mean"] = None
        metrics["gate_median"] = None
        metrics["gate_std"] = None

    return metrics, selective_table


def run_single_experiment(
    exp_name,
    intensities,
    physical_features,
    labels,
    train_indices,
    val_indices,
    test_indices,
    d_grid,
    fusion_mode="gate",
    loss_name="fls",
    online_aug=False,
    aug_max_shift=10,
    seed=42,
    epochs=300,
    batch_size=64,
    learning_rate=5e-4,
    weight_decay=1e-3,
    patience=25,
    device="cuda",
    output_dir="reproduction_outputs",
    run_mc_dropout=False,
    mc_passes=50,
):
    set_global_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    run_dir = os.path.join(output_dir, f"{exp_name}_seed{seed}")
    os.makedirs(run_dir, exist_ok=True)

    train_dataset = CachedHybridDataset(
        intensities,
        physical_features,
        labels,
        train_indices,
        d_grid=d_grid,
        online_aug=online_aug,
        few_shot_threshold=3,
        aug_max_shift=aug_max_shift,
        seed=seed,
    )
    val_dataset = CachedHybridDataset(intensities, physical_features, labels, val_indices, online_aug=False)
    test_dataset = CachedHybridDataset(intensities, physical_features, labels, test_indices, online_aug=False)

    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        generator=generator,
    )
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    model = DFUNModel(fusion_mode=fusion_mode, physical_features_length=45, num_classes=230).to(device)
    criterion = FocalLossWithLabelSmoothing(gamma=1.5, label_smoothing=0.1) if loss_name == "fls" else nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-7)

    best_val_wf1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    no_improve = 0
    best_ckpt_path = os.path.join(run_dir, "best_checkpoint.pth")
    history = []

    start_time = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for inputs_dict, batch_labels in train_loader:
            raw_xrd = inputs_dict["raw_xrd"].to(device, non_blocking=True)
            phys_feats = inputs_dict["physical_features"].to(device, non_blocking=True)
            batch_labels = batch_labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(raw_xrd, phys_feats)
            loss = criterion(logits, batch_labels)
            loss.backward()
            optimizer.step()

            preds = torch.argmax(logits, dim=1)
            batch_n = batch_labels.size(0)
            running_loss += float(loss.item()) * batch_n
            running_correct += int((preds == batch_labels).sum().item())
            running_total += batch_n

        scheduler.step()
        train_loss = running_loss / running_total
        train_acc = running_correct / running_total

        val_metrics, _ = evaluate_model(model, val_loader, criterion, device, mc_passes=0)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_metrics["loss"],
                "val_acc": val_metrics["accuracy"],
                "val_wf1": val_metrics["weighted_f1"],
                "val_mf1": val_metrics["macro_f1"],
            }
        )

        improved = (val_metrics["weighted_f1"] > best_val_wf1 + 1e-6) or (
            abs(val_metrics["weighted_f1"] - best_val_wf1) <= 1e-6 and val_metrics["loss"] < best_val_loss
        )
        if improved:
            best_val_wf1 = val_metrics["weighted_f1"]
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            no_improve = 0
            torch.save(model.export_state_dict(), best_ckpt_path)
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    elapsed_sec = time.time() - start_time
    model.load_exported_state_dict(torch.load(best_ckpt_path, map_location=device, weights_only=True))

    test_metrics, selective_table = evaluate_model(model, test_loader, criterion, device, mc_passes=0)
    mc_metrics = None
    mc_selective_table = None
    if run_mc_dropout:
        set_global_seed(seed)
        mc_metrics, mc_selective_table = evaluate_model(model, test_loader, criterion, device, mc_passes=mc_passes)

    summary = {
        "exp_name": exp_name,
        "seed": seed,
        "fusion_mode": fusion_mode,
        "loss": loss_name,
        "online_aug": online_aug,
        "num_train": len(train_indices),
        "num_val": len(val_indices),
        "num_test": len(test_indices),
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "best_val_wf1": best_val_wf1,
        "elapsed_sec": round(elapsed_sec, 2),
        "test_single_pass": test_metrics,
        "test_mc_dropout": mc_metrics,
    }

    with open(os.path.join(run_dir, "summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
    with open(os.path.join(run_dir, "history.json"), "w") as handle:
        json.dump(history, handle, indent=2)
    with open(os.path.join(run_dir, "selective_single_pass.json"), "w") as handle:
        json.dump(selective_table, handle, indent=2)
    if mc_selective_table is not None:
        with open(os.path.join(run_dir, "selective_mc_dropout.json"), "w") as handle:
            json.dump(mc_selective_table, handle, indent=2)

    print(
        f"[{exp_name} | seed={seed}] best_ep={best_epoch}/{len(history)} ({elapsed_sec:.1f}s) | "
        f"val_wf1={best_val_wf1:.4f} | "
        f"test_acc={test_metrics['accuracy']:.4f} wf1={test_metrics['weighted_f1']:.4f} "
        f"mf1={test_metrics['macro_f1']:.4f} top3={test_metrics['top3_accuracy']:.4f} "
        f"auroc={test_metrics['entropy_auroc']:.4f} acc@80%={test_metrics['retained_acc_80cov']:.4f}"
        + (
            f" | MC({mc_passes}) acc={mc_metrics['accuracy']:.4f} wf1={mc_metrics['weighted_f1']:.4f} "
            f"ece={mc_metrics['ece']:.4f} auroc={mc_metrics['entropy_auroc']:.4f}"
            if mc_metrics is not None
            else ""
        ),
        flush=True,
    )
    return summary


def augment_train_only_one_shot(intensities, labels, train_indices, d_grid, seed=42, aug_max_shift=10):
    rng = np.random.default_rng(seed)
    train_labels = labels[train_indices]
    counts = collections.Counter(train_labels.tolist())
    singleton_classes = {cls_id for cls_id, cnt in counts.items() if cnt == 1}
    extra_intensities = []
    extra_labels = []
    for idx in train_indices:
        label = int(labels[idx])
        if label in singleton_classes:
            aug_spec = apply_spectrum_augmentation(
                intensities[idx],
                rng,
                block_size=50,
                max_shift=aug_max_shift,
                elim_prob=0.1,
                scale_prob=0.2,
                shift_prob=0.2,
            )
            extra_intensities.append(aug_spec)
            extra_labels.append(label)
    if not extra_intensities:
        return intensities, labels, train_indices, None

    extra_intensities_np = np.asarray(extra_intensities, dtype=np.float32)
    extra_labels_np = np.asarray(extra_labels, dtype=np.int64)
    extra_phys = np.asarray(
        [extract_physical_features(d_grid, spec, num_peaks=10) for spec in extra_intensities_np],
        dtype=np.float32,
    )
    orig_len = len(labels)
    merged_intensities = np.concatenate([intensities.astype(np.float32), extra_intensities_np], axis=0)
    merged_labels = np.concatenate([labels.astype(np.int64), extra_labels_np], axis=0)
    new_train_indices = list(train_indices) + list(range(orig_len, orig_len + len(extra_labels_np)))
    return merged_intensities, merged_labels, new_train_indices, extra_phys


def write_csv_summary(summaries, csv_path):
    fieldnames = [
        "exp_name",
        "seed",
        "fusion_mode",
        "loss",
        "online_aug",
        "num_train",
        "num_val",
        "num_test",
        "best_epoch",
        "best_val_wf1",
        "test_accuracy",
        "test_weighted_f1",
        "test_macro_f1",
        "test_top3_accuracy",
        "test_ece",
        "test_brier",
        "test_mean_entropy",
        "test_entropy_auroc",
        "test_maxprob_auroc",
        "test_retained_acc_80cov",
        "test_gate_mean",
        "mc_accuracy",
        "mc_weighted_f1",
        "mc_macro_f1",
        "mc_ece",
        "mc_brier",
        "mc_entropy_auroc",
        "mc_retained_acc_80cov",
        "elapsed_sec",
    ]
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    with open(csv_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for item in summaries:
            single_pass = item["test_single_pass"]
            mc_eval = item["test_mc_dropout"] or {}
            writer.writerow(
                {
                    "exp_name": item["exp_name"],
                    "seed": item["seed"],
                    "fusion_mode": item["fusion_mode"],
                    "loss": item["loss"],
                    "online_aug": item["online_aug"],
                    "num_train": item["num_train"],
                    "num_val": item["num_val"],
                    "num_test": item["num_test"],
                    "best_epoch": item["best_epoch"],
                    "best_val_wf1": round(item["best_val_wf1"], 6),
                    "test_accuracy": round(single_pass["accuracy"], 6),
                    "test_weighted_f1": round(single_pass["weighted_f1"], 6),
                    "test_macro_f1": round(single_pass["macro_f1"], 6),
                    "test_top3_accuracy": round(single_pass["top3_accuracy"], 6),
                    "test_ece": round(single_pass["ece"], 6),
                    "test_brier": round(single_pass["brier_score"], 6),
                    "test_mean_entropy": round(single_pass["mean_entropy"], 6),
                    "test_entropy_auroc": round(single_pass["entropy_auroc"], 6),
                    "test_maxprob_auroc": round(single_pass["maxprob_auroc"], 6),
                    "test_retained_acc_80cov": round(single_pass["retained_acc_80cov"], 6),
                    "test_gate_mean": round(single_pass["gate_mean"], 6) if single_pass["gate_mean"] is not None else "",
                    "mc_accuracy": round(mc_eval["accuracy"], 6) if mc_eval else "",
                    "mc_weighted_f1": round(mc_eval["weighted_f1"], 6) if mc_eval else "",
                    "mc_macro_f1": round(mc_eval["macro_f1"], 6) if mc_eval else "",
                    "mc_ece": round(mc_eval["ece"], 6) if mc_eval else "",
                    "mc_brier": round(mc_eval["brier_score"], 6) if mc_eval else "",
                    "mc_entropy_auroc": round(mc_eval["entropy_auroc"], 6) if mc_eval else "",
                    "mc_retained_acc_80cov": round(mc_eval["retained_acc_80cov"], 6) if mc_eval else "",
                    "elapsed_sec": item["elapsed_sec"],
                }
            )


def run_opxrd_suite(args):
    output_dir = os.path.join(args.output_dir, "opxrd")
    cache_dir = os.path.join(args.output_dir, "cache")
    os.makedirs(output_dir, exist_ok=True)

    raw_npz = np.load("experiment_xrd.npz")
    raw_intensities = raw_npz["features"].astype(np.float32)
    raw_labels = raw_npz["labels230"].astype(np.int64)

    leg_npz = np.load("revision_results/configs/opxrd_legacy_augmented_seed42.npz")
    leg_intensities = leg_npz["features"].astype(np.float32)
    leg_labels = leg_npz["labels230"].astype(np.int64)

    with open("revision_results/missing_ablation_training/configs/splits/raw_no_aug_train_val_test_seed42.json") as handle:
        raw_split = json.load(handle)
    with open("revision_results/missing_ablation_training/configs/splits/legacy_augmented_train_val_test_seed42.json") as handle:
        leg_split = json.load(handle)

    d_grid_legacy = get_d_grid("experiment", "legacy")
    d_grid_asc = get_d_grid("experiment", "ascending")

    raw_pf_legacy = get_or_build_physical_features(
        raw_intensities, d_grid_legacy, os.path.join(cache_dir, "opxrd_raw_pf_legacy.npy"), num_workers=args.workers
    )
    raw_pf_asc = get_or_build_physical_features(
        raw_intensities, d_grid_asc, os.path.join(cache_dir, "opxrd_raw_pf_ascending.npy"), num_workers=args.workers
    )
    leg_pf_legacy = get_or_build_physical_features(
        leg_intensities, d_grid_legacy, os.path.join(cache_dir, "opxrd_leg_pf_legacy.npy"), num_workers=args.workers
    )

    summaries = []

    ablation_specs = [
        ("opxrd_01_cnn_only_raw", "raw", "xrd_only", "ce", False),
        ("opxrd_02_peaks_only_raw", "raw", "peak_only", "ce", False),
        ("opxrd_03_cnn_peaks_concat_raw", "raw", "concat", "ce", False),
        ("opxrd_04_cnn_peaks_gate_raw", "raw", "gate", "ce", False),
        ("opxrd_05_cnn_aug_leg", "leg", "xrd_only", "ce", False),
        ("opxrd_06_cnn_aug_fls_no_peak_leg", "leg", "xrd_only", "fls", False),
        ("opxrd_07_cnn_aug_peaks_concat_leg", "leg", "concat", "ce", False),
        ("opxrd_08_cnn_aug_peaks_gate_ce_leg", "leg", "gate", "ce", True),
        ("opxrd_09_dfun_full_gate_fls_leg", "leg", "gate", "fls", True),
    ]

    print("\n=== opXRD Full 9-Config Ablation Reproduction (seed=42) ===", flush=True)
    for name, split_kind, fusion_mode, loss_name, do_mc in ablation_specs:
        if split_kind == "raw":
            intensities, phys_feats, labels, split_obj = raw_intensities, raw_pf_legacy, raw_labels, raw_split
        else:
            intensities, phys_feats, labels, split_obj = leg_intensities, leg_pf_legacy, leg_labels, leg_split
        summaries.append(
            run_single_experiment(
                exp_name=name,
                intensities=intensities,
                physical_features=phys_feats,
                labels=labels,
                train_indices=split_obj["train_indices"],
                val_indices=split_obj["val_indices"],
                test_indices=split_obj["test_indices"],
                d_grid=d_grid_legacy,
                fusion_mode=fusion_mode,
                loss_name=loss_name,
                online_aug=False,
                seed=42,
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.lr,
                patience=args.patience,
                device=args.device,
                output_dir=output_dir,
                run_mc_dropout=do_mc,
                mc_passes=args.mc_passes,
            )
        )

    print("\n=== opXRD Multi-Seed Robustness & Clean Bug-Fixed Comparison ===", flush=True)
    for seed in args.seeds:
        if seed != 42:
            summaries.append(
                run_single_experiment(
                    exp_name="opxrd_08_cnn_aug_peaks_gate_ce_leg",
                    intensities=leg_intensities,
                    physical_features=leg_pf_legacy,
                    labels=leg_labels,
                    train_indices=leg_split["train_indices"],
                    val_indices=leg_split["val_indices"],
                    test_indices=leg_split["test_indices"],
                    d_grid=d_grid_legacy,
                    fusion_mode="gate",
                    loss_name="ce",
                    seed=seed,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    learning_rate=args.lr,
                    patience=args.patience,
                    device=args.device,
                    output_dir=output_dir,
                    run_mc_dropout=False,
                )
            )
            summaries.append(
                run_single_experiment(
                    exp_name="opxrd_09_dfun_full_gate_fls_leg",
                    intensities=leg_intensities,
                    physical_features=leg_pf_legacy,
                    labels=leg_labels,
                    train_indices=leg_split["train_indices"],
                    val_indices=leg_split["val_indices"],
                    test_indices=leg_split["test_indices"],
                    d_grid=d_grid_legacy,
                    fusion_mode="gate",
                    loss_name="fls",
                    seed=seed,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    learning_rate=args.lr,
                    patience=args.patience,
                    device=args.device,
                    output_dir=output_dir,
                    run_mc_dropout=True,
                    mc_passes=args.mc_passes,
                )
            )

        aug_int, aug_lbl, aug_train_idx, extra_pf = augment_train_only_one_shot(
            raw_intensities, raw_labels, raw_split["train_indices"], d_grid_asc, seed=seed, aug_max_shift=10
        )
        merged_pf = np.concatenate([raw_pf_asc, extra_pf], axis=0) if extra_pf is not None else raw_pf_asc
        summaries.append(
            run_single_experiment(
                exp_name="opxrd_10_dfun_clean_noleak_asc_trainaug",
                intensities=aug_int,
                physical_features=merged_pf,
                labels=aug_lbl,
                train_indices=aug_train_idx,
                val_indices=raw_split["val_indices"],
                test_indices=raw_split["test_indices"],
                d_grid=d_grid_asc,
                fusion_mode="gate",
                loss_name="fls",
                online_aug=True,
                aug_max_shift=10,
                seed=seed,
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.lr,
                patience=args.patience,
                device=args.device,
                output_dir=output_dir,
                run_mc_dropout=(seed == 42),
                mc_passes=args.mc_passes,
            )
        )

    write_csv_summary(summaries, os.path.join(output_dir, "opxrd_summary.csv"))
    return summaries


def run_rruff_suite(args):
    output_dir = os.path.join(args.output_dir, "rruff")
    cache_dir = os.path.join(args.output_dir, "cache")
    os.makedirs(output_dir, exist_ok=True)

    rruff_npz = np.load("rruff_xrd.npz")
    intensities = rruff_npz["features"].astype(np.float32)
    labels = rruff_npz["labels230"].astype(np.int64)
    d_grid = get_d_grid("rruff", "ascending")

    phys_features = get_or_build_physical_features(
        intensities, d_grid, os.path.join(cache_dir, "rruff_pf.npy"), num_workers=args.workers
    )

    train_idx, val_idx, test_idx = build_class_aware_split(labels, test_fraction=0.2, val_fraction=0.2, seed=42)
    split_meta = {
        "dataset": "rruff_xrd.npz",
        "protocol": "strict_no_leak_class_aware_train_val_test",
        "seed": 42,
        "num_total": len(labels),
        "num_train": len(train_idx),
        "num_val": len(val_idx),
        "num_test": len(test_idx),
        "train_indices": train_idx,
        "val_indices": val_idx,
        "test_indices": test_idx,
    }
    with open(os.path.join(output_dir, "rruff_split_seed42.json"), "w") as handle:
        json.dump(split_meta, handle, indent=2)

    summaries = []
    rruff_specs = [
        ("rruff_01_cnn_only_ce", "xrd_only", "ce", False, False),
        ("rruff_02_peaks_only_ce", "peak_only", "ce", False, False),
        ("rruff_03_cnn_peaks_concat_ce", "concat", "ce", False, False),
        ("rruff_04_cnn_peaks_gate_ce", "gate", "ce", False, True),
        ("rruff_05_dfun_gate_fls", "gate", "fls", False, True),
        ("rruff_06_dfun_gate_fls_trainaug", "gate", "fls", True, True),
    ]

    print(
        f"\n=== RRUFF Strictly Leak-Free Benchmark "
        f"(train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}) ===",
        flush=True,
    )
    for name, fusion_mode, loss_name, use_online_aug, run_multi_seed in rruff_specs:
        run_seeds = args.seeds if run_multi_seed else [42]
        for seed in run_seeds:
            if use_online_aug:
                aug_int, aug_lbl, aug_train_idx, extra_pf = augment_train_only_one_shot(
                    intensities, labels, train_idx, d_grid, seed=seed, aug_max_shift=5
                )
                merged_pf = np.concatenate([phys_features, extra_pf], axis=0) if extra_pf is not None else phys_features
            else:
                aug_int, aug_lbl, aug_train_idx, merged_pf = intensities, labels, train_idx, phys_features

            summaries.append(
                run_single_experiment(
                    exp_name=name,
                    intensities=aug_int,
                    physical_features=merged_pf,
                    labels=aug_lbl,
                    train_indices=aug_train_idx,
                    val_indices=val_idx,
                    test_indices=test_idx,
                    d_grid=d_grid,
                    fusion_mode=fusion_mode,
                    loss_name=loss_name,
                    online_aug=use_online_aug,
                    aug_max_shift=5,
                    seed=seed,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    learning_rate=args.lr,
                    patience=args.patience,
                    device=args.device,
                    output_dir=output_dir,
                    run_mc_dropout=(seed == 42 and fusion_mode == "gate"),
                    mc_passes=args.mc_passes,
                )
            )

    write_csv_summary(summaries, os.path.join(output_dir, "rruff_summary.csv"))
    return summaries


def main():
    parser = argparse.ArgumentParser(description="Normative DFUN reproduction suite for opXRD and RRUFF.")
    parser.add_argument("--suite", choices=["opxrd", "rruff", "both"], default="both")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 0, 1, 2, 3])
    parser.add_argument("--mc-passes", type=int, default=50)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", default="reproduction_outputs")
    args = parser.parse_args()

    if args.suite in ("opxrd", "both"):
        run_opxrd_suite(args)
    if args.suite in ("rruff", "both"):
        run_rruff_suite(args)


if __name__ == "__main__":
    main()
