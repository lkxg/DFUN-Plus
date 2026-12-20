import argparse
import json
import os
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset

from models import NewNet, NoPoolCNN, PatchTST
from models.modules.FocalLoss_LabelSmoothing import FocalLossWithLabelSmoothing
from reproduce_exp import (
    compute_ece,
    compute_selective_prediction_table,
    set_global_seed,
    write_csv_summary,
)


@dataclass
class SimpleModelConfig:
    task: str = "spg"


@dataclass
class PatchTSTConfig:
    task: str = "spg"
    patch_len: int = 64
    stride: int = 32
    d_model: int = 128
    n_heads: int = 8
    e_layers: int = 3
    d_ff: int = 256
    dropout: float = 0.2
    factor: int = 3
    output_attention: bool = False
    activation: str = "gelu"
    enc_in: int = 1


class RawXRDDataset(Dataset):
    def __init__(self, intensities, labels, indices):
        idx_arr = np.asarray(indices, dtype=np.int64)
        self.intensities = np.asarray(intensities[idx_arr], dtype=np.float32)
        self.labels = np.asarray(labels[idx_arr], dtype=np.int64)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, item_idx):
        return torch.from_numpy(self.intensities[item_idx]), int(self.labels[item_idx])


def build_baseline_model(arch_name):
    if arch_name == "nopoolcnn":
        return NoPoolCNN.Model(SimpleModelConfig())
    if arch_name == "newnet":
        model = NewNet.Model(SimpleModelConfig())
        if hasattr(model.MLP, "adacos"):
            del model.MLP.adacos
        return model
    if arch_name == "patchtst":
        return PatchTST.Model(PatchTSTConfig())
    raise ValueError(f"Unknown baseline architecture: {arch_name}")


@torch.no_grad()
def evaluate_baseline(model, data_loader, criterion, device, use_bf16=True):
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_labels = []
    all_probs = []

    for spectra, labels in data_loader:
        spectra = spectra.to(device, non_blocking=True)
        labels_dev = labels.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and str(device).startswith("cuda")):
            logits = model(spectra)
            loss_val = criterion(logits.float(), labels_dev)
        probs = F.softmax(logits.float(), dim=1)

        batch_n = labels_dev.size(0)
        total_loss += float(loss_val.item()) * batch_n
        total_samples += batch_n
        all_labels.append(labels.numpy())
        all_probs.append(probs.cpu().numpy())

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
        "gate_mean": None,
        "gate_median": None,
        "gate_std": None,
    }
    return metrics, selective_table


def run_baseline_experiment(
    exp_name,
    arch_name,
    intensities,
    labels,
    train_indices,
    val_indices,
    test_indices,
    loss_name="ce",
    seed=42,
    epochs=300,
    batch_size=64,
    learning_rate=5e-4,
    weight_decay=1e-3,
    patience=25,
    device="cuda:0",
    output_dir="reproduction_outputs/baselines",
):
    set_global_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    use_bf16 = str(device).startswith("cuda")

    run_dir = os.path.join(output_dir, f"{exp_name}_seed{seed}")
    os.makedirs(run_dir, exist_ok=True)
    summary_path = os.path.join(run_dir, "summary.json")
    if os.path.exists(summary_path):
        with open(summary_path) as handle:
            cached_summary = json.load(handle)
        sp = cached_summary["test_single_pass"]
        print(
            f"[{exp_name} | seed={seed}] RESUMED | val_wf1={cached_summary['best_val_wf1']:.4f} | "
            f"test_acc={sp['accuracy']:.4f} wf1={sp['weighted_f1']:.4f} mf1={sp['macro_f1']:.4f}",
            flush=True,
        )
        return cached_summary

    train_ds = RawXRDDataset(intensities, labels, train_indices)
    val_ds = RawXRDDataset(intensities, labels, val_indices)
    test_ds = RawXRDDataset(intensities, labels, test_indices)

    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True, generator=generator)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    model = build_baseline_model(arch_name).to(device)
    criterion = FocalLossWithLabelSmoothing(gamma=1.5, label_smoothing=0.1) if loss_name == "fls" else nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-7)

    best_val_wf1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    no_improve = 0
    best_ckpt_path = os.path.join(run_dir, "best_checkpoint.pth")
    best_state_cpu = None
    history = []

    start_time = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for spectra, batch_labels in train_loader:
            spectra = spectra.to(device, non_blocking=True)
            batch_labels = batch_labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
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
        val_metrics, _ = evaluate_baseline(model, val_loader, criterion, device, use_bf16=use_bf16)
        history.append(
            {
                "epoch": epoch,
                "train_loss": running_loss / running_total,
                "train_acc": running_correct / running_total,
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
            best_state_cpu = {
                key: tensor.detach().cpu().clone()
                for key, tensor in model.state_dict().items()
            }
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    elapsed_sec = time.time() - start_time
    model.load_state_dict(best_state_cpu)
    if arch_name == "newnet":
        save_state = {
            key: (tensor.to(torch.bfloat16) if tensor.is_floating_point() else tensor)
            for key, tensor in best_state_cpu.items()
        }
        torch.save(save_state, best_ckpt_path)
    else:
        torch.save(best_state_cpu, best_ckpt_path)
    test_metrics, selective_table = evaluate_baseline(model, test_loader, criterion, device, use_bf16=use_bf16)

    summary = {
        "exp_name": exp_name,
        "seed": seed,
        "fusion_mode": arch_name,
        "loss": loss_name,
        "online_aug": False,
        "num_train": len(train_indices),
        "num_val": len(val_indices),
        "num_test": len(test_indices),
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "best_val_wf1": best_val_wf1,
        "elapsed_sec": round(elapsed_sec, 2),
        "test_single_pass": test_metrics,
        "test_mc_dropout": None,
    }

    with open(os.path.join(run_dir, "summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
    with open(os.path.join(run_dir, "history.json"), "w") as handle:
        json.dump(history, handle, indent=2)
    with open(os.path.join(run_dir, "selective_single_pass.json"), "w") as handle:
        json.dump(selective_table, handle, indent=2)

    print(
        f"[{exp_name} | seed={seed}] best_ep={best_epoch}/{len(history)} ({elapsed_sec:.1f}s) | "
        f"val_wf1={best_val_wf1:.4f} | "
        f"test_acc={test_metrics['accuracy']:.4f} wf1={test_metrics['weighted_f1']:.4f} "
        f"mf1={test_metrics['macro_f1']:.4f} top3={test_metrics['top3_accuracy']:.4f} "
        f"ece={test_metrics['ece']:.4f} auroc={test_metrics['entropy_auroc']:.4f} "
        f"acc@80%={test_metrics['retained_acc_80cov']:.4f}",
        flush=True,
    )
    del model, optimizer
    torch.cuda.empty_cache()
    return summary


def main():
    parser = argparse.ArgumentParser(description="Run NoPoolCNN, NewNet, PatchTST baselines on opXRD and RRUFF.")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 0, 1])
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", default="reproduction_outputs/baselines")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    leg_npz = np.load("revision_results/configs/opxrd_legacy_augmented_seed42.npz")
    leg_int = leg_npz["features"].astype(np.float32)
    leg_lbl = leg_npz["labels230"].astype(np.int64)
    with open("revision_results/missing_ablation_training/configs/splits/legacy_augmented_train_val_test_seed42.json") as handle:
        leg_split = json.load(handle)

    raw_npz = np.load("experiment_xrd.npz")
    raw_int = raw_npz["features"].astype(np.float32)
    raw_lbl = raw_npz["labels230"].astype(np.int64)
    with open("revision_results/missing_ablation_training/configs/splits/raw_no_aug_train_val_test_seed42.json") as handle:
        raw_split = json.load(handle)

    rruff_npz = np.load("rruff_xrd.npz")
    rruff_int = rruff_npz["features"].astype(np.float32)
    rruff_lbl = rruff_npz["labels230"].astype(np.int64)
    with open("reproduction_outputs/rruff/rruff_split_seed42.json") as handle:
        rruff_split = json.load(handle)

    opxrd_summaries = []
    print("\n=== opXRD Baseline Models (legacy 245 & raw 239) ===", flush=True)
    for arch_name in ["nopoolcnn", "newnet", "patchtst"]:
        for seed in args.seeds:
            opxrd_summaries.append(
                run_baseline_experiment(
                    exp_name=f"opxrd_leg_{arch_name}",
                    arch_name=arch_name,
                    intensities=leg_int,
                    labels=leg_lbl,
                    train_indices=leg_split["train_indices"],
                    val_indices=leg_split["val_indices"],
                    test_indices=leg_split["test_indices"],
                    loss_name="ce",
                    seed=seed,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    learning_rate=args.lr,
                    patience=args.patience,
                    device=args.device,
                    output_dir=os.path.join(args.output_dir, "opxrd"),
                )
            )
        opxrd_summaries.append(
            run_baseline_experiment(
                exp_name=f"opxrd_raw_{arch_name}",
                arch_name=arch_name,
                intensities=raw_int,
                labels=raw_lbl,
                train_indices=raw_split["train_indices"],
                val_indices=raw_split["val_indices"],
                test_indices=raw_split["test_indices"],
                loss_name="ce",
                seed=42,
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.lr,
                patience=args.patience,
                device=args.device,
                output_dir=os.path.join(args.output_dir, "opxrd"),
            )
        )
    write_csv_summary(opxrd_summaries, os.path.join(args.output_dir, "opxrd_baselines_summary.csv"))

    rruff_summaries = []
    print("\n=== RRUFF Baseline Models (strict no-leak 190) ===", flush=True)
    for arch_name in ["nopoolcnn", "newnet", "patchtst"]:
        for seed in args.seeds:
            rruff_summaries.append(
                run_baseline_experiment(
                    exp_name=f"rruff_{arch_name}",
                    arch_name=arch_name,
                    intensities=rruff_int,
                    labels=rruff_lbl,
                    train_indices=rruff_split["train_indices"],
                    val_indices=rruff_split["val_indices"],
                    test_indices=rruff_split["test_indices"],
                    loss_name="ce",
                    seed=seed,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    learning_rate=args.lr,
                    patience=args.patience,
                    device=args.device,
                    output_dir=os.path.join(args.output_dir, "rruff"),
                )
            )
    write_csv_summary(rruff_summaries, os.path.join(args.output_dir, "rruff_baselines_summary.csv"))


if __name__ == "__main__":
    main()
