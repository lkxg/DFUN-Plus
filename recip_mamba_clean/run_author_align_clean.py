import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from recip_mamba_clean.losses import RecipCleanLoss
from recip_mamba_clean.model import RecipMambaClean, gpu_physics_xrd_augment
from recip_mamba_clean.run_clean_suite import (
    CLEAN_VARIANTS,
    CleanXRDDataset,
    build_model_from_cfg,
    build_warmup_cosine,
    compute_log_prior,
    save_csv,
    set_seed,
)
from xrd_bench.data_prep_hi import (
    Q_GRID_HI,
    _resample_d_chunk_to_q_len,
    prepare_hi_res_caches,
    resample_rruff_to_q_len,
)
from xrd_bench.losses import compute_full_xrd_metrics
from xrd_bench.run_author_protocol_align import (
    augment_one_shot_classes_author,
    compute_ece,
    enable_dropout_only,
)


@torch.no_grad()
def eval_exp_aligned(model, loader, criterion, device, mc_passes: int = 0):
    model.eval()
    if mc_passes > 0:
        enable_dropout_only(model)
    total_loss, total_n = 0.0, 0
    all_logits, all_probs, all_labels = [], [], []

    for q_batch, label_batch in loader:
        q_batch = q_batch.to(device, non_blocking=True)
        label_dev = label_batch.to(device, non_blocking=True)
        if mc_passes > 0:
            probs_stack = []
            for _ in range(mc_passes):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(q_batch)
                probs_stack.append(F.softmax(out["sg_logits"].float(), dim=-1))
            probs = torch.stack(probs_stack, dim=0).mean(dim=0)
            loss_val = float(F.nll_loss(torch.log(probs.clamp(min=1e-9)), label_dev).item())
            logits_eff = torch.log(probs.clamp(min=1e-9))
        else:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(q_batch)
                loss = criterion(out, label_dev)
            loss_val = float(loss.item())
            logits_eff = out["sg_logits"].float()
            probs = F.softmax(logits_eff, dim=-1)

        cur_bs = label_dev.size(0)
        total_loss += loss_val * cur_bs
        total_n += cur_bs
        all_logits.append(logits_eff.cpu().numpy())
        all_probs.append(probs.cpu().numpy())
        all_labels.append(label_batch.numpy())

    logits_np = np.concatenate(all_logits, axis=0)
    probs_np = np.concatenate(all_probs, axis=0)
    y_true = np.concatenate(all_labels, axis=0)
    full_metrics = compute_full_xrd_metrics(logits_np, y_true, temperature=1.0)
    preds = np.argmax(probs_np, axis=1)
    conf = np.max(probs_np, axis=1)
    ent = -np.sum(probs_np * np.log(np.clip(probs_np, 1e-9, 1.0)), axis=1)
    correct = preds == y_true
    error = (~correct).astype(np.int32)
    ece10 = compute_ece(conf, correct.astype(np.float32), num_bins=10)
    auroc = float(roc_auc_score(error, ent)) if 0 < error.sum() < len(error) else float("nan")
    order = np.argsort(ent)
    k80 = max(1, int(round(len(y_true) * 0.80)))
    acc80 = float(np.mean(correct[order[:k80]]))
    return {
        "loss": total_loss / max(1, total_n),
        "accuracy": float(accuracy_score(y_true, preds)),
        "weighted_f1": float(f1_score(y_true, preds, average="weighted", zero_division=0)),
        "macro_f1": float(f1_score(y_true, preds, average="macro", zero_division=0)),
        "top3_accuracy": float(full_metrics["sg_top3"]),
        "top5_accuracy": float(full_metrics["sg_top5"]),
        "cs_acc": float(full_metrics["cs_acc"]),
        "ext_acc": float(full_metrics["ext_acc"]),
        "ece": float(ece10),
        "entropy_auroc": float(auroc),
        "retained_acc_80cov": float(acc80),
    }


def run_exp_author_single(
    exp_name: str,
    dataset_name: str,
    mode_name: str,
    variant_cfg: dict,
    q_arr,
    labels_arr,
    train_idx,
    test_idx,
    output_dir: str,
    seed: int = 42,
    epochs: int = 120,
    batch_size: int = 32,
    lr: float = 5e-4,
    init_ckpt: str = None,
    backbone_lr_mult: float = 0.25,
    run_mc50: bool = False,
    device: str = "cuda:0",
) -> dict:
    run_dir = os.path.join(output_dir, "exp_runs", f"{exp_name}_seed{seed}")
    os.makedirs(run_dir, exist_ok=True)
    summary_path = os.path.join(run_dir, "summary.json")
    if os.path.exists(summary_path):
        with open(summary_path) as handle:
            cached = json.load(handle)
        print(
            f"[SKIP cached] {exp_name} seed={seed}: best_loss_acc={cached['best_loss_acc']:.4f} "
            f"best_acc={cached['best_acc']:.4f}",
            flush=True,
        )
        return cached

    set_seed(seed)
    dev = torch.device(device)
    model = build_model_from_cfg(variant_cfg).to(dev)

    if init_ckpt is not None:
        ckpt = torch.load(init_ckpt, map_location="cpu", weights_only=False)
        state = ckpt["model_state"] if "model_state" in ckpt else ckpt
        model.load_state_dict(state, strict=False)

    criterion = RecipCleanLoss(
        class_log_prior=None,
        tau_la=0.0,
        hier_mode=variant_cfg["hier_mode"],
        w_cs=variant_cfg.get("w_cs", 0.20),
        w_ext=variant_cfg.get("w_ext", 0.25),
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

    train_loader = DataLoader(
        CleanXRDDataset(q_arr, labels_arr, train_idx),
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )
    test_loader = DataLoader(
        CleanXRDDataset(q_arr, labels_arr, test_idx),
        batch_size=128,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    best_loss = float("inf")
    best_loss_ep = 0
    best_loss_metrics = None
    best_acc = -1.0
    best_acc_ep = 0
    best_acc_metrics = None
    best_acc_state = None
    last_metrics = None
    start_time = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        for q_batch, label_batch in train_loader:
            q_batch = q_batch.to(dev, non_blocking=True)
            label_batch = label_batch.to(dev, non_blocking=True)
            if variant_cfg.get("use_phys_aug", True):
                q_batch = gpu_physics_xrd_augment(q_batch, is_sim=False)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(q_batch)
                loss = criterion(out, label_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        eval_m = eval_exp_aligned(model, test_loader, criterion, dev, mc_passes=0)
        last_metrics = eval_m
        if eval_m["loss"] < best_loss:
            best_loss = eval_m["loss"]
            best_loss_ep = ep
            best_loss_metrics = eval_m
        if eval_m["accuracy"] > best_acc:
            best_acc = eval_m["accuracy"]
            best_acc_ep = ep
            best_acc_metrics = eval_m
            best_acc_state = {key: val.detach().cpu().clone() for key, val in model.state_dict().items()}

    mc_metrics = None
    if run_mc50 and best_acc_state is not None:
        model.load_state_dict(best_acc_state)
        mc_metrics = eval_exp_aligned(model, test_loader, criterion, dev, mc_passes=50)

    elapsed = time.time() - start_time
    row = {
        "exp_name": exp_name,
        "variant": variant_cfg["name"],
        "dataset": dataset_name,
        "mode": mode_name,
        "seed": seed,
        "num_train": len(train_idx),
        "num_test": len(test_idx),
        "epochs": epochs,
        "last_acc": round(last_metrics["accuracy"], 6),
        "last_wf1": round(last_metrics["weighted_f1"], 6),
        "last_mf1": round(last_metrics["macro_f1"], 6),
        "last_ece": round(last_metrics["ece"], 6),
        "best_loss_ep": best_loss_ep,
        "best_loss_acc": round(best_loss_metrics["accuracy"], 6),
        "best_loss_wf1": round(best_loss_metrics["weighted_f1"], 6),
        "best_loss_mf1": round(best_loss_metrics["macro_f1"], 6),
        "best_loss_top3": round(best_loss_metrics["top3_accuracy"], 6),
        "best_loss_ece": round(best_loss_metrics["ece"], 6),
        "best_loss_acc80": round(best_loss_metrics["retained_acc_80cov"], 6),
        "best_acc_ep": best_acc_ep,
        "best_acc": round(best_acc_metrics["accuracy"], 6),
        "best_acc_wf1": round(best_acc_metrics["weighted_f1"], 6),
        "best_acc_mf1": round(best_acc_metrics["macro_f1"], 6),
        "best_acc_top3": round(best_acc_metrics["top3_accuracy"], 6),
        "best_acc_top5": round(best_acc_metrics["top5_accuracy"], 6),
        "best_acc_ece": round(best_acc_metrics["ece"], 6),
        "best_acc_acc80": round(best_acc_metrics["retained_acc_80cov"], 6),
        "mc50_acc": round(mc_metrics["accuracy"], 6) if mc_metrics else None,
        "mc50_wf1": round(mc_metrics["weighted_f1"], 6) if mc_metrics else None,
        "mc50_mf1": round(mc_metrics["macro_f1"], 6) if mc_metrics else None,
        "mc50_top3": round(mc_metrics["top3_accuracy"], 6) if mc_metrics else None,
        "mc50_ece": round(mc_metrics["ece"], 6) if mc_metrics else None,
        "mc50_acc80": round(mc_metrics["retained_acc_80cov"], 6) if mc_metrics else None,
        "elapsed_sec": round(elapsed, 2),
    }
    with open(summary_path, "w") as handle:
        json.dump(row, handle, indent=2)

    print(
        f"[{exp_name} | seed={seed}] ({elapsed:.1f}s) | last={row['last_acc']:.4f} (ece={row['last_ece']:.4f}) | "
        f"best_loss(ep={best_loss_ep}): acc={row['best_loss_acc']:.4f} ece={row['best_loss_ece']:.4f} | "
        f"best_acc(ep={best_acc_ep}): acc={row['best_acc']:.4f} mf1={row['best_acc_mf1']:.4f} top3={row['best_acc_top3']:.4f}",
        flush=True,
    )
    return row


def run_exp_align(variant_cfg: dict, init_ckpt: str, output_dir: str, device: str = "cuda:0"):
    op_npz = np.load("revision_results/configs/opxrd_legacy_augmented_seed42.npz")
    op_q4096 = _resample_d_chunk_to_q_len(op_npz["features"].astype(np.float32), Q_GRID_HI)
    op_y = op_npz["labels230"].astype(np.int64)
    with open("revision_results/configs/final_gate_fls_eval_split_indices.json") as handle:
        op_test_idx = sorted(json.load(handle)["indices"])
    op_test_set = set(op_test_idx)
    op_train_idx = [idx for idx in range(len(op_y)) if idx not in op_test_set]

    rr_npz = np.load("rruff_xrd.npz")
    rr_x_aug, rr_y_aug = augment_one_shot_classes_author(
        rr_npz["features"].astype(np.float32), rr_npz["labels230"].astype(np.int64), length=8500, seed=42
    )
    rr_train_idx, rr_test_idx = train_test_split(
        list(range(len(rr_y_aug))), test_size=0.2, stratify=rr_y_aug, random_state=42
    )
    rr_q4096 = resample_rruff_to_q_len(rr_x_aug.astype(np.float32), Q_GRID_HI)
    rr_y = rr_y_aug.astype(np.int64)

    vname = variant_cfg["name"]
    rows = []
    csv_path = os.path.join(output_dir, f"exp_author_align_{vname}.csv")

    for ds_name, q_arr, y_arr, tr_idx, te_idx in [
        ("opxrd_author80_20", op_q4096, op_y, op_train_idx, op_test_idx),
        ("rruff_author80_20", rr_q4096, rr_y, rr_train_idx, rr_test_idx),
    ]:
        for seed in [42, 0, 1]:
            rows.append(
                run_exp_author_single(
                    exp_name=f"{ds_name}_{vname}_scratch",
                    dataset_name=ds_name,
                    mode_name="scratch",
                    variant_cfg=variant_cfg,
                    q_arr=q_arr,
                    labels_arr=y_arr,
                    train_idx=tr_idx,
                    test_idx=te_idx,
                    output_dir=output_dir,
                    seed=seed,
                    epochs=120,
                    lr=5e-4,
                    init_ckpt=None,
                    run_mc50=(seed == 42),
                    device=device,
                )
            )
            save_csv(rows, csv_path)
        if init_ckpt and os.path.exists(init_ckpt):
            for seed in [42, 0, 1]:
                rows.append(
                    run_exp_author_single(
                        exp_name=f"{ds_name}_{vname}_ft745k",
                        dataset_name=ds_name,
                        mode_name="ft_745k",
                        variant_cfg=variant_cfg,
                        q_arr=q_arr,
                        labels_arr=y_arr,
                        train_idx=tr_idx,
                        test_idx=te_idx,
                        output_dir=output_dir,
                        seed=seed,
                        epochs=90,
                        lr=5e-4,
                        init_ckpt=init_ckpt,
                        backbone_lr_mult=0.25,
                        run_mc50=(seed == 42),
                        device=device,
                    )
                )
                save_csv(rows, csv_path)

    print(f"\n=== EXP AUTHOR ALIGN DONE ({vname}) -> {csv_path} ===", flush=True)


def main():
    parser = argparse.ArgumentParser(description="DFUN author-original 80/20 alignment for RecipMamba-Clean.")
    parser.add_argument("--variant", default="clean_aux_heads", choices=[v["name"] for v in CLEAN_VARIANTS])
    parser.add_argument(
        "--init-ckpt",
        default=None,
        help="Path to 745k pretrained checkpoint; defaults to reproduction_outputs/recip_mamba_clean/sim_mpid/sim_<variant>_seed42/best_checkpoint.pth",
    )
    parser.add_argument("--output-dir", default="reproduction_outputs/recip_mamba_clean/author_align")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    vcfg = next(v for v in CLEAN_VARIANTS if v["name"] == args.variant)
    init_ckpt = args.init_ckpt or os.path.join(
        "reproduction_outputs/recip_mamba_clean/sim_mpid",
        f"sim_{args.variant}_seed42",
        "best_checkpoint.pth",
    )
    os.makedirs(args.output_dir, exist_ok=True)
    run_exp_align(vcfg, init_ckpt=init_ckpt, output_dir=args.output_dir, device=args.device)


if __name__ == "__main__":
    main()
