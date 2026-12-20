import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset

from recip_mamba_clean.losses import RecipCleanLoss
from recip_mamba_clean.model import RecipMambaClean, gpu_physics_xrd_augment
from xrd_bench.data_prep_hi import prepare_hi_res_caches
from xrd_bench.losses import compute_full_xrd_metrics, fit_temperature


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class CleanXRDDataset(Dataset):
    def __init__(self, q_arr, labels_arr, indices):
        self.q_arr = q_arr
        self.labels_arr = labels_arr
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item_idx):
        row_idx = int(self.indices[item_idx])
        q_spec = np.array(self.q_arr[row_idx], dtype=np.float32, copy=True)
        label = int(self.labels_arr[row_idx])
        return q_spec, label


def build_warmup_cosine(optimizer, total_epochs: int, warmup_epochs: int = 2, min_ratio: float = 0.01):
    def lr_lambda(ep_idx):
        if ep_idx < warmup_epochs:
            return float(ep_idx + 1) / float(max(1, warmup_epochs))
        prog = float(ep_idx - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + np.cos(np.pi * prog))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def save_csv(rows, csv_path: str):
    if not rows:
        return
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def compute_log_prior(labels_arr: np.ndarray, train_idx) -> np.ndarray:
    train_labels = labels_arr[np.asarray(train_idx, dtype=np.int64)]
    counts = np.bincount(train_labels, minlength=230).astype(np.float64)
    probs = (counts + 1.0) / (counts.sum() + 230.0)
    return np.log(probs).astype(np.float32)


@torch.no_grad()
def collect_sg_logits(model, loader, device, logit_offset: torch.Tensor = None):
    model.eval()
    all_logits, all_labels = [], []
    for q_batch, label_batch in loader:
        q_batch = q_batch.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            outputs = model(q_batch)
        logits = outputs["sg_logits"].float()
        if logit_offset is not None:
            logits = logits + logit_offset
        all_logits.append(logits.cpu().numpy())
        all_labels.append(label_batch.numpy())
    return np.concatenate(all_logits, axis=0), np.concatenate(all_labels, axis=0)


def build_model_from_cfg(variant_cfg: dict, drop_override=None, drop_path_override=None) -> RecipMambaClean:
    return RecipMambaClean(
        seq_len=variant_cfg["seq_len"],
        d_model=variant_cfg.get("d_model", 256),
        n_layers=variant_cfg.get("n_layers", 4),
        use_tophat=variant_cfg.get("use_tophat", True),
        coord_mode=variant_cfg.get("coord_mode", "q_q2"),
        hier_mode=variant_cfg.get("hier_mode", "aux_heads"),
        drop=variant_cfg.get("drop", 0.15) if drop_override is None else drop_override,
        drop_path=variant_cfg.get("drop_path", 0.12) if drop_path_override is None else drop_path_override,
    )


def train_eval_clean(
    run_name: str,
    variant_cfg: dict,
    q_arr,
    labels_arr,
    train_idx,
    val_idx,
    test_idx,
    output_dir: str,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    warmup_epochs: int,
    patience: int,
    seed: int,
    is_sim: bool,
    use_phys_aug: bool = True,
    tau_la: float = 0.25,
    init_ckpt: str = None,
    backbone_lr_mult: float = 0.25,
    num_workers: int = 8,
    device: str = "cuda:0",
) -> dict:
    run_dir = os.path.join(output_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)
    summary_path = os.path.join(run_dir, "summary.json")
    ckpt_path = os.path.join(run_dir, "best_checkpoint.pth")

    if os.path.exists(summary_path) and os.path.exists(ckpt_path):
        with open(summary_path) as handle:
            cached = json.load(handle)
        metrics = cached["test_metrics"]
        print(
            f"[SKIP cached] {run_name}: SG_acc={metrics['sg_acc']:.4f} "
            f"WF1={metrics['sg_wf1']:.4f} MF1={metrics['sg_mf1']:.4f} ECE={metrics['ece']:.4f}->{metrics['ece_tscaled']:.4f}",
            flush=True,
        )
        return cached

    set_seed(seed)
    dev = torch.device(device)
    model = build_model_from_cfg(variant_cfg).to(dev)
    n_params = sum(param.numel() for param in model.parameters())

    if init_ckpt is not None:
        ckpt = torch.load(init_ckpt, map_location="cpu", weights_only=False)
        state = ckpt["model_state"] if "model_state" in ckpt else ckpt
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing or unexpected:
            print(f"  [Init {run_name}] missing={len(missing)} unexpected={len(unexpected)}", flush=True)

    log_prior_np = compute_log_prior(labels_arr, train_idx) if (is_sim and tau_la > 0.0) else None
    log_prior_t = torch.tensor(log_prior_np, device=dev, dtype=torch.float32) if log_prior_np is not None else None
    eval_offset = (tau_la * log_prior_t).view(1, -1) if (is_sim and log_prior_t is not None) else None

    criterion = RecipCleanLoss(
        class_log_prior=log_prior_t,
        tau_la=tau_la if is_sim else 0.0,
        hier_mode=variant_cfg["hier_mode"],
        w_cs=variant_cfg.get("w_cs", 0.20),
        w_ext=variant_cfg.get("w_ext", 0.25),
    ).to(dev)

    if init_ckpt is not None and backbone_lr_mult != 1.0:
        head_params, backbone_params = [], []
        for param_name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if param_name.startswith("head."):
                head_params.append(param)
            else:
                backbone_params.append(param)
        optimizer = torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": lr * backbone_lr_mult},
                {"params": head_params, "lr": lr},
            ],
            weight_decay=weight_decay,
        )
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    scheduler = build_warmup_cosine(optimizer, epochs, warmup_epochs=warmup_epochs, min_ratio=0.01)

    train_ds = CleanXRDDataset(q_arr, labels_arr, train_idx)
    val_ds = CleanXRDDataset(q_arr, labels_arr, val_idx)
    test_ds = CleanXRDDataset(q_arr, labels_arr, test_idx)

    eff_workers = num_workers if is_sim else min(4, num_workers)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=is_sim,
        num_workers=eff_workers,
        pin_memory=True,
        persistent_workers=(eff_workers > 0 and is_sim),
    )
    eval_bs = max(batch_size, 512) if is_sim else 128
    val_loader = DataLoader(val_ds, batch_size=eval_bs, shuffle=False, num_workers=eff_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=eval_bs, shuffle=False, num_workers=eff_workers, pin_memory=True)

    best_score = -1.0
    best_ep = 0
    stale = 0
    log_every = 1 if is_sim else 15
    t_all = time.time()

    print(
        f"\n=== [{run_name}] variant={variant_cfg['name']} ({n_params/1e6:.2f}M, L={variant_cfg['seq_len']}, "
        f"hier={variant_cfg['hier_mode']}, coord={variant_cfg['coord_mode']}, tophat={variant_cfg['use_tophat']}) "
        f"| tr={len(train_idx)} val={len(val_idx)} te={len(test_idx)} | ep={epochs} bs={batch_size} lr={lr} "
        f"aug={use_phys_aug} la={tau_la if is_sim else 0.0} ===",
        flush=True,
    )

    for ep in range(1, epochs + 1):
        ep_start = time.time()
        model.train()
        tr_loss_sum, tr_correct, tr_count = 0.0, 0, 0

        for q_batch, label_batch in train_loader:
            q_batch = q_batch.to(dev, non_blocking=True)
            label_batch = label_batch.to(dev, non_blocking=True)

            if use_phys_aug:
                q_batch = gpu_physics_xrd_augment(q_batch, is_sim=is_sim)
            elif is_sim:
                bsz, slen = q_batch.shape
                do_cut = torch.rand(bsz, 1, device=dev) < 0.20
                if do_cut.any():
                    q_vals = torch.linspace(0.056628, 1.124859, slen, device=dev).view(1, slen)
                    q_cut = 0.85 + 0.12 * torch.rand(bsz, 1, device=dev)
                    q_batch = q_batch.masked_fill((q_vals > q_cut) & do_cut, 0.0)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                outputs = model(q_batch)
                loss = criterion(outputs, label_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            cur_bs = label_batch.size(0)
            tr_loss_sum += float(loss.item()) * cur_bs
            pred_logits = outputs["sg_logits"].float() + (eval_offset if eval_offset is not None else 0.0)
            tr_correct += int((pred_logits.argmax(dim=-1) == label_batch).sum().item())
            tr_count += cur_bs

        scheduler.step()

        val_logits, val_labels = collect_sg_logits(model, val_loader, dev, logit_offset=eval_offset)
        val_preds = np.argmax(val_logits, axis=1)
        val_acc = float(np.mean(val_preds == val_labels))
        val_wf1 = float(f1_score(val_labels, val_preds, average="weighted", zero_division=0))
        val_mf1 = float(f1_score(val_labels, val_preds, average="macro", zero_division=0))

        score = val_wf1 if is_sim else (0.5 * val_wf1 + 0.5 * val_acc)
        if score > best_score + 1e-5:
            best_score = score
            best_ep = ep
            stale = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "variant_cfg": variant_cfg,
                    "log_prior": log_prior_np,
                    "tau_la": tau_la if is_sim else 0.0,
                    "best_epoch": ep,
                    "best_val_wf1": val_wf1,
                },
                ckpt_path,
            )
        else:
            stale += 1

        if ep == 1 or ep % log_every == 0 or ep == epochs:
            print(
                f"  [{run_name}] ep={ep:03d}/{epochs} ({time.time() - ep_start:.1f}s) | "
                f"tr_loss={tr_loss_sum / max(1, tr_count):.4f} tr_acc={tr_correct / max(1, tr_count):.4f} | "
                f"val_acc={val_acc:.4f} val_wf1={val_wf1:.4f} val_mf1={val_mf1:.4f}",
                flush=True,
            )
        if stale >= patience:
            print(f"  Early stop at ep={ep} (best_ep={best_ep}, best_score={best_score:.4f})", flush=True)
            break

    best_ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    model.load_state_dict(best_ckpt["model_state"])
    val_logits, val_labels = collect_sg_logits(model, val_loader, dev, logit_offset=eval_offset)
    temp = fit_temperature(val_logits, val_labels)
    test_logits, test_labels = collect_sg_logits(model, test_loader, dev, logit_offset=eval_offset)
    test_metrics = compute_full_xrd_metrics(test_logits, test_labels, temperature=temp)

    debiased_metrics = None
    if is_sim and eval_offset is not None:
        raw_test_logits, _ = collect_sg_logits(model, test_loader, dev, logit_offset=None)
        debiased_metrics = compute_full_xrd_metrics(raw_test_logits, test_labels, temperature=1.0)

    elapsed_min = (time.time() - t_all) / 60.0
    summary = {
        "run_name": run_name,
        "variant": variant_cfg["name"],
        "seq_len": variant_cfg["seq_len"],
        "hier_mode": variant_cfg["hier_mode"],
        "coord_mode": variant_cfg["coord_mode"],
        "use_tophat": variant_cfg["use_tophat"],
        "seed": seed,
        "n_params": n_params,
        "best_epoch": best_ep,
        "elapsed_min": round(elapsed_min, 2),
        "test_metrics": test_metrics,
        "debiased_metrics": debiased_metrics,
    }
    with open(summary_path, "w") as handle:
        json.dump(summary, handle, indent=2)

    tm = test_metrics
    extra = f" | Debiased MF1={debiased_metrics['sg_mf1']:.4f}" if debiased_metrics else ""
    print(
        f"==> [{run_name}] DONE ({elapsed_min:.2f} min) | best_ep={best_ep} | "
        f"SG_acc={tm['sg_acc']:.4f} WF1={tm['sg_wf1']:.4f} MF1={tm['sg_mf1']:.4f} "
        f"Top3={tm['sg_top3']:.4f} Top5={tm['sg_top5']:.4f} | CS={tm['cs_acc']:.4f} Ext={tm['ext_acc']:.4f} "
        f"Dist={tm['mean_cryst_dist']:.3f} | ECE={tm['ece']:.4f}->{tm['ece_tscaled']:.4f} (T={tm['temperature']:.2f}) "
        f"Acc@80={tm['retained_acc_80cov']:.4f}{extra}",
        flush=True,
    )
    return summary


@torch.no_grad()
def eval_zero_shot(variant_cfg, ckpt_path, ds_name, q_arr, labels_arr, val_idx, test_idx, device="cuda:0"):
    dev = torch.device(device)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_model_from_cfg(variant_cfg, drop_override=0.0, drop_path_override=0.0).to(dev)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    val_loader = DataLoader(CleanXRDDataset(q_arr, labels_arr, val_idx), batch_size=128, shuffle=False)
    test_loader = DataLoader(CleanXRDDataset(q_arr, labels_arr, test_idx), batch_size=128, shuffle=False)

    log_prior = ckpt.get("log_prior", None)
    tau_la = float(ckpt.get("tau_la", 0.0))

    val_raw, val_y = collect_sg_logits(model, val_loader, dev, logit_offset=None)
    test_raw, test_y = collect_sg_logits(model, test_loader, dev, logit_offset=None)

    rows = []
    modes = [("raw_posterior", tau_la if log_prior is not None else 0.0)]
    if log_prior is not None:
        modes.append(("prior_debiased_uniform", -(1.0 - tau_la)))

    for mode_name, coeff in modes:
        offset = (coeff * log_prior[None, :]) if (log_prior is not None and abs(coeff) > 1e-6) else 0.0
        val_lg = val_raw + offset
        test_lg = test_raw + offset
        temp = fit_temperature(val_lg, val_y)
        tm = compute_full_xrd_metrics(test_lg, test_y, temperature=temp)
        rows.append({"variant": variant_cfg["name"], "dataset": ds_name, "mode": mode_name, **tm})
        print(
            f"  [Zero-Shot {variant_cfg['name']} -> {ds_name} ({mode_name})] "
            f"SG_acc={tm['sg_acc']:.4f} WF1={tm['sg_wf1']:.4f} MF1={tm['sg_mf1']:.4f} "
            f"Top3={tm['sg_top3']:.4f} Top5={tm['sg_top5']:.4f} CS={tm['cs_acc']:.4f} "
            f"ECE={tm['ece']:.4f}->{tm['ece_tscaled']:.4f}",
            flush=True,
        )
    return rows


def summary_to_row(summary: dict) -> dict:
    tm = summary["test_metrics"]
    row = {
        "run_name": summary["run_name"],
        "variant": summary["variant"],
        "seq_len": summary["seq_len"],
        "hier_mode": summary["hier_mode"],
        "coord_mode": summary["coord_mode"],
        "use_tophat": summary["use_tophat"],
        "seed": summary["seed"],
        "n_params_m": round(summary["n_params"] / 1e6, 2),
        "best_epoch": summary["best_epoch"],
        "elapsed_min": summary["elapsed_min"],
    }
    for key in [
        "sg_acc",
        "sg_wf1",
        "sg_mf1",
        "sg_top3",
        "sg_top5",
        "cs_acc",
        "cent_acc",
        "ext_acc",
        "mean_cryst_dist",
        "ece",
        "ece_tscaled",
        "temperature",
        "entropy_auroc",
        "retained_acc_80cov",
    ]:
        row[key] = round(float(tm[key]), 4) if tm.get(key) is not None else None
    row["debiased_mf1"] = (
        round(float(summary["debiased_metrics"]["sg_mf1"]), 4) if summary.get("debiased_metrics") else None
    )
    return row


CLEAN_VARIANTS = [
    {
        "name": "clean_aux_heads",
        "seq_len": 4096,
        "d_model": 256,
        "n_layers": 4,
        "use_tophat": True,
        "coord_mode": "q_q2",
        "hier_mode": "aux_heads",
        "use_phys_aug": True,
        "tau_la": 0.25,
        "sim_epochs": 25,
        "ft_seeds": [42, 0, 1, 2, 3],
        "run_scratch": True,
    },
    {
        "name": "clean_marginal",
        "seq_len": 4096,
        "d_model": 256,
        "n_layers": 4,
        "use_tophat": True,
        "coord_mode": "q_q2",
        "hier_mode": "marginal",
        "use_phys_aug": True,
        "tau_la": 0.25,
        "sim_epochs": 25,
        "ft_seeds": [42, 0, 1, 2, 3],
        "run_scratch": True,
    },
    {
        "name": "ablation_wo_coords",
        "seq_len": 4096,
        "d_model": 256,
        "n_layers": 4,
        "use_tophat": True,
        "coord_mode": "none",
        "hier_mode": "aux_heads",
        "use_phys_aug": True,
        "tau_la": 0.25,
        "sim_epochs": 18,
        "ft_seeds": [42, 0, 1],
        "run_scratch": False,
    },
    {
        "name": "ablation_q_only",
        "seq_len": 4096,
        "d_model": 256,
        "n_layers": 4,
        "use_tophat": True,
        "coord_mode": "q",
        "hier_mode": "aux_heads",
        "use_phys_aug": True,
        "tau_la": 0.25,
        "sim_epochs": 18,
        "ft_seeds": [42, 0, 1],
        "run_scratch": False,
    },
    {
        "name": "ablation_sg_only",
        "seq_len": 4096,
        "d_model": 256,
        "n_layers": 4,
        "use_tophat": True,
        "coord_mode": "q_q2",
        "hier_mode": "none",
        "use_phys_aug": True,
        "tau_la": 0.25,
        "sim_epochs": 18,
        "ft_seeds": [42, 0, 1],
        "run_scratch": False,
    },
    {
        "name": "ablation_wo_physaug",
        "seq_len": 4096,
        "d_model": 256,
        "n_layers": 4,
        "use_tophat": True,
        "coord_mode": "q_q2",
        "hier_mode": "aux_heads",
        "use_phys_aug": False,
        "tau_la": 0.25,
        "sim_epochs": 18,
        "ft_seeds": [42, 0, 1],
        "run_scratch": False,
    },
    {
        "name": "ablation_wo_tophat",
        "seq_len": 4096,
        "d_model": 256,
        "n_layers": 4,
        "use_tophat": False,
        "coord_mode": "q_q2",
        "hier_mode": "aux_heads",
        "use_phys_aug": True,
        "tau_la": 0.25,
        "sim_epochs": 18,
        "ft_seeds": [42, 0, 1],
        "run_scratch": False,
    },
]


def main():
    parser = argparse.ArgumentParser(description="RecipMamba-Clean streamlined validation & ablation suite.")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["clean_aux_heads", "clean_marginal"],
        help="Variant names to execute (pass 'all' to run all 7 variants).",
    )
    parser.add_argument("--sim-bs", type=int, default=512)
    parser.add_argument("--exp-epochs", type=int, default=160)
    parser.add_argument("--ft-epochs", type=int, default=90)
    parser.add_argument("--output-dir", default="reproduction_outputs/recip_mamba_clean")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    selected_names = [v["name"] for v in CLEAN_VARIANTS] if "all" in args.variants else args.variants
    caches = prepare_hi_res_caches()
    os.makedirs(args.output_dir, exist_ok=True)

    with open("reproduction_outputs/simulated/sim_mpid_split_seed42.json") as handle:
        sim_split = json.load(handle)
    with open("revision_results/missing_ablation_training/configs/splits/raw_no_aug_train_val_test_seed42.json") as handle:
        op_split = json.load(handle)
    with open("reproduction_outputs/rruff/rruff_split_seed42.json") as handle:
        rr_split = json.load(handle)

    sim_y = np.load("reproduction_outputs/cache/sim/labels230.npy")
    op_y = np.load("experiment_xrd.npz")["labels230"].astype(np.int64)
    rr_y = np.load("rruff_xrd.npz")["labels230"].astype(np.int64)

    sim_q4096 = np.load(caches["sim_q4096"])
    op_q4096 = np.load(caches["opxrd_raw_q4096"])
    rr_q4096 = np.load(caches["rruff_q4096"])

    sim_rows, zs_rows = [], []
    op_scratch_rows, rr_scratch_rows = [], []
    op_ft_rows, rr_ft_rows = [], []

    for vcfg in CLEAN_VARIANTS:
        if vcfg["name"] not in selected_names:
            continue
        vname = vcfg["name"]

        sim_run_name = f"sim_{vname}_seed42"
        sim_summary = train_eval_clean(
            run_name=sim_run_name,
            variant_cfg=vcfg,
            q_arr=sim_q4096,
            labels_arr=sim_y,
            train_idx=sim_split["train_idx"],
            val_idx=sim_split["val_idx"],
            test_idx=sim_split["test_idx"],
            output_dir=os.path.join(args.output_dir, "sim_mpid"),
            epochs=vcfg["sim_epochs"],
            batch_size=args.sim_bs,
            lr=1e-3,
            weight_decay=1.5e-2,
            warmup_epochs=2,
            patience=6,
            seed=42,
            is_sim=True,
            use_phys_aug=vcfg["use_phys_aug"],
            tau_la=vcfg["tau_la"],
            num_workers=8,
            device=args.device,
        )
        sim_rows.append(summary_to_row(sim_summary))
        save_csv(sim_rows, os.path.join(args.output_dir, "sim_summary.csv"))

        sim_ckpt = os.path.join(args.output_dir, "sim_mpid", sim_run_name, "best_checkpoint.pth")

        zs_rows.extend(
            eval_zero_shot(vcfg, sim_ckpt, "opxrd_raw", op_q4096, op_y, op_split["val_indices"], op_split["test_indices"], device=args.device)
        )
        zs_rows.extend(
            eval_zero_shot(vcfg, sim_ckpt, "rruff", rr_q4096, rr_y, rr_split["val_idx"], rr_split["test_idx"], device=args.device)
        )
        save_csv(zs_rows, os.path.join(args.output_dir, "zeroshot_summary.csv"))

        if vcfg.get("run_scratch", False):
            for seed in [42, 0, 1]:
                op_sc = train_eval_clean(
                    run_name=f"opxrd_scratch_{vname}_seed{seed}",
                    variant_cfg=vcfg,
                    q_arr=op_q4096,
                    labels_arr=op_y,
                    train_idx=op_split["train_indices"],
                    val_idx=op_split["val_indices"],
                    test_idx=op_split["test_indices"],
                    output_dir=os.path.join(args.output_dir, "exp_scratch"),
                    epochs=args.exp_epochs,
                    batch_size=32,
                    lr=5e-4,
                    weight_decay=2e-2,
                    warmup_epochs=5,
                    patience=35,
                    seed=seed,
                    is_sim=False,
                    use_phys_aug=vcfg["use_phys_aug"],
                    tau_la=0.0,
                    device=args.device,
                )
                op_scratch_rows.append(summary_to_row(op_sc))
                save_csv(op_scratch_rows, os.path.join(args.output_dir, "opxrd_scratch_summary.csv"))

                rr_sc = train_eval_clean(
                    run_name=f"rruff_scratch_{vname}_seed{seed}",
                    variant_cfg=vcfg,
                    q_arr=rr_q4096,
                    labels_arr=rr_y,
                    train_idx=rr_split["train_idx"],
                    val_idx=rr_split["val_idx"],
                    test_idx=rr_split["test_idx"],
                    output_dir=os.path.join(args.output_dir, "exp_scratch"),
                    epochs=args.exp_epochs,
                    batch_size=32,
                    lr=5e-4,
                    weight_decay=2e-2,
                    warmup_epochs=5,
                    patience=35,
                    seed=seed,
                    is_sim=False,
                    use_phys_aug=vcfg["use_phys_aug"],
                    tau_la=0.0,
                    device=args.device,
                )
                rr_scratch_rows.append(summary_to_row(rr_sc))
                save_csv(rr_scratch_rows, os.path.join(args.output_dir, "rruff_scratch_summary.csv"))

        for seed in vcfg["ft_seeds"]:
            op_ft = train_eval_clean(
                run_name=f"opxrd_ft_{vname}_seed{seed}",
                variant_cfg=vcfg,
                q_arr=op_q4096,
                labels_arr=op_y,
                train_idx=op_split["train_indices"],
                val_idx=op_split["val_indices"],
                test_idx=op_split["test_indices"],
                output_dir=os.path.join(args.output_dir, "sim2real"),
                epochs=args.ft_epochs,
                batch_size=32,
                lr=5e-4,
                weight_decay=2e-2,
                warmup_epochs=3,
                patience=25,
                seed=seed,
                is_sim=False,
                use_phys_aug=vcfg["use_phys_aug"],
                tau_la=0.0,
                init_ckpt=sim_ckpt,
                backbone_lr_mult=0.25,
                device=args.device,
            )
            op_ft_rows.append(summary_to_row(op_ft))
            save_csv(op_ft_rows, os.path.join(args.output_dir, "opxrd_ft_summary.csv"))

            rr_ft = train_eval_clean(
                run_name=f"rruff_ft_{vname}_seed{seed}",
                variant_cfg=vcfg,
                q_arr=rr_q4096,
                labels_arr=rr_y,
                train_idx=rr_split["train_idx"],
                val_idx=rr_split["val_idx"],
                test_idx=rr_split["test_idx"],
                output_dir=os.path.join(args.output_dir, "sim2real"),
                epochs=args.ft_epochs,
                batch_size=32,
                lr=5e-4,
                weight_decay=2e-2,
                warmup_epochs=3,
                patience=25,
                seed=seed,
                is_sim=False,
                use_phys_aug=vcfg["use_phys_aug"],
                tau_la=0.0,
                init_ckpt=sim_ckpt,
                backbone_lr_mult=0.25,
                device=args.device,
            )
            rr_ft_rows.append(summary_to_row(rr_ft))
            save_csv(rr_ft_rows, os.path.join(args.output_dir, "rruff_ft_summary.csv"))

    with open(os.path.join(args.output_dir, "CLEAN_SUITE_DONE.ok"), "w") as handle:
        handle.write("ok\n")
    print("\n=== RECIPMAMBA-CLEAN SUITE COMPLETED ===", flush=True)


if __name__ == "__main__":
    main()
