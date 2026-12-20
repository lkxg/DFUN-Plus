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

from xrd_bench.data_prep_hi import prepare_hi_res_caches
from xrd_bench.losses import compute_full_xrd_metrics, fit_temperature
from xrd_bench.recip_mamba import (
    CrystalPairedBatchSampler,
    RecipMamba,
    RecipMambaJointLoss,
    gpu_physics_xrd_augment,
)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class QOnlyXRDDataset(Dataset):
    def __init__(self, q_arr, labels_arr, indices, mpid_arr=None):
        self.q_arr = q_arr
        self.labels_arr = labels_arr
        self.indices = np.asarray(indices, dtype=np.int64)
        self.mpid_arr = mpid_arr

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item_idx):
        idx = int(self.indices[item_idx])
        q = np.array(self.q_arr[idx], dtype=np.float32, copy=True)
        y = int(self.labels_arr[idx])
        m = int(self.mpid_arr[idx]) if self.mpid_arr is not None else -1
        return q, y, m


def build_warmup_cosine(optimizer, total_epochs: int, warmup_epochs: int = 2, min_ratio: float = 0.01):
    def lr_lambda(ep_idx):
        if ep_idx < warmup_epochs:
            return float(ep_idx + 1) / float(max(1, warmup_epochs))
        prog = float(ep_idx - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + np.cos(np.pi * prog))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def append_or_rewrite_csv(rows, csv_path):
    if not rows:
        return
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    keys = list(rows[0].keys())
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


@torch.no_grad()
def collect_sg_logits(model, loader, device, logit_offset: torch.Tensor = None):
    model.eval()
    all_logits, all_labels = [], []
    for q, y, _ in loader:
        q = q.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(q)
        lg = out["sg_logits"].float()
        if logit_offset is not None:
            lg = lg + logit_offset
        all_logits.append(lg.cpu().numpy())
        all_labels.append(y.numpy())
    return np.concatenate(all_logits, axis=0), np.concatenate(all_labels, axis=0)


def compute_log_prior(labels_arr: np.ndarray, train_idx) -> np.ndarray:
    tr_y = labels_arr[np.asarray(train_idx, dtype=np.int64)]
    counts = np.bincount(tr_y, minlength=230).astype(np.float64)
    probs = (counts + 1.0) / (counts.sum() + 230.0)
    return np.log(probs).astype(np.float32)


def train_eval_recipmamba(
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
    mpid_arr=None,
    use_phys_aug: bool = True,
    w_con: float = 0.0,
    tau_la: float = 0.0,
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
        with open(summary_path) as f:
            s = json.load(f)
        print(
            f"[SKIP cached] {run_name}: SG_acc={s['test_metrics']['sg_acc']:.4f} "
            f"WF1={s['test_metrics']['sg_wf1']:.4f} MF1={s['test_metrics']['sg_mf1']:.4f}",
            flush=True,
        )
        return s

    set_seed(seed)
    dev = torch.device(device)
    model = RecipMamba(
        seq_len=variant_cfg["seq_len"],
        d_model=variant_cfg.get("d_model", 288),
        n_layers=variant_cfg.get("n_layers", 4),
        use_kan=variant_cfg.get("use_kan", True),
        use_tophat=variant_cfg.get("use_tophat", True),
        drop=variant_cfg.get("drop", 0.15),
        drop_path=variant_cfg.get("drop_path", 0.12),
    ).to(dev)
    n_params = sum(p.numel() for p in model.parameters())

    if init_ckpt is not None:
        ckpt = torch.load(init_ckpt, map_location="cpu", weights_only=False)
        state = ckpt["model_state"] if "model_state" in ckpt else ckpt
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing or unexpected:
            print(f"  [Init {run_name}] missing={len(missing)} unexpected={len(unexpected)}", flush=True)

    log_prior_np = compute_log_prior(labels_arr, train_idx) if (is_sim and tau_la > 0.0) else None
    log_prior_t = torch.tensor(log_prior_np, device=dev, dtype=torch.float32) if log_prior_np is not None else None
    eval_offset = (tau_la * log_prior_t).view(1, -1) if (is_sim and log_prior_t is not None) else None

    criterion = RecipMambaJointLoss(
        class_log_prior=log_prior_t,
        tau_la=tau_la if is_sim else 0.0,
        w_con=w_con if is_sim else 0.0,
        con_temp=0.10,
        use_hierarchy=variant_cfg.get("use_hierarchy", True),
        use_topo=variant_cfg.get("use_topo", True),
    ).to(dev)

    if init_ckpt is not None and backbone_lr_mult != 1.0:
        head_params, bb_params = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith("head."):
                head_params.append(p)
            else:
                bb_params.append(p)
        optimizer = torch.optim.AdamW(
            [
                {"params": bb_params, "lr": lr * backbone_lr_mult},
                {"params": head_params, "lr": lr},
            ],
            weight_decay=weight_decay,
        )
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    scheduler = build_warmup_cosine(optimizer, epochs, warmup_epochs=warmup_epochs)

    tr_ds = QOnlyXRDDataset(q_arr, labels_arr, train_idx, mpid_arr=mpid_arr)
    va_ds = QOnlyXRDDataset(q_arr, labels_arr, val_idx)
    te_ds = QOnlyXRDDataset(q_arr, labels_arr, test_idx)

    if is_sim and w_con > 0.0 and mpid_arr is not None:
        tr_mpids = mpid_arr[np.asarray(train_idx, dtype=np.int64)]
        sampler = CrystalPairedBatchSampler(tr_mpids, batch_size=batch_size, seed=seed)
        train_loader = DataLoader(
            tr_ds,
            batch_sampler=sampler,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=(num_workers > 0),
        )
    else:
        train_loader = DataLoader(
            tr_ds,
            batch_size=batch_size,
            shuffle=True,
            drop_last=(len(tr_ds) > batch_size),
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=(num_workers > 0),
        )

    eval_bs = max(batch_size, 512) if is_sim else 128
    val_loader = DataLoader(va_ds, batch_size=eval_bs, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(te_ds, batch_size=eval_bs, shuffle=False, num_workers=num_workers, pin_memory=True)

    print(
        f"\n=== [{run_name}] RecipMamba ({n_params/1e6:.2f}M, L={variant_cfg['seq_len']}) | "
        f"tr={len(train_idx)} val={len(val_idx)} te={len(test_idx)} | ep={epochs} bs={batch_size} lr={lr} "
        f"aug={use_phys_aug} con={w_con} la={tau_la} ===",
        flush=True,
    )

    best_score = -1.0
    best_ep = 0
    stale = 0
    t_all = time.time()
    log_every = 1 if is_sim else 10

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss, tr_corr, tr_n = 0.0, 0, 0
        for q, y, m in train_loader:
            q = q.to(dev, non_blocking=True)
            y = y.to(dev, non_blocking=True)
            m = m.to(dev, non_blocking=True) if (is_sim and w_con > 0.0) else None

            if use_phys_aug:
                q = gpu_physics_xrd_augment(q, is_sim=is_sim)
            elif is_sim:
                # Mild high-q cut only for fair wo_physaug ablation
                bsz, sl = q.shape
                do_cut = (torch.rand(bsz, 1, device=dev) < 0.20)
                if do_cut.any():
                    q_vals = torch.linspace(0.056628, 1.124859, sl, device=dev).view(1, sl)
                    q_cut = 0.85 + 0.12 * torch.rand(bsz, 1, device=dev)
                    q = q.masked_fill((q_vals > q_cut) & do_cut, 0.0)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(q)
                loss = criterion(out, y, mpids=m)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            nb = y.size(0)
            tr_loss += float(loss.item()) * nb
            pred_lg = out["sg_logits"].float() + (eval_offset if eval_offset is not None else 0.0)
            tr_corr += int((pred_lg.argmax(dim=-1) == y).sum().item())
            tr_n += nb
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
                f"  [{run_name}] ep={ep:03d}/{epochs} ({time.time()-t0:.1f}s) | "
                f"tr_loss={tr_loss/max(1,tr_n):.4f} tr_acc={tr_corr/max(1,tr_n):.4f} | "
                f"val_acc={val_acc:.4f} val_wf1={val_wf1:.4f} val_mf1={val_mf1:.4f}",
                flush=True,
            )
        if stale >= patience:
            print(f"  Early stop at ep={ep} (best_ep={best_ep}, best_score={best_score:.4f})", flush=True)
            break

    # Reload best checkpoint and evaluate on val (for temperature scaling) + test
    best_ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    model.load_state_dict(best_ckpt["model_state"])
    val_logits, val_labels = collect_sg_logits(model, val_loader, dev, logit_offset=eval_offset)
    temp = fit_temperature(val_logits, val_labels)
    test_logits, test_labels = collect_sg_logits(model, test_loader, dev, logit_offset=eval_offset)
    test_metrics = compute_full_xrd_metrics(test_logits, test_labels, temperature=temp)

    # Also compute prior-balanced (debiased) test metrics on sim when tau_la > 0
    debiased_metrics = None
    if is_sim and eval_offset is not None:
        raw_test_logits, _ = collect_sg_logits(model, test_loader, dev, logit_offset=None)
        debiased_metrics = compute_full_xrd_metrics(raw_test_logits, test_labels, temperature=1.0)

    elapsed_min = (time.time() - t_all) / 60.0
    summary = {
        "run_name": run_name,
        "variant": variant_cfg["name"],
        "seq_len": variant_cfg["seq_len"],
        "seed": seed,
        "n_params": n_params,
        "best_epoch": best_ep,
        "elapsed_min": round(elapsed_min, 2),
        "test_metrics": test_metrics,
        "debiased_metrics": debiased_metrics,
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    tm = test_metrics
    extra = f" | Debiased MF1={debiased_metrics['sg_mf1']:.4f}" if debiased_metrics else ""
    print(
        f"==> [{run_name}] DONE ({elapsed_min:.2f} min) | best_ep={best_ep} | "
        f"SG_acc={tm['sg_acc']:.4f} WF1={tm['sg_wf1']:.4f} MF1={tm['sg_mf1']:.4f} "
        f"Top3={tm['sg_top3']:.4f} Top5={tm['sg_top5']:.4f} | CS={tm['cs_acc']:.4f} Ext={tm['ext_acc']:.4f} "
        f"Dist={tm['mean_cryst_dist']:.3f} | ECE={tm['ece']:.4f}->{tm['ece_tscaled']:.4f} "
        f"Acc@80={tm['retained_acc_80cov']:.4f}{extra}",
        flush=True,
    )
    return summary


@torch.no_grad()
def eval_zero_shot(variant_cfg, ckpt_path, ds_name, q_arr, labels_arr, val_idx, test_idx, device="cuda:0"):
    dev = torch.device(device)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = RecipMamba(
        seq_len=variant_cfg["seq_len"],
        d_model=variant_cfg.get("d_model", 288),
        n_layers=variant_cfg.get("n_layers", 4),
        use_kan=variant_cfg.get("use_kan", True),
        use_tophat=variant_cfg.get("use_tophat", True),
        drop=0.0,
        drop_path=0.0,
    ).to(dev)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    val_loader = DataLoader(QOnlyXRDDataset(q_arr, labels_arr, val_idx), batch_size=128, shuffle=False)
    test_loader = DataLoader(QOnlyXRDDataset(q_arr, labels_arr, test_idx), batch_size=128, shuffle=False)

    log_prior = ckpt.get("log_prior", None)
    tau_la = float(ckpt.get("tau_la", 0.0))

    # Raw logits = f(x); posterior = f(x) + tau_la * log_prior; uniform-prior likelihood = f(x) - (1 - tau_la) * log_prior
    val_f, val_y = collect_sg_logits(model, val_loader, dev, logit_offset=None)
    test_f, test_y = collect_sg_logits(model, test_loader, dev, logit_offset=None)

    rows = []
    modes = [("raw_posterior", tau_la if log_prior is not None else 0.0)]
    if log_prior is not None:
        modes.append(("prior_debiased_uniform", -(1.0 - tau_la)))
    for mode_name, coeff in modes:
        offset = (coeff * log_prior[None, :]) if (log_prior is not None and abs(coeff) > 1e-6) else 0.0
        vl = val_f + offset
        tl = test_f + offset
        temp = fit_temperature(vl, val_y)
        tm = compute_full_xrd_metrics(tl, test_y, temperature=temp)
        row = {
            "variant": variant_cfg["name"],
            "dataset": ds_name,
            "mode": mode_name,
            **tm,
        }
        rows.append(row)
        print(
            f"  [Zero-Shot {variant_cfg['name']} -> {ds_name} ({mode_name})] "
            f"SG_acc={tm['sg_acc']:.4f} WF1={tm['sg_wf1']:.4f} MF1={tm['sg_mf1']:.4f} "
            f"Top3={tm['sg_top3']:.4f} Top5={tm['sg_top5']:.4f} CS={tm['cs_acc']:.4f} ECE={tm['ece_tscaled']:.4f}",
            flush=True,
        )
    return rows


def summary_to_row(s: dict) -> dict:
    tm = s["test_metrics"]
    row = {
        "run_name": s["run_name"],
        "variant": s["variant"],
        "seq_len": s["seq_len"],
        "seed": s["seed"],
        "n_params_m": round(s["n_params"] / 1e6, 2),
        "best_epoch": s["best_epoch"],
        "elapsed_min": s["elapsed_min"],
    }
    for k in [
        "sg_acc", "sg_wf1", "sg_mf1", "sg_top3", "sg_top5",
        "cs_acc", "cent_acc", "ext_acc", "mean_cryst_dist",
        "ece", "ece_tscaled", "temperature", "entropy_auroc", "retained_acc_80cov",
    ]:
        row[k] = round(float(tm[k]), 4) if tm.get(k) is not None else None
    if s.get("debiased_metrics"):
        row["debiased_mf1"] = round(float(s["debiased_metrics"]["sg_mf1"]), 4)
    else:
        row["debiased_mf1"] = None
    return row


VARIANTS = [
    {
        "name": "recipmamba_full",
        "seq_len": 4096,
        "d_model": 256,
        "n_layers": 4,
        "use_kan": True,
        "use_tophat": True,
        "use_hierarchy": True,
        "use_topo": True,
        "use_phys_aug": True,
        "w_con": 0.15,
        "tau_la": 0.25,
        "sim_epochs": 25,
        "ft_seeds": [42, 0, 1, 2, 3],
        "run_scratch": True,
    },
    {
        "name": "ablation_wo_supcon",
        "seq_len": 4096,
        "d_model": 256,
        "n_layers": 4,
        "use_kan": True,
        "use_tophat": True,
        "use_hierarchy": True,
        "use_topo": True,
        "use_phys_aug": True,
        "w_con": 0.0,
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
        "use_kan": True,
        "use_tophat": True,
        "use_hierarchy": True,
        "use_topo": True,
        "use_phys_aug": False,
        "w_con": 0.15,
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
        "use_kan": True,
        "use_tophat": False,
        "use_hierarchy": True,
        "use_topo": True,
        "use_phys_aug": True,
        "w_con": 0.15,
        "tau_la": 0.25,
        "sim_epochs": 18,
        "ft_seeds": [42, 0, 1],
        "run_scratch": False,
    },
    {
        "name": "ablation_wo_hier_kan",
        "seq_len": 4096,
        "d_model": 256,
        "n_layers": 4,
        "use_kan": False,
        "use_tophat": True,
        "use_hierarchy": False,
        "use_topo": False,
        "use_phys_aug": True,
        "w_con": 0.15,
        "tau_la": 0.25,
        "sim_epochs": 18,
        "ft_seeds": [42, 0, 1],
        "run_scratch": False,
    },
    {
        "name": "ablation_L2048",
        "seq_len": 2048,
        "d_model": 256,
        "n_layers": 4,
        "use_kan": True,
        "use_tophat": True,
        "use_hierarchy": True,
        "use_topo": True,
        "use_phys_aug": True,
        "w_con": 0.15,
        "tau_la": 0.25,
        "sim_epochs": 18,
        "ft_seeds": [42, 0, 1],
        "run_scratch": False,
    },
]


def main():
    parser = argparse.ArgumentParser(description="RecipMamba flagship training + full ablation suite.")
    parser.add_argument("--variants", nargs="+", default=[v["name"] for v in VARIANTS])
    parser.add_argument("--sim-bs", type=int, default=512)
    parser.add_argument("--exp-epochs", type=int, default=160)
    parser.add_argument("--ft-epochs", type=int, default=90)
    parser.add_argument("--output-dir", default="reproduction_outputs/recip_mamba")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    caches = prepare_hi_res_caches()
    os.makedirs(args.output_dir, exist_ok=True)

    with open("reproduction_outputs/simulated/sim_mpid_split_seed42.json") as f:
        sim_split = json.load(f)
    with open("revision_results/missing_ablation_training/configs/splits/raw_no_aug_train_val_test_seed42.json") as f:
        op_split = json.load(f)
    with open("reproduction_outputs/rruff/rruff_split_seed42.json") as f:
        rr_split = json.load(f)

    sim_y = np.load("reproduction_outputs/cache/sim/labels230.npy")
    sim_mpid = np.load(caches["sim_mpid_int"])
    op_y = np.load("experiment_xrd.npz")["labels230"].astype(np.int64)
    rr_y = np.load("rruff_xrd.npz")["labels230"].astype(np.int64)

    # Load both 4096 and 2048 caches into RAM (216 GB RAM available -> ~9 GB total)
    data_by_len = {
        4096: {
            "sim": np.load(caches["sim_q4096"]),
            "op": np.load(caches["opxrd_raw_q4096"]),
            "rr": np.load(caches["rruff_q4096"]),
        },
        2048: {
            "sim": np.load(caches["sim_q2048"]),
            "op": np.load(caches["opxrd_raw_q2048"]),
            "rr": np.load(caches["rruff_q2048"]),
        },
    }

    sim_rows, zs_rows, op_scr_rows, rr_scr_rows, op_ft_rows, rr_ft_rows = [], [], [], [], [], []

    for vcfg in VARIANTS:
        if vcfg["name"] not in args.variants:
            continue
        vname = vcfg["name"]
        sl = vcfg["seq_len"]
        sim_q = data_by_len[sl]["sim"]
        op_q = data_by_len[sl]["op"]
        rr_q = data_by_len[sl]["rr"]

        print("\n" + "#" * 80, flush=True)
        print(f"VARIANT: {vname} (L={sl}, tophat={vcfg['use_tophat']}, kan={vcfg['use_kan']}, hier={vcfg['use_hierarchy']}, aug={vcfg['use_phys_aug']}, con={vcfg['w_con']})", flush=True)
        print("#" * 80, flush=True)

        # 1. 745k Simulated Pretraining & Unseen-Crystal Evaluation
        sim_dir = os.path.join(args.output_dir, "sim_mpid")
        s_sim = train_eval_recipmamba(
            run_name=f"sim_{vname}_seed42",
            variant_cfg=vcfg,
            q_arr=sim_q,
            labels_arr=sim_y,
            train_idx=sim_split["train_indices"],
            val_idx=sim_split["val_indices"],
            test_idx=sim_split["test_indices"],
            output_dir=sim_dir,
            epochs=vcfg["sim_epochs"],
            batch_size=args.sim_bs,
            lr=1.0e-3,
            weight_decay=1.5e-2,
            warmup_epochs=2,
            patience=8,
            seed=42,
            is_sim=True,
            mpid_arr=sim_mpid,
            use_phys_aug=vcfg["use_phys_aug"],
            w_con=vcfg["w_con"],
            tau_la=vcfg["tau_la"],
            num_workers=8,
            device=args.device,
        )
        sim_rows.append(summary_to_row(s_sim))
        append_or_rewrite_csv(sim_rows, os.path.join(args.output_dir, "sim_summary.csv"))
        sim_ckpt = os.path.join(sim_dir, f"sim_{vname}_seed42", "best_checkpoint.pth")

        # 2. Zero-Shot Transfer (Raw Posterior + Bayes Uniform-Prior Debiased)
        zs_rows.extend(eval_zero_shot(vcfg, sim_ckpt, "opxrd_raw", op_q, op_y, op_split["val_indices"], op_split["test_indices"], device=args.device))
        zs_rows.extend(eval_zero_shot(vcfg, sim_ckpt, "rruff", rr_q, rr_y, rr_split["val_indices"], rr_split["test_indices"], device=args.device))
        append_or_rewrite_csv(zs_rows, os.path.join(args.output_dir, "zeroshot_summary.csv"))

        # 3. Optional From-Scratch Experimental Benchmark (for flagship model)
        if vcfg.get("run_scratch", False):
            scr_dir = os.path.join(args.output_dir, "exp_scratch")
            for seed in [42, 0, 1]:
                s_op = train_eval_recipmamba(
                    run_name=f"opxrd_scr_{vname}_seed{seed}",
                    variant_cfg=vcfg,
                    q_arr=op_q,
                    labels_arr=op_y,
                    train_idx=op_split["train_indices"],
                    val_idx=op_split["val_indices"],
                    test_idx=op_split["test_indices"],
                    output_dir=scr_dir,
                    epochs=args.exp_epochs,
                    batch_size=32,
                    lr=5e-4,
                    weight_decay=2e-2,
                    warmup_epochs=5,
                    patience=25,
                    seed=seed,
                    is_sim=False,
                    use_phys_aug=True,
                    num_workers=0,
                    device=args.device,
                )
                op_scr_rows.append(summary_to_row(s_op))
                append_or_rewrite_csv(op_scr_rows, os.path.join(args.output_dir, "opxrd_scratch_summary.csv"))

                s_rr = train_eval_recipmamba(
                    run_name=f"rruff_scr_{vname}_seed{seed}",
                    variant_cfg=vcfg,
                    q_arr=rr_q,
                    labels_arr=rr_y,
                    train_idx=rr_split["train_indices"],
                    val_idx=rr_split["val_indices"],
                    test_idx=rr_split["test_indices"],
                    output_dir=scr_dir,
                    epochs=args.exp_epochs,
                    batch_size=32,
                    lr=5e-4,
                    weight_decay=2e-2,
                    warmup_epochs=5,
                    patience=25,
                    seed=seed,
                    is_sim=False,
                    use_phys_aug=True,
                    num_workers=0,
                    device=args.device,
                )
                rr_scr_rows.append(summary_to_row(s_rr))
                append_or_rewrite_csv(rr_scr_rows, os.path.join(args.output_dir, "rruff_scratch_summary.csv"))

        # 4. Sim-to-Real Fine-Tuning (opXRD & RRUFF, multi-seed)
        ft_dir = os.path.join(args.output_dir, "sim2real")
        for seed in vcfg["ft_seeds"]:
            s_op_ft = train_eval_recipmamba(
                run_name=f"opxrd_ft_{vname}_seed{seed}",
                variant_cfg=vcfg,
                q_arr=op_q,
                labels_arr=op_y,
                train_idx=op_split["train_indices"],
                val_idx=op_split["val_indices"],
                test_idx=op_split["test_indices"],
                output_dir=ft_dir,
                epochs=args.ft_epochs,
                batch_size=32,
                lr=5e-4,
                weight_decay=2e-2,
                warmup_epochs=3,
                patience=22,
                seed=seed,
                is_sim=False,
                use_phys_aug=True,
                init_ckpt=sim_ckpt,
                backbone_lr_mult=0.25,
                num_workers=0,
                device=args.device,
            )
            op_ft_rows.append(summary_to_row(s_op_ft))
            append_or_rewrite_csv(op_ft_rows, os.path.join(args.output_dir, "opxrd_ft_summary.csv"))

            s_rr_ft = train_eval_recipmamba(
                run_name=f"rruff_ft_{vname}_seed{seed}",
                variant_cfg=vcfg,
                q_arr=rr_q,
                labels_arr=rr_y,
                train_idx=rr_split["train_indices"],
                val_idx=rr_split["val_indices"],
                test_idx=rr_split["test_indices"],
                output_dir=ft_dir,
                epochs=args.ft_epochs,
                batch_size=32,
                lr=5e-4,
                weight_decay=2e-2,
                warmup_epochs=3,
                patience=22,
                seed=seed,
                is_sim=False,
                use_phys_aug=True,
                init_ckpt=sim_ckpt,
                backbone_lr_mult=0.25,
                num_workers=0,
                device=args.device,
            )
            rr_ft_rows.append(summary_to_row(s_rr_ft))
            append_or_rewrite_csv(rr_ft_rows, os.path.join(args.output_dir, "rruff_ft_summary.csv"))

    with open(os.path.join(args.output_dir, "ALL_RECIPMAMBA_DONE.ok"), "w") as f:
        f.write("OK\n")
    print("\n=== ALL RECIPMAMBA FULL + ABLATION EXPERIMENTS COMPLETED ===", flush=True)


if __name__ == "__main__":
    main()
