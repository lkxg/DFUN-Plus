import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from models.modules.FocalLoss_LabelSmoothing import FocalLossWithLabelSmoothing
from reproduce_exp import compute_ece
from xrd_bench.crystallography import get_crystallographic_tables


class HierarchicalXRDLoss(nn.Module):
    """
    Unified crystallographic loss combining:
      - Primary Space Group (230) FLS loss
      - Auxiliary Crystal System (7), Bravais Centering (5), and Powder Extinction Group (112) losses
      - Expected crystallographic hierarchy proximity penalty (AlphaDiffract GEMD-inspired)
    """

    def __init__(
        self,
        use_hierarchy: bool = True,
        use_topo: bool = True,
        gamma: float = 1.5,
        label_smoothing: float = 0.1,
        w_cs: float = 0.20,
        w_cent: float = 0.15,
        w_ext: float = 0.25,
        w_topo: float = 0.10,
    ):
        super().__init__()
        tables = get_crystallographic_tables()
        self.register_buffer("sg_to_cs", torch.tensor(tables["sg_to_cs"], dtype=torch.long))
        self.register_buffer("sg_to_cent", torch.tensor(tables["sg_to_centering"], dtype=torch.long))
        self.register_buffer("sg_to_ext", torch.tensor(tables["sg_to_ext"], dtype=torch.long))
        self.register_buffer("dist_mat", torch.tensor(tables["dist_mat"], dtype=torch.float32))

        self.use_hierarchy = use_hierarchy
        self.use_topo = use_topo
        self.w_cs = w_cs
        self.w_cent = w_cent
        self.w_ext = w_ext
        self.w_topo = w_topo
        self.sg_fls = FocalLossWithLabelSmoothing(gamma=gamma, label_smoothing=label_smoothing)
        self.ext_fls = FocalLossWithLabelSmoothing(gamma=gamma, label_smoothing=label_smoothing)
        self.ce = nn.CrossEntropyLoss(label_smoothing=0.05)

    def forward(self, outputs: dict, sg_targets: torch.Tensor) -> torch.Tensor:
        sg_logits = outputs["sg_logits"].float()
        loss = self.sg_fls(sg_logits, sg_targets)

        if self.use_hierarchy:
            cs_t = self.sg_to_cs[sg_targets]
            cent_t = self.sg_to_cent[sg_targets]
            ext_t = self.sg_to_ext[sg_targets]
            loss = loss + self.w_cs * self.ce(outputs["cs_logits"].float(), cs_t)
            loss = loss + self.w_cent * self.ce(outputs["cent_logits"].float(), cent_t)
            loss = loss + self.w_ext * self.ext_fls(outputs["ext_logits"].float(), ext_t)

        if self.use_topo:
            probs = F.softmax(sg_logits, dim=-1)
            row_dists = self.dist_mat[sg_targets]  # (B, 230) in [0, 4]
            expected_dist = (probs * row_dists).sum(dim=-1).mean() / 4.0
            loss = loss + self.w_topo * expected_dist

        return loss


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Post-hoc temperature scaling (Guo et al. / NIST 2026) minimizing validation NLL."""
    logits_t = torch.tensor(val_logits, dtype=torch.float32)
    labels_t = torch.tensor(val_labels, dtype=torch.long)
    log_temp = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=50)

    def closure():
        opt.zero_grad()
        temp = torch.exp(log_temp).clamp(0.1, 10.0)
        loss = F.cross_entropy(logits_t / temp, labels_t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_temp).clamp(0.1, 10.0).item())


def compute_full_xrd_metrics(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0, gate_mean=None) -> dict:
    tables = get_crystallographic_tables()
    sg_to_cs = tables["sg_to_cs"]
    sg_to_cent = tables["sg_to_centering"]
    sg_to_ext = tables["sg_to_ext"]
    dist_mat = tables["dist_mat"]

    logits_f = logits.astype(np.float32)
    # Raw softmax
    shifted = logits_f - logits_f.max(axis=1, keepdims=True)
    exp_l = np.exp(shifted)
    probs = exp_l / exp_l.sum(axis=1, keepdims=True)

    preds = np.argmax(probs, axis=1)
    conf = np.max(probs, axis=1)
    ent = -np.sum(probs * np.log(np.clip(probs, 1e-9, 1.0)), axis=1)

    # Top-3 and Top-5
    top5 = np.argpartition(probs, -5, axis=1)[:, -5:]
    top3 = np.argpartition(probs, -3, axis=1)[:, -3:]
    top3_acc = float(np.mean(np.any(top3 == labels[:, None], axis=1)))
    top5_acc = float(np.mean(np.any(top5 == labels[:, None], axis=1)))

    corr = preds == labels
    err = (~corr).astype(np.int32)
    ece = compute_ece(conf, corr.astype(np.float32), num_bins=10)
    auroc = float(roc_auc_score(err, ent)) if 0 < err.sum() < len(err) else float("nan")

    order = np.argsort(ent)
    k80 = max(1, int(round(len(labels) * 0.80)))
    acc80 = float(np.mean(corr[order[:k80]]))

    # Temperature-scaled ECE
    if abs(temperature - 1.0) > 1e-4:
        l_t = logits_f / temperature
        l_t = l_t - l_t.max(axis=1, keepdims=True)
        p_t = np.exp(l_t)
        p_t /= p_t.sum(axis=1, keepdims=True)
        conf_t = np.max(p_t, axis=1)
        ece_t = compute_ece(conf_t, corr.astype(np.float32), num_bins=10)
    else:
        ece_t = ece

    # Crystallographic hierarchy metrics derived from predicted SG
    cs_acc = float(np.mean(sg_to_cs[preds] == sg_to_cs[labels]))
    cent_acc = float(np.mean(sg_to_cent[preds] == sg_to_cent[labels]))
    ext_acc = float(np.mean(sg_to_ext[preds] == sg_to_ext[labels]))
    mean_cryst_dist = float(np.mean(dist_mat[labels, preds]))

    return {
        "sg_acc": float(accuracy_score(labels, preds)),
        "sg_wf1": float(f1_score(labels, preds, average="weighted", zero_division=0)),
        "sg_mf1": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "sg_top3": top3_acc,
        "sg_top5": top5_acc,
        "cs_acc": cs_acc,
        "cent_acc": cent_acc,
        "ext_acc": ext_acc,
        "mean_cryst_dist": mean_cryst_dist,
        "ece": ece,
        "ece_tscaled": ece_t,
        "temperature": round(temperature, 4),
        "entropy_auroc": auroc,
        "retained_acc_80cov": acc80,
        "gate_mean": float(gate_mean) if gate_mean is not None else None,
    }
