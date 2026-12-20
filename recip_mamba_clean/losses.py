import torch
import torch.nn as nn
import torch.nn.functional as F

from xrd_bench.crystallography import get_crystallographic_tables


class RecipCleanLoss(nn.Module):
    """
    Conflict-free crystallographic objective (NO Focal, NO Label Smoothing, NO Centering,
    NO ExpectedDist, NO Crystal InfoNCE):
      - Primary: Logit-Adjusted Cross-Entropy (LA-CE) on 230 Space Groups (calibrated probabilities)
      - Hierarchy (CS 7 + Extinction 112 ONLY):
          * hier_mode='aux_heads': standard CE on dedicated cs_head(7) and ext_head(112)
          * hier_mode='marginal' : exact log-space marginalization of SG posterior into CS(7) & Ext(112)
                                   probabilities (zero extra heads, guaranteed crystallographic consistency)
          * hier_mode='none'     : primary SG LA-CE only
    """

    def __init__(
        self,
        class_log_prior: torch.Tensor = None,
        tau_la: float = 0.25,
        hier_mode: str = "aux_heads",
        w_cs: float = 0.20,
        w_ext: float = 0.25,
    ):
        super().__init__()
        if hier_mode not in ("aux_heads", "marginal", "none"):
            raise ValueError(f"Unsupported hier_mode={hier_mode!r}")

        tables = get_crystallographic_tables()
        sg_to_cs = torch.tensor(tables["sg_to_cs"], dtype=torch.long)
        sg_to_ext = torch.tensor(tables["sg_to_ext"], dtype=torch.long)
        num_cs = int(tables["num_cs"])
        num_ext = int(tables["num_ext"])

        self.register_buffer("sg_to_cs", sg_to_cs)
        self.register_buffer("sg_to_ext", sg_to_ext)

        cs_mask = torch.zeros((num_cs, 230), dtype=torch.bool)
        cs_mask[sg_to_cs, torch.arange(230)] = True
        ext_mask = torch.zeros((num_ext, 230), dtype=torch.bool)
        ext_mask[sg_to_ext, torch.arange(230)] = True
        self.register_buffer("cs_mask", cs_mask)
        self.register_buffer("ext_mask", ext_mask)

        if class_log_prior is not None:
            self.register_buffer("class_log_prior", class_log_prior.float().view(1, -1))
        else:
            self.class_log_prior = None

        self.tau_la = float(tau_la)
        self.hier_mode = hier_mode
        self.w_cs = float(w_cs)
        self.w_ext = float(w_ext)

    @staticmethod
    def _marginal_log_probs(sg_log_probs: torch.Tensor, group_mask: torch.Tensor) -> torch.Tensor:
        masked = sg_log_probs.unsqueeze(1).expand(-1, group_mask.shape[0], -1)
        masked = masked.masked_fill(~group_mask.unsqueeze(0), -1e9)
        return torch.logsumexp(masked, dim=-1)

    def forward(self, outputs: dict, sg_targets: torch.Tensor) -> torch.Tensor:
        sg_logits = outputs["sg_logits"].float()
        if self.class_log_prior is not None and self.tau_la > 0.0:
            adj_logits = sg_logits + self.tau_la * self.class_log_prior
        else:
            adj_logits = sg_logits

        loss = F.cross_entropy(adj_logits, sg_targets)

        if self.hier_mode == "aux_heads":
            cs_targets = self.sg_to_cs[sg_targets]
            ext_targets = self.sg_to_ext[sg_targets]
            loss = loss + self.w_cs * F.cross_entropy(outputs["cs_logits"].float(), cs_targets)
            loss = loss + self.w_ext * F.cross_entropy(outputs["ext_logits"].float(), ext_targets)
        elif self.hier_mode == "marginal":
            cs_targets = self.sg_to_cs[sg_targets]
            ext_targets = self.sg_to_ext[sg_targets]
            sg_log_probs = F.log_softmax(adj_logits, dim=-1)
            cs_log_probs = self._marginal_log_probs(sg_log_probs, self.cs_mask)
            ext_log_probs = self._marginal_log_probs(sg_log_probs, self.ext_mask)
            loss = loss + self.w_cs * F.nll_loss(cs_log_probs, cs_targets)
            loss = loss + self.w_ext * F.nll_loss(ext_log_probs, ext_targets)

        return loss
