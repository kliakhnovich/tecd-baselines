from typing import Optional

import torch
import torch.nn as nn


FLOAT_32_EPS = torch.finfo(torch.float32).eps


class ScalableCrossEntropyLoss(nn.Module):
    """Scalable Cross-Entropy Loss for large item catalogs.

    Uses bucket sampling to approximate full cross-entropy without
    computing the full [n, vocab_size] logits matrix.

    Reference: https://arxiv.org/abs/2409.18721

    Args:
        nb: Number of buckets
        bx: Number of 'x' entries sampled per bucket
        by: Number of 'y' entries sampled per bucket
        mix: Whether to use Mix (omega @ x) to get bucket centers
        ignore_index: Target label that is ignored
    """

    def __init__(
        self,
        nb: int,
        bx: int,
        by: int,
        mix: bool = True,
        ignore_index: Optional[int] = None
    ):
        super().__init__()
        self.nb = nb
        self.bx = bx
        self.by = by
        self.mix = mix
        self.ignore_index = ignore_index

    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        z: torch.Tensor,
        w: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            x: Hidden states [n, dim]
            y: Item embedding catalog [vocab_size, dim]
            z: Target labels [n,], values in [0, vocab_size)
            w: Target weights [n,], values in [-1, 1]

        Returns:
            Scalar loss (mean over positions in at least one bucket)
        """
        n, dim = x.shape
        c = y.shape[0]

        # 1) Choose bucket centers and top-k indices
        with torch.no_grad():
            if self.mix:
                omega = torch.randn(self.nb, n, device=x.device)
                b = omega @ x  # [nb, dim]
            else:
                b = torch.randn(self.nb, dim, device=x.device)

            x_proj = b @ x.T  # [nb, n]
            y_proj = b @ y.T  # [nb, vocab_size]

            # Top-k users and items for each bucket
            ib = torch.topk(x_proj, k=min(self.bx, n), dim=1, largest=True).indices  # [nb, bx]
            jb = torch.topk(y_proj, k=min(self.by, c), dim=1, largest=True).indices  # [nb, by]

        # 2) Gather embeddings for selected indices
        x_emb = x[ib]  # [nb, bx, dim]
        y_emb = y[jb]  # [nb, by, dim]

        # 3) Compute logits for sampled pairs
        logits_minus = torch.einsum("nbd,nmd->nbm", x_emb, y_emb)  # [nb, bx, by]

        # 4) Gather embeddings for true classes
        true_idx = z[ib]  # [nb, bx]
        y_true = y[true_idx]  # [nb, bx, dim]

        # 5) Compute logits for true classes
        logits_plus = (x_emb * y_true).sum(dim=2)  # [nb, bx]

        # 6) Exclude true classes from negative logits
        mask_eq = (jb.unsqueeze(1) == true_idx.unsqueeze(2))  # [nb, bx, by]
        if mask_eq.any():
            logits_minus = logits_minus.masked_fill(mask_eq, float("-inf"))

        # 7) Concatenate positive and negative logits
        logits_cat = torch.cat([logits_plus.unsqueeze(2), logits_minus], dim=2)  # [nb, bx, by+1]

        # 8) Compute log probability
        log_p = logits_plus - torch.logsumexp(logits_cat, dim=2)  # [nb, bx]

        # 9) Apply weights
        w = w[ib].to(x.dtype)  # [nb, bx]
        w_pos = torch.clamp(w, min=0.0)
        w_neg = torch.clamp(-w, min=0.0)

        p = torch.exp(log_p).clamp(min=0.0, max=1.0 - FLOAT_32_EPS)
        neg_term = -torch.log1p(-p)
        pos_term = -log_p
        loss_b = w_pos * pos_term + w_neg * neg_term  # [nb, bx]

        # 10) Mask ignore_index
        loss_flat = loss_b.flatten()  # [nb * bx]
        if self.ignore_index is not None:
            flat_mask = (true_idx != self.ignore_index).flatten()  # [nb * bx]
            loss_flat = loss_flat.masked_fill(~flat_mask, float("-inf"))

        # 11) Aggregate max losses per position
        positions_flat = ib.flatten()  # [nb * bx]
        max_loss_per_pos = torch.full((n,), -float("inf"), device=x.device)
        max_loss_per_pos.scatter_reduce_(
            0, positions_flat, loss_flat, reduce="amax", include_self=True
        )

        seen_mask = (max_loss_per_pos != float("-inf"))

        if seen_mask.any():
            loss = max_loss_per_pos[seen_mask].mean()
        else:
            loss = (max_loss_per_pos * 0.0).mean()

        return loss