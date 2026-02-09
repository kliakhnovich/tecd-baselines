from typing import Optional

import torch
from torchmetrics import Metric


class BaseRankingMetric(Metric):
    """Base class for ranking metrics with domain support."""

    def __init__(self, k: int, ignore_index: int = 0, domain_token: Optional[int] = None) -> None:
        super().__init__()
        self.k = k
        self.ignore_index = ignore_index
        self.domain_token = domain_token
        self.add_state("total", default=torch.tensor(0), dist_reduce_fx="sum")


class NDCG(BaseRankingMetric):
    def __init__(self, k: int, ignore_index: int = 0, domain_token: Optional[int] = None) -> None:
        super().__init__(k, ignore_index, domain_token)
        self.add_state("sum_ndcg", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        k_eff = min(self.k, preds.shape[-1])
        top_k = torch.topk(preds, k=k_eff, dim=-1).indices
        valid_mask = target != self.ignore_index
        matches = (top_k.unsqueeze(-1) == target.unsqueeze(1)) & valid_mask.unsqueeze(1)
        relevance = matches.any(dim=-1).to(dtype=torch.float32)
        ranks = torch.arange(1, k_eff + 1, device=preds.device, dtype=torch.float32)
        discounts = 1.0 / torch.log2(ranks + 1.0)
        dcg = (relevance * discounts).sum(dim=1)
        ideal_counts = valid_mask.sum(dim=1).clamp(max=k_eff)
        cum_discounts = discounts.cumsum(dim=0)
        idcg = torch.zeros_like(dcg)
        nonzero_mask = ideal_counts > 0
        if nonzero_mask.any():
            idx = (ideal_counts[nonzero_mask] - 1).to(torch.long)
            idcg_val = cum_discounts[idx]
            idcg[nonzero_mask] = idcg_val
        ndcg = torch.where(idcg > 0, dcg / idcg, torch.zeros_like(dcg))
        self.sum_ndcg += ndcg[nonzero_mask].sum()
        self.total += int(nonzero_mask.sum().item())

    def compute(self) -> torch.Tensor:
        if self.total == 0:
            return torch.tensor(0.0)
        return self.sum_ndcg / self.total


class MAP(BaseRankingMetric):
    def __init__(self, k: int, ignore_index: int = 0, domain_token: Optional[int] = None) -> None:
        super().__init__(k, ignore_index, domain_token)
        self.add_state("sum_ap", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        k_eff = min(self.k, preds.shape[-1])
        top_k = torch.topk(preds, k=k_eff, dim=-1).indices
        valid_mask = target != self.ignore_index
        matches = (top_k.unsqueeze(-1) == target.unsqueeze(1)) & valid_mask.unsqueeze(1)
        relevance = matches.any(dim=-1).to(dtype=torch.float32)
        ranks = torch.arange(1, k_eff + 1, device=preds.device, dtype=torch.float32)
        cum_hits = relevance.cumsum(dim=1)
        precision_at_k = cum_hits / ranks
        sum_precisions = (precision_at_k * relevance).sum(dim=1)
        ideal_counts = valid_mask.sum(dim=1).clamp(max=k_eff)
        nonzero_mask = ideal_counts > 0
        ap = torch.zeros_like(sum_precisions)
        if nonzero_mask.any():
            denom = ideal_counts[nonzero_mask].to(dtype=torch.float32)
            ap[nonzero_mask] = sum_precisions[nonzero_mask] / denom
        self.sum_ap += ap[nonzero_mask].sum()
        self.total += int(nonzero_mask.sum().item())

    def compute(self) -> torch.Tensor:
        if self.total == 0:
            return torch.tensor(0.0)
        return self.sum_ap / self.total


class Precision(BaseRankingMetric):
    def __init__(self, k: int, ignore_index: int = 0, domain_token: Optional[int] = None) -> None:
        super().__init__(k, ignore_index, domain_token)
        self.add_state("sum_precision", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        k_eff = min(self.k, preds.shape[-1])
        top_k = torch.topk(preds, k=k_eff, dim=-1).indices
        valid_mask = target != self.ignore_index
        matches = (top_k.unsqueeze(-1) == target.unsqueeze(1)) & valid_mask.unsqueeze(1)
        relevance = matches.any(dim=-1).to(dtype=torch.float32)
        hits = relevance.sum(dim=1)
        precision = hits / float(k_eff)
        ideal_counts = valid_mask.sum(dim=1)
        nonzero_mask = ideal_counts > 0
        self.sum_precision += precision[nonzero_mask].sum()
        self.total += int(nonzero_mask.sum().item())

    def compute(self) -> torch.Tensor:
        if self.total == 0:
            return torch.tensor(0.0)
        return self.sum_precision / self.total


class Recall(BaseRankingMetric):
    def __init__(self, k: int, ignore_index: int = 0, domain_token: Optional[int] = None) -> None:
        super().__init__(k, ignore_index, domain_token)
        self.add_state("sum_recall", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        k_eff = min(self.k, preds.shape[-1])
        top_k = torch.topk(preds, k=k_eff, dim=-1).indices
        valid_mask = target != self.ignore_index
        matches = (top_k.unsqueeze(-1) == target.unsqueeze(1)) & valid_mask.unsqueeze(1)
        relevance = matches.any(dim=-1).to(dtype=torch.float32)
        hits = relevance.sum(dim=1)
        ideal_counts = valid_mask.sum(dim=1)
        nonzero_mask = ideal_counts > 0
        recall = torch.zeros_like(hits)
        if nonzero_mask.any():
            recall[nonzero_mask] = hits[nonzero_mask] / ideal_counts[nonzero_mask].to(dtype=torch.float32)
        self.sum_recall += recall[nonzero_mask].sum()
        self.total += int(nonzero_mask.sum().item())

    def compute(self) -> torch.Tensor:
        if self.total == 0:
            return torch.tensor(0.0)
        return self.sum_recall / self.total

