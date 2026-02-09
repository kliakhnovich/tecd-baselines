from typing import Dict, Optional

import torch
import torch.nn as nn
import numpy as np
import polars as pl


class TokenEmbedding(nn.Module):
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        pad_token: int = 0,
        pretrained_path: Optional[str] = None,
        freeze: bool = False,
    ) -> None:
        super().__init__()
        num_embeddings = num_embeddings + 2
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.pad_token = pad_token
        self.freeze = freeze

        if pretrained_path is not None:
            weights = self._load_pretrained(pretrained_path)
            self.embedding = nn.Embedding.from_pretrained(
                weights, freeze=freeze, padding_idx=pad_token
            )
        else:
            self.embedding = nn.Embedding(
                self.num_embeddings, embedding_dim, padding_idx=pad_token
            )
            nn.init.xavier_normal_(self.embedding.weight)
            if freeze:
                self.embedding.weight.requires_grad_(False)

    def _load_pretrained(self, path: str) -> torch.Tensor:
        if path.endswith(".npy"):
            weights = np.load(path)
            return torch.from_numpy(weights).float()
        elif path.endswith(".parquet") or path.endswith(".pq"):
            df = pl.read_parquet(path)
            weights = df.to_numpy()
            return torch.from_numpy(weights).float()
        else:
            raise ValueError(f"Unsupported pretrained weights format: {path}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.embedding(x)


class EmbeddingFusion(nn.Module):
    def __init__(
        self, embeddings: Dict[str, TokenEmbedding], fusion_method: str = "sum"
    ) -> None:
        super().__init__()
        self.embeddings = nn.ModuleDict(embeddings)
        self.fusion_method = fusion_method

        if fusion_method not in ["sum", "mean", "concat"]:
            raise ValueError(f"Unknown fusion method: {fusion_method}")

    def __getitem__(self, key: str) -> TokenEmbedding:
        return self.embeddings[key]

    def forward(self, data: Dict[str, torch.Tensor]) -> torch.Tensor:
        embedded_features = []
        for key, embedding_module in self.embeddings.items():
            if key in data:
                embedded = embedding_module(data[key])
                embedded_features.append(embedded)
        if not embedded_features:
            raise ValueError("No matching keys found in data for embedding fusion")
        if self.fusion_method == "sum":
            return torch.stack(embedded_features).sum(dim=0)
        elif self.fusion_method == "mean":
            return torch.stack(embedded_features).mean(dim=0)
        elif self.fusion_method == "concat":
            return torch.cat(embedded_features, dim=-1)
        else:
            raise ValueError(f"Unknown fusion method: {self.fusion_method}")
