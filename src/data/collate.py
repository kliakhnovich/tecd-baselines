from typing import Any, Dict, List, Optional

import torch
import numpy as np


def _deduplicate_targets(
    row: Dict[str, Any],
    data_keys: List[str],
    target_key: str
) -> Dict[str, np.ndarray]:
    """Deduplicate target arrays by a specific key while keeping arrays aligned.

    Args:
        row: Sample dict with target_{key} arrays
        data_keys: List of keys (domain, item, brand, action)
        target_key: Key to use for deduplication (e.g., "item")

    Returns:
        Dict mapping key -> deduplicated array
    """
    key_arr = row[f"target_{target_key}"]
    _, unique_indices = np.unique(key_arr, return_index=True)
    # Sort indices to maintain temporal order (np.unique returns indices sorted by value)
    unique_indices = np.sort(unique_indices)

    return {
        key: row[f"target_{key}"][unique_indices]
        for key in data_keys
    }


def pad_collate_fn(
    batch: List[Dict[str, Any]],
    pad_token: int = 0,
    target_key: Optional[str] = None,
    max_len: Optional[int] = None,
) -> Dict[str, Any]:
    """Collate function that pads variable-length sequences.

    Handles batches from MDS with flat structure:
        - train: {user, domain, item, brand, action}
        - val/test: {user, domain, item, brand, action, target_domain, target_item, ...}

    Transforms to nested structure and pads sequences (LEFT padding, right-aligned).

    Args:
        batch: List of samples from StreamingDataset
        pad_token: Token to use for padding (default: 0)
        target_key: Key to use for target deduplication (e.g., "item").
                   If provided, targets are deduplicated by this key while
                   keeping correspondence between all target arrays.

    Returns:
        Collated batch with padded tensors:
            - "user": Tensor[batch_size]
            - "data": {"domain": Tensor[B, max_len], "item": ..., "brand": ..., "action": ...}
            - "target": {"domain": Tensor[B, max_len], ...} (if present)
    """
    if not batch:
        return {}

    batch_size = len(batch)
    has_target = "target_domain" in batch[0]

    # Collect user tokens
    users = torch.tensor([row["user"] for row in batch], dtype=torch.long)

    # Data columns
    data_keys = ["domain", "item", "brand", "action"]

    # Collect data sequences and find max length
    data_seqs: Dict[str, List[np.ndarray]] = {k: [] for k in data_keys}
    data_max_len = 0

    for row in batch:
        for key in data_keys:
            arr = row[key]
            data_seqs[key].append(arr)
            data_max_len = max(data_max_len, len(arr))

    if max_len is not None:
        data_max_len = min(data_max_len, max_len)

    # Pad data sequences (left padding, right aligned)
    data_padded: Dict[str, torch.Tensor] = {}
    for key, arrs in data_seqs.items():
        padded = np.full((batch_size, data_max_len), fill_value=pad_token, dtype=np.int64)
        for i, arr in enumerate(arrs):
            if len(arr) > 0:
                seq_len = min(len(arr), data_max_len)
                padded[i, -seq_len:] = arr[-seq_len:]
        data_padded[key] = torch.from_numpy(padded)

    result: Dict[str, Any] = {
        "user": users,
        "data": data_padded,
    }

    # Handle target if present (val/test mode)
    if has_target:
        target_seqs: Dict[str, List[np.ndarray]] = {k: [] for k in data_keys}
        target_max_len = 0

        for row in batch:
            # Deduplicate targets by target_key if specified
            if target_key is not None:
                deduped = _deduplicate_targets(row, data_keys, target_key)
                for key in data_keys:
                    arr = deduped[key]
                    target_seqs[key].append(arr)
                    target_max_len = max(target_max_len, len(arr))
            else:
                for key in data_keys:
                    arr = row[f"target_{key}"]
                    target_seqs[key].append(arr)
                    target_max_len = max(target_max_len, len(arr))
        

        # Pad target sequences (left padding, right aligned)
        target_padded: Dict[str, torch.Tensor] = {}
        for key, arrs in target_seqs.items():
            padded = np.full((batch_size, target_max_len), fill_value=pad_token, dtype=np.int64)
            for i, arr in enumerate(arrs):
                if len(arr) > 0:
                    padded[i, -len(arr):] = arr
            target_padded[key] = torch.from_numpy(padded)

        result["target"] = target_padded

    return result
