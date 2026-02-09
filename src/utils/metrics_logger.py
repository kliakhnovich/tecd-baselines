import os
from typing import Any, Dict, List, Optional

import polars as pl
import torch
from composer.core import Callback, State
from composer.loggers import Logger


class MetricsLoggerCallback(Callback):
    def __init__(self, output_dir: str) -> None:
        super().__init__()
        self.output_dir = output_dir
        self.metrics_history: List[Dict[str, Any]] = []
        os.makedirs(output_dir, exist_ok=True)
    
    def eval_end(self, state: State, logger: Logger) -> None:
        epoch = int(state.timestamp.epoch)
        batch = int(state.timestamp.batch)
        
        for _label, metrics in state.eval_metrics.items():
            for metric_name, metric_value in metrics.items():
                computed = metric_value.compute()
                value = computed.item() if isinstance(computed, torch.Tensor) else float(computed)
                
                self.metrics_history.append({
                    'epoch': epoch,
                    'batch': batch,
                    'metric_name': str(metric_name),
                    'value': value,
                    'split': 'eval'
                })
    
    def batch_end(self, state: State, logger: Logger) -> None:
        if state.train_metrics:
            epoch = int(state.timestamp.epoch)
            batch = int(state.timestamp.batch)
            
            for metric_name, metric_value in state.train_metrics.items():
                computed = metric_value.compute()
                value = computed.item() if isinstance(computed, torch.Tensor) else float(computed)
                
                self.metrics_history.append({
                    'epoch': epoch,
                    'batch': batch,
                    'metric_name': str(metric_name),
                    'value': value,
                    'split': 'train'
                })
    
    def fit_end(self, state: State, logger: Logger) -> None:
        self._save_metrics()
    
    def _save_metrics(self) -> None:
        if not self.metrics_history:
            return
        
        df = pl.DataFrame(self.metrics_history)
        output_path = os.path.join(self.output_dir, 'metrics.parquet')
        df.write_parquet(output_path, compression='zstd')


def save_metrics_to_parquet(
    state: State,
    output_dir: str,
    split: str = 'test',
    verbose: bool = False
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    
    metrics_root = state.train_metrics if split == 'train' else state.eval_metrics
    epoch = int(state.timestamp.epoch)
    batch = int(state.timestamp.batch)

    flat_items: List[tuple[str, Any]] = []

    def collect(prefix: str, obj: Any) -> None:
        if hasattr(obj, 'compute') and callable(obj.compute):
            computed = obj.compute()
            if isinstance(computed, dict):
                for name, value in computed.items():
                    flat_items.append((f"{prefix}{name}", value))
            else:
                flat_items.append((prefix.rstrip('/'), computed))
        elif isinstance(obj, dict):
            for name, child in obj.items():
                collect(f"{prefix}{name}/", child)

    collect('', metrics_root)

    metrics_data: List[Dict[str, Any]] = []
    for metric_name, computed in flat_items:
        value = computed.item() if isinstance(computed, torch.Tensor) else float(computed)
        metrics_data.append({
            'epoch': epoch,
            'batch': batch,
            'metric_name': str(metric_name),
            'value': value,
            'split': split
        })
        if verbose:
            print(f"{split} {metric_name}: {value}")

    if metrics_data:
        df = pl.DataFrame(metrics_data)
        output_path = os.path.join(output_dir, f'metrics_{split}.parquet')
        df.write_parquet(output_path, compression='zstd')

