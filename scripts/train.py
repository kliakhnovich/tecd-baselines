import os
from functools import partial
from pathlib import Path
from typing import Any

import hydra
import polars as pl
import torch
from composer import Trainer
from composer.core import DataSpec
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from src.data import pad_collate_fn
from src.utils import save_metrics_to_parquet
from streaming import StreamingDataset
import json

import logging

logging.getLogger("composer").setLevel(logging.WARNING)


def json_get_resolver(path: str, key: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if key not in data:
        raise KeyError(key)
    return data[key]


def synchronize_data_gpu():

    import os
    import torch.distributed as dist
    import torch

    local_rank = int(os.getenv("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)

    dist.init_process_group(backend="nccl", rank=local_rank)
    rank = dist.get_rank()
    print(f"[rank{rank}] Running on GPU {local_rank}")

    dist.barrier(device_ids=[local_rank])


OmegaConf.register_new_resolver("json_get", json_get_resolver, use_cache=True)


@hydra.main(version_base=None, config_path="../configs", config_name="train")
def main(cfg: DictConfig) -> None:

    if torch.cuda.is_available():
        synchronize_data_gpu()

    print("Configuration:")
    print(OmegaConf.to_yaml(cfg))
    OmegaConf.resolve(cfg)

    torch.manual_seed(cfg.training.seed)

    os.makedirs(cfg.output_dir, exist_ok=True)

    collate_fn = partial(
        pad_collate_fn,
        pad_token=cfg.model.pad_token,
        target_key=cfg.model.target_key,
        max_len=cfg.training.max_len,
    )

    actions_tokens = pl.read_parquet(
        Path(cfg.data_dir) / "dictionaries" / "action_dict.parquet"
    )
    domains_tokens = pl.read_parquet(
        Path(cfg.data_dir) / "dictionaries" / "domain_dict.parquet"
    )

    data_config = cfg.preprocessing_setup

    tech_tokens = [data_config.encoding.pad.token, data_config.encoding.unk.token]
    ignore_tokens_in_loss = {
        "action": actions_tokens.filter(
            pl.col("action_type").is_in(data_config.drop.target_action)
        )
        .select("action_token")
        .to_series()
        .to_list()
        + tech_tokens,
        "domain": domains_tokens.filter(
            pl.col("domain").is_in(data_config.drop.target_domain)
        )
        .select("domain_token")
        .to_series()
        .to_list()
        + tech_tokens,
    }

    print("Instantiating model...")
    model = hydra.utils.instantiate(
        cfg.model, _convert_="partial", ignore_tokens_in_loss=ignore_tokens_in_loss
    )

    train_spec = None
    val_spec = None
    optimizer = None
    scheduler = None
    callbacks = []

    if not cfg.skip_training:

        print("Instantiating datasets...")
        train_dataset: StreamingDataset = hydra.utils.instantiate(cfg.data.train)

        print("Creating dataloaders...")
        train_loader = DataLoader(
            train_dataset,
            batch_size=cfg.training.batch_size,
            collate_fn=collate_fn,
            num_workers=cfg.data.num_workers,
            pin_memory=True,
            persistent_workers=True,
        )

        train_spec = DataSpec(
            train_loader, get_num_samples_in_batch=lambda b: int(b["user"].shape[0])
        )
        if "val" in cfg.data:
            val_dataset: StreamingDataset = (
                hydra.utils.instantiate(cfg.data.val) if "val" in cfg.data else None
            )
            val_loader = DataLoader(
                val_dataset,
                batch_size=cfg.training.batch_size,
                collate_fn=collate_fn,
                num_workers=cfg.data.num_workers,
                pin_memory=True,
                persistent_workers=True,
            )
            val_spec = DataSpec(
                val_loader, get_num_samples_in_batch=lambda b: int(b["user"].shape[0])
            )

        print("Instantiating optimizer...")
        if "optimizer" in cfg:
            optimizer = hydra.utils.instantiate(
                cfg.optimizer, params=model.parameters()
            )

        print("Instantiating scheduler...")
        if "scheduler" in cfg:
            scheduler = hydra.utils.instantiate(cfg.scheduler)

        print("Instantiating callbacks...")
        if "callbacks" in cfg:
            callbacks = hydra.utils.instantiate(cfg.callbacks)

    precision = None
    if "precision" in cfg.training:
        precision = cfg.training.precision

    print("Creating Composer Trainer...")
    trainer = Trainer(
        model=model,
        train_dataloader=train_spec,
        eval_dataloader=val_spec,
        optimizers=optimizer,
        schedulers=scheduler,
        max_duration=cfg.training.max_duration,
        eval_interval=cfg.training.eval_interval,
        device=cfg.training.device,
        callbacks=callbacks,
        seed=cfg.training.seed,
        precision=precision,
    )

    if not cfg.skip_training:
        print("Starting training...")
        trainer.fit()
        print("Training completed!")

        rank = 0
        if torch.cuda.is_available():
            rank = torch.distributed.get_rank()

        if rank == 0:
            if "save_model" in cfg and cfg.save_model:
                print("Saving model...")
                torch.save(
                    model.state_dict(), str(Path(cfg.output_dir) / "model_weights.pt")
                )

            with open(Path(cfg.output_dir) / "config.yaml", "w") as f:
                OmegaConf.save(cfg, f)
                print(f"Config saved to {Path(cfg.output_dir) / 'config.yaml'}")

    else:
        print("Skipping training...")

        checkpoint = torch.load(
            str(Path(cfg.output_dir) / "model_weights.pt"), weights_only=True
        )
        model.load_state_dict(checkpoint)

        print(
            f"Weights successfully loaded from {Path(cfg.output_dir)/ 'model_weights.pt'}"
        )
        model.eval()

        if torch.cuda.is_available():
            torch.distributed.barrier()

    print("Running test evaluation...")
    for dataset_name, dataset_config in cfg.data.test.items():
        try:
            if not Path(dataset_config.local).exists():
                print(f"Skipping test dataset {dataset_name} as it does not exist")
                continue

            print(f"Evaluating test dataset {dataset_name}...")

            test_dataset = hydra.utils.instantiate(dataset_config)

            test_loader = DataLoader(
                test_dataset,
                batch_size=cfg.training.batch_size,
                collate_fn=collate_fn,
                num_workers=cfg.data.num_workers,
                pin_memory=True,
                persistent_workers=True,
            )

            test_spec = DataSpec(
                test_loader, get_num_samples_in_batch=lambda b: int(b["user"].shape[0])
            )

            trainer.eval(eval_dataloader=test_spec)

            print(f"Saving test metrics for {dataset_name}...")
            save_metrics_to_parquet(
                trainer.state, cfg.output_dir, split=dataset_name, verbose=True
            )

        except Exception as e:
            print(f"Error evaluating test dataset {dataset_name}: {e}")
            raise

    print(f"All metrics saved to {cfg.output_dir}")
    print("Done!")


if __name__ == "__main__":
    main()
