# T-ECD Baselines Repository
Repository for experiments (baselines and models) on the open‑source T‑ECD recommender systems dataset.

[Dataset on Hugging Face](https://huggingface.co/datasets/t-tech/T-ECD)

## 1) Quick Commands
- Run preprocessing: `poetry run python scripts/preprocess.py`
- Run training:  
  `poetry run python scripts/train.py`  
  (multi‑GPU: `poetry run composer -n <gpus> scripts/train.py`)

## 2) Key Files
- `scripts/preprocess.py`:
  - Builds dictionaries (user / item / brand / action / domain).
  - Unifies events from different domains into a single format:  
    `{user_id, item_id, brand_id, action_id, domain_id}`.
  - If an event from the `Payments` domain contains a `Receipt`, it is expanded into separate sequential `payment_receipt` events.
  - Creates a lazy stream `all_events` over domains and batches it by `user_token`.
  - For each split (`train`, `val`, `test`), creates MDS shards with final per‑`user_id` sequences.
- `configs/preprocess.yaml` – key preprocessing parameters: split settings (`start_day`, `end_day`, `target_days`), event‑filtering rules (`drop`), `max_len`, etc.
- `scripts/train.py` – training entry point.
- `configs/train.yaml` – base training and evaluation parameters.
- `tecd/models/*.py`:
  - `toppop.py` – global popularity baseline.
  - `toppers.py` – personalized popularity baseline.
  - `als.py` – ALS matrix‑factorization baseline.
  - `ncf.py` – Neural Collaborative Filtering (both pointwise and BPR objective).
  - `sasrec.py` – Transformer‑based sequential model.
  - `hstu.py` – Hierarchical Sequential Temporal Unit model.

## 3) Preprocessing Structure
- Event normalization:  
  each raw event → `(timestamp, user_id, item_id, brand_id, domain_id, action_id)`.
- For the `Payments` domain, `events` and `receipts` are merged (`receipt` → separate `payment_receipt` events).
- For each data split:
  - A time window `start_day..end_day` is selected.
  - **Target** = last `target_days`.
  - **Gap** = 1 day immediately before the target window.
  - **Data** = remaining days.
- Processing is performed in batches over `user_token` ranges  
  (`sequences.mds.user_batch_size`).
- For each batch:
  - Filter events by date and users.
  - Join with dictionaries.
  - Aggregate per user.
  - Construct 8 sequences:  
    `(data, target) × {domain, item, brand, action}`.
- Sequence truncation: keep the most recent `max_len` events.
- Events can be dropped by `action`, `domain`, `item`, or `brand`, separately
  for data and target sequences  
  (`drop.data_*`, `drop.target_*`).
- Users without target events are discarded; empty sequences are skipped.
- Output MDS record format:
  - `user: int`
  - `data_domain`, `data_item`, `data_brand`, `data_action`: `array[uint32]`
  - `target_domain`, `target_item`, `target_brand`, `target_action`: `array[uint32]`





## Preprocessing

### Running Preprocessing
Preprocessing is launched via the following command:

```bash
poetry run python -m scripts.preprocess \
   --config-path=../configs/preprocessing_setup \
   --config-name=<preprocessing_setup>
   any.other.parameter=value # any other parameter can be overridden
```

where `<preprocessing_setup>` selects a YAML configuration from
`configs/preprocessing_setup/`.

---

### Parallel Preprocessing
The preprocessing pipeline supports parallel execution across multiple
machines by partitioning users via `user_token` ranges.

When running in parallel, the following parameters must be provided:

```bash
poetry run python -m scripts.preprocess \
   --config-path=../configs/preprocessing_setup \
   --config-name=<preprocessing_setup>
   parallel.machines_count  \  # if defined, parallel processing is enabled and this machine will process a 1/machines_count subset of users
   parallel.machine_index # index of current machine
```

Each machine processes a disjoint subset of users and writes compatible
MDS shards that can be merged for training.

---

### Input and Output
- Raw data is read from `raw.root_dir`
- Preprocessed artifacts are written to `preprocessed.root_dir`
- Outputs include dictionaries, auxiliary mappings, and MDS datasets
  for `train`, `val`, and `test` splits

The resulting datasets are directly consumable by the training pipeline.


## 4) Models (Baselines)
We evaluate a compact yet representative set of baseline models spanning popularity‑based heuristics, non‑sequential collaborative filtering, and sequential recommendation:

- **TopPop** – global popularity ranking; the same item ranking is predicted for all users based on overall item frequency.

- **TopPers** – personalized popularity baseline combining global item popularity with a user’s own interaction history. For items unseen by the user, global popularity scores are used as a fallback.

- **ALS** – implicit‑feedback matrix factorization trained with Alternating Least Squares on the user–item interaction matrix.

- **NCF / NCF‑BPR** – neural collaborative filtering models:
  - **NCF** uses a pointwise training objective.
  - **NCF‑BPR** uses a pairwise Bayesian Personalized Ranking (BPR) loss.

- **Transformer (SASRec‑style)** – a self‑attention–based sequential recommendation model for next‑item prediction over user interaction sequences.

- **HSTU** – a hierarchical sequential model designed for long and heterogeneous interaction histories.  
  In our implementation, the attention mechanism relies solely on positional relative attention bias.

All models are trained and evaluated using the same open‑source experimental framework and a unified preprocessing and evaluation pipeline.

## 5) Artifacts and Usage
After running `preprocess.py`, the following artifacts are created under `preprocessed.root_dir`:

- `dictionaries/` – parquet files for domain / user / brand / item / action vocabularies
- `aux/` – auxiliary mappings (`items_encoded.parquet`, `users_encoded.parquet`, `brands_encoded.parquet`)
- `mds/{train,val,test}` – sharded MDS datasets
- `metainfo.json` – vocabulary sizes and metadata used to configure models


## 6) Training and Evaluation

### Data Interface
Training, validation, and test datasets are consumed via `streaming.StreamingDataset`
from the MDS shards produced by `preprocess.py`.

Each sample corresponds to a single user and contains:
- `user` – user token
- `domain`, `item`, `brand`, `action` – history sequences
- `target_*` fields (`target_item`, `target_domain`, etc.) for validation and test splits only

The **train split contains no target fields**; validation and test splits always include targets.

---

### Padding, Truncation, and Collation
- Sequences are padded using `model.pad_token`.
- Sequences are truncated to `training.max_len` during batching
  (in addition to truncation performed at preprocessing time).
- Batching and padding are handled by a shared `pad_collate_fn`.

---

### Training
Training is performed using the [Composer](https://github.com/mosaicml/composer) framework:
- Single‑GPU and multi‑GPU training are supported
- Multi‑GPU training uses NCCL backend and synchronized data loading
- Optimizers, schedulers, precision, and callbacks are configured via `configs/train.yaml`

Model checkpoints and resolved configs are saved to `output_dir` (rank 0 only).

---

### Evaluation and Metrics
- Validation is optional and runs during training if configured
- Test evaluation is always executed after training (or after loading a checkpoint)
- Multiple test datasets can be evaluated in a single run
- Metrics are collected from the Composer trainer state and saved as Parquet files

All metrics are written to `output_dir` and keyed by dataset split.


## 7) Running Training Jobs



### Local / Single‑Node Training
Training is launched via Composer:

```bash
poetry run composer -n <num_gpus> scripts.train \
      --config-path=../configs \
      --config-name=<training_setup> \            # optional
      preprocessing_setup=<preprocessing_setup> \ # optional
      any.other.parameter=value # any other parameter can be overridden, for instance training.seed=2026 
```

- `<num_gpus>` – number of GPUs on the node
- `<training_setup>` – training config name (from `configs/`)
- `<preprocessing_setup>` – preprocessing config used to generate the dataset

---

### Expected Data Layout
At runtime, the training script expects the following directory structure
(typically produced by `preprocess.py`):

```text
<data_dir>/
  dictionaries/
    user_dict.parquet
    item_dict.parquet
    brand_dict.parquet
    domain_dict.parquet
    action_dict.parquet
  mds/
    train/
    val/
    test/
```

The path to this directory is configured via the training config.

---

### Multi‑GPU Training
- Multi‑GPU training uses one process per GPU
- Distributed training is handled by Composer with the NCCL backend
- The number of GPUs is specified via `composer -n`

---

### Outputs
After training and evaluation, the following artifacts are written to `output_dir`:
- Model weights (`model_weights.pt`, if enabled)
- Resolved training configuration (`config.yaml`)
- Evaluation metrics (saved as Parquet files, one per split)

Test evaluation is always executed after training (or after loading a checkpoint).