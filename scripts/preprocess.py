import os
import glob
import json
from typing import Dict, List, Sequence, Any

import hydra
import polars as pl
import numpy as np
from omegaconf import DictConfig, OmegaConf
from streaming.base import MDSWriter


def configure_polars(polars_cfg: DictConfig) -> None:
    pl.Config.set_tbl_rows(50)
    pl.Config.set_fmt_str_lengths(120)
    os.environ["POLARS_MAX_THREADS"] = str(polars_cfg.num_threads)
    pl.enable_string_cache()


def filter_days_in_pattern(
    pattern,
    train_start: int,
    test_end: int
) -> list[str]:
    """
    Filter Parquet files based on day numbers in their filenames.
    Args:
        pattern: Glob pattern to match files
        train_start: Minimum day number for training data
        test_end: Maximum day number for test data
    Returns:
        List of filtered file paths
    """

    all_files = glob.glob(pattern)
    filtered_files = []

    for f in all_files:
        base_name = os.path.basename(f)
        if base_name.endswith(".pq"):
            num_part = base_name[:-3]
            if num_part.isdigit():
                num = int(num_part)
                if train_start < num < test_end:
                    filtered_files.append(f)

    return filtered_files


def print_domain_stats(
    counts: np.ndarray,
    domain_map_df: pl.DataFrame,
    title: str
) -> None:
    """Print domain distribution statistics.

    Args:
        counts: Array of counts indexed by domain_token
        domain_map_df: DataFrame with domain -> domain_token mapping
        title: Title for the output
    """
    total = counts.sum()
    if total == 0:
        print(f"\n{title}: no data")
        return

    token_to_name = dict(zip(
        domain_map_df["domain_token"].to_list(),
        domain_map_df["domain"].to_list()
    ))

    print(f"\n{'='*60}")
    print(f"{title}")
    print(f"{'='*60}")
    print(f"{'Domain':<20} {'Count':>18} {'%':>10}")
    print("-" * 60)

    # Sort by count descending
    domain_counts = []
    for token, name in token_to_name.items():
        if token < len(counts):
            domain_counts.append((name, int(counts[token])))

    for name, count in sorted(domain_counts, key=lambda x: -x[1]):
        if count > 0:
            pct = 100 * count / total
            print(f"{name:<20} {count:>18,} {pct:>9.1f}%")

    print("-" * 60)
    print(f"{'TOTAL':<20} {int(total):>18,}")
    print()


def print_action_domain_stats(
    action_domain_counts: np.ndarray,
    action_map_df: pl.DataFrame,
    domain_map_df: pl.DataFrame,
    title: str
) -> None:
    """Print action_type distribution per domain.

    Args:
        action_domain_counts: 2D array [action_token, domain_token] with counts
        action_map_df: DataFrame with action_type -> action_token mapping
        domain_map_df: DataFrame with domain -> domain_token mapping
        title: Title for the output
    """
    action_to_name = dict(zip(
        action_map_df["action_token"].to_list(),
        action_map_df["action_type"].to_list()
    ))
    domain_to_name = dict(zip(
        domain_map_df["domain_token"].to_list(),
        domain_map_df["domain"].to_list()
    ))

    print(f"\n{'='*80}")
    print(f"{title}")
    print(f"{'='*80}")

    domains = sorted(domain_to_name.items(), key=lambda x: x[0])
    header = f"{'Action':<20}"
    for _, dname in domains:
        header += f" {dname:>15}"
    header += f" {'TOTAL':>15}"
    print(header)
    print("-" * 80)

    action_totals = []
    for atoken, aname in action_to_name.items():
        if atoken < action_domain_counts.shape[0]:
            total = action_domain_counts[atoken, :].sum()
            action_totals.append((atoken, aname, total))

    for atoken, aname, total in sorted(action_totals, key=lambda x: -x[2]):
        if total > 0:
            row = f"{aname:<20}"
            for dtoken, _ in domains:
                if dtoken < action_domain_counts.shape[1]:
                    cnt = int(action_domain_counts[atoken, dtoken])
                    row += f" {cnt:>15,}"
                else:
                    row += f" {0:>15,}"
            row += f" {int(total):>15,}"
            print(row)

    print("-" * 80)
    totals_row = f"{'TOTAL':<20}"
    grand_total = 0
    for dtoken, _ in domains:
        if dtoken < action_domain_counts.shape[1]:
            dtotal = int(action_domain_counts[:, dtoken].sum())
            totals_row += f" {dtotal:>15,}"
            grand_total += dtotal
        else:
            totals_row += f" {0:>15,}"
    totals_row += f" {grand_total:>15,}"
    print(totals_row)
    print()


def print_length_distribution(
    lengths: np.ndarray,
    title: str,
    percentiles: List[int] = [0, 25, 50, 75, 90, 95, 99, 100]
) -> None:
    """Print distribution statistics for sequence lengths.

    Args:
        lengths: Array of sequence lengths
        title: Title for the output
        percentiles: List of percentiles to compute
    """
    if len(lengths) == 0:
        print(f"\n{title}: no data")
        return

    print(f"\n{'='*60}")
    print(f"{title}")
    print(f"{'='*60}")
    print(f"  Count: {len(lengths):,}")
    print(f"  Mean:  {lengths.mean():.1f}")
    print(f"  Std:   {lengths.std():.1f}")
    print(f"  Percentiles:")
    for p in percentiles:
        val = np.percentile(lengths, p)
        print(f"    p{p:02d}: {val:.0f}")
    print()


def print_filtering_stats(
    total_users: int,
    train_written: int,
    val_written: int,
    test_written: int,
    skip_reasons: Dict[str, int]
) -> None:
    """Print statistics about user filtering.

    Args:
        total_users: Total number of users processed
        train_written: Users written to train
        val_written: Users written to val
        test_written: Users written to test
        skip_reasons: Dict mapping reason -> count
    """
    print(f"\n{'='*60}")
    print("User Filtering Statistics")
    print(f"{'='*60}")
    print(f"Total users processed: {total_users:,}")
    print(f"\nWritten to splits:")
    print(f"  Train: {train_written:,} ({100*train_written/max(total_users,1):.1f}%)")
    print(f"  Val:   {val_written:,} ({100*val_written/max(total_users,1):.1f}%)")
    print(f"  Test:  {test_written:,} ({100*test_written/max(total_users,1):.1f}%)")
    print(f"\nSkip reasons:")
    for reason, count in sorted(skip_reasons.items(), key=lambda x: -x[1]):
        print(f"  {reason}: {count:,} ({100*count/max(total_users,1):.1f}%)")
    print()


def print_item_coverage_stats(
    train_items_by_domain: Dict[int, set],
    target_items_by_domain: Dict[int, set],
    domain_map_df: pl.DataFrame,
    title: str
) -> None:
    """Print item coverage: how many target items appeared in train history.
    """
    domain_to_name = dict(zip(
        domain_map_df["domain_token"].to_list(),
        domain_map_df["domain"].to_list()
    ))

    print(f"\n{'='*80}")
    print(f"{title}")
    print(f"{'='*80}")
    print(f"{'Domain':<15} {'Train Items':>12} {'Target Items':>14} {'Overlap':>10} {'Coverage':>10}")
    print("-" * 80)

    for d_token in sorted(domain_to_name.keys()):
        d_name = domain_to_name[d_token]
        train_set = train_items_by_domain.get(d_token, set())
        target_set = target_items_by_domain.get(d_token, set())
        overlap = len(train_set & target_set)
        coverage = 100 * overlap / len(target_set) if target_set else 0

        print(f"{d_name:<15} {len(train_set):>12,} {len(target_set):>14,} {overlap:>10,} {coverage:>9.1f}%")

    print()


def print_cross_domain_stats(
    user_domains: Dict[int, set],
    domain_map_df: pl.DataFrame,
) -> None:
    """Print statistics about users with events from multiple domains.

    This helps understand if there's domain isolation in user behavior.
    """
    domain_to_name = dict(zip(
        domain_map_df["domain_token"].to_list(),
        domain_map_df["domain"].to_list()
    ))

    # Count users by number of domains
    domain_count_distribution = {}
    for domains in user_domains.values():
        # Filter to only real domains (not PAD/UNK)
        real_domains = domains & set(domain_to_name.keys())
        n = len(real_domains)
        domain_count_distribution[n] = domain_count_distribution.get(n, 0) + 1

    total_users = sum(domain_count_distribution.values())

    print(f"\n{'='*60}")
    print("Cross-Domain User Statistics (Train)")
    print(f"{'='*60}")
    print(f"{'Domains':>10} {'Users':>15} {'%':>10}")
    print("-" * 60)

    for n_domains in sorted(domain_count_distribution.keys()):
        count = domain_count_distribution[n_domains]
        pct = 100 * count / total_users if total_users else 0
        print(f"{n_domains:>10} {count:>15,} {pct:>9.1f}%")

    print("-" * 60)
    print(f"{'TOTAL':>10} {total_users:>15,}")

    # Count users per domain
    users_per_domain: Dict[int, int] = {}
    for domains in user_domains.values():
        for d in domains:
            if d in domain_to_name:
                users_per_domain[d] = users_per_domain.get(d, 0) + 1

    print(f"\nUsers per domain:")
    for d_token in sorted(domain_to_name.keys()):
        d_name = domain_to_name[d_token]
        count = users_per_domain.get(d_token, 0)
        pct = 100 * count / total_users if total_users else 0
        print(f"  {d_name}: {count:,} ({pct:.1f}%)")
    print()


def build_vocabulary(
    sources: list[pl.LazyFrame],
    col_name: str,
    token_col_name: str,
    start_index: int,
    dtype: type = pl.UInt32
) -> pl.DataFrame:
    if not sources:
        return pl.DataFrame(
            {col_name: [], token_col_name: []},
            schema={col_name: dtype if dtype != pl.UInt32 else pl.Utf8, token_col_name: pl.UInt32}
        )

    union = pl.concat(sources, how="vertical_relaxed")
    df = (
        union
        .select(pl.col(col_name))
        .drop_nulls()
        .unique()
        .collect(engine="streaming")
        .sort(col_name)
        .with_row_index(token_col_name, offset=start_index)
    )
    return df.select([pl.col(col_name), pl.col(token_col_name).cast(pl.UInt32)])


def build_domain_map(domains: list[str], start_index: int) -> pl.DataFrame:
    df = pl.DataFrame({"domain": domains})
    df = df.unique().sort("domain").with_row_index("domain_token", offset=start_index)
    return df.select([
        pl.col("domain"),
        pl.col("domain_token").cast(pl.UInt32),
    ])


def scan_events_for_domain(raw_root: str, domain: str, boundaries) -> pl.LazyFrame:
    if domain == "reviews":
        pattern = os.path.join(raw_root, "reviews", "*.pq")
    elif domain in ("marketplace", "retail", "offers"):
        pattern = os.path.join(raw_root, domain, "events", "*.pq")
    elif domain == "payments":
        pattern = os.path.join(raw_root, "payments", "events", "*.pq")
    else:
        raise ValueError(f"Unsupported domain: {domain}")

    files = filter_days_in_pattern(pattern, boundaries["train_start"], boundaries["test_end"])
    return pl.scan_parquet(files)


def expand_payments_with_receipts(raw_root: str, boundaries: dict) -> pl.LazyFrame:

    events = pl.scan_parquet(
        filter_days_in_pattern(
            os.path.join(raw_root, "payments", "events", "*.pq"),
            boundaries["train_start"],
            boundaries["test_end"]
        )
    )
    receipts = pl.scan_parquet(
        filter_days_in_pattern(
            os.path.join(raw_root, "payments", "receipts", "*.pq"),
            boundaries["train_start"],
            boundaries["test_end"]
        )
    )

    receipts_events = receipts.select([
        pl.col("timestamp"),
        pl.col("user_id"),
        pl.col("brand_id"),
        pl.col("approximate_item_id").alias("item_id"),
        pl.lit("payment_receipt").alias("action_type"),
    ])

    events_core = events.select([
        pl.col("timestamp"),
        pl.col("user_id"),
        pl.col("brand_id"),
        pl.lit(None, dtype=pl.Utf8).alias("item_id"),
        pl.lit("payment").alias("action_type"),
    ])

    expanded = pl.concat([events_core, receipts_events], how="vertical")

    return expanded.select([
        pl.col("timestamp"),
        pl.col("user_id"),
        pl.col("item_id"),
        pl.col("brand_id"),
        pl.col("action_type"),
    ])


def build_user_dict(raw_root: str, start_index: int) -> pl.DataFrame:
    sources = [pl.scan_parquet(os.path.join(raw_root, "users.pq")).select(pl.col("user_id"))]
    return build_vocabulary(sources, "user_id", "user_token", start_index, dtype=pl.UInt64)


def build_brand_dict(
    raw_root: str, selected_domains: list[str], start_index: int, boundaries: dict
) -> pl.DataFrame:
    sources: list[pl.LazyFrame] = []
    brands_path = os.path.join(raw_root, "brands.pq")
    if os.path.exists(brands_path):
        sources.append(pl.scan_parquet(brands_path).select(pl.col("brand_id")))

    for d in ("marketplace", "retail", "offers"):
        if d in selected_domains:
            ip = os.path.join(raw_root, d, "items.pq")
            if os.path.exists(ip):
                sources.append(pl.scan_parquet(ip).select(pl.col("brand_id")))

    if "payments" in selected_domains:
        patt_e = os.path.join(raw_root, "payments", "events", "*.pq")
        patt_r = os.path.join(raw_root, "payments", "receipts", "*.pq")
        events_files = filter_days_in_pattern(
            patt_e, boundaries["train_start"], boundaries["test_end"]
        )
        receipts_files = filter_days_in_pattern(
            patt_r, boundaries["train_start"], boundaries["test_end"]
        )
        if events_files:
            sources.append(pl.scan_parquet(events_files).select(pl.col("brand_id")))
        if receipts_files:
            sources.append(pl.scan_parquet(receipts_files).select(pl.col("brand_id")))

    if "reviews" in selected_domains:
        patt_rev = os.path.join(raw_root, "reviews", "*.pq")
        reviews_files = filter_days_in_pattern(
            patt_rev, boundaries["train_start"], boundaries["test_end"]
        )
        if reviews_files:
            sources.append(pl.scan_parquet(reviews_files).select(pl.col("brand_id")))

    return build_vocabulary(
        sources, "brand_id", "brand_token", start_index, dtype=pl.UInt64
    )


def build_item_dict(raw_root: str, selected_domains: list[str], start_index: int, boundaries: dict) -> pl.DataFrame:
    sources: list[pl.LazyFrame] = []
    for d in ("marketplace", "retail", "offers"):
        if d in selected_domains:
            ip = os.path.join(raw_root, d, "items.pq")
            if os.path.exists(ip):
                sources.append(pl.scan_parquet(ip).select(pl.col("item_id")))

    if "payments" in selected_domains:
        patt = os.path.join(raw_root, "payments", "receipts", "*.pq")
        receipts_files = filter_days_in_pattern(patt, boundaries["train_start"], boundaries["test_end"])
        if receipts_files:
            sources.append(pl.scan_parquet(receipts_files).select(pl.col("approximate_item_id").alias("item_id")))

    return build_vocabulary(sources, "item_id", "item_token", start_index, dtype=pl.Utf8)


def build_action_dict(
    raw_root: str, selected_domains: list[str], start_index: int, boundaries: dict
) -> pl.DataFrame:
    sources: list[pl.LazyFrame] = []

    for domain in selected_domains:

        if domain == "payments":

            payments_files = filter_days_in_pattern(
                os.path.join(raw_root, "payments", "events", "*.pq"),
                boundaries["train_start"],
                boundaries["test_end"],
            )
            if payments_files:
                # sources.append(pl.scan_parquet(payments_files).select(pl.lit("payment").alias("action_type")))
                sources.append(pl.LazyFrame([{"action_type": "payment"}]))

            receipt_files = filter_days_in_pattern(
                os.path.join(raw_root, "payments", "receipts", "*.pq"),
                boundaries["train_start"],
                boundaries["test_end"],
            )
            if receipt_files:
                sources.append(pl.LazyFrame([{"action_type": "payment_receipt"}]))

        elif domain == "reviews":
            sources.append(pl.LazyFrame([{"action_type": "review"}]))
        elif domain in ("marketplace", "retail", "offers"):
            pattern = os.path.join(raw_root, domain, "events", "*.pq")
            events_files = filter_days_in_pattern(
                pattern, boundaries["train_start"], boundaries["test_end"]
            )
            if events_files:
                sources.append(
                    pl.scan_parquet(events_files)
                    .select(pl.col("action_type"))
                    .unique()
                )

    return build_vocabulary(
        sources, "action_type", "action_token", start_index, dtype=pl.Utf8
    )


def add_domain(lf: pl.LazyFrame, domain: str) -> pl.LazyFrame:
    return lf.with_columns(pl.lit(domain).alias("domain"))


def normalize_schemas(domain: str, lf: pl.LazyFrame) -> pl.LazyFrame:
    if domain == "reviews":
        return lf.select([
            pl.col("timestamp"),
            pl.col("user_id"),
            pl.lit(None, dtype=pl.Utf8).alias("item_id"),
            pl.col("brand_id"),
            pl.lit("review").alias("action_type"),
        ])
    elif domain in ("offers", "marketplace", "retail"):
        return lf.select([
            pl.col("timestamp"),
            pl.col("user_id"),
            pl.col("item_id"),
            pl.lit(None, dtype=pl.UInt64).alias("brand_id"),
            pl.col("action_type"),
        ])
    elif domain == "payments":
        return lf.select([
            pl.col("timestamp"),
            pl.col("user_id"),
            pl.lit(None, dtype=pl.Utf8).alias("item_id"),
            pl.col("brand_id"),
            pl.lit("payment").alias("action_type"),
        ])
    else:
        return lf.select(["timestamp", "user_id", "item_id", "brand_id", "action_type"])


def map_values_to_tokens(values: Sequence[Any], mapping_df: pl.DataFrame, source_col: str, token_col: str) -> List[int]:
    if not values:
        return []
    matched = mapping_df.filter(pl.col(source_col).is_in(values)).select(pl.col(token_col))
    return matched.get_column(token_col).to_list() if matched.height > 0 else []


def resolve_drop_tokens(
    values: Sequence[Any],
    mapping_df: pl.DataFrame,
    source_col: str,
    token_col: str,
    encoding_cfg: Dict[str, Any],
) -> List[int]:
    pad_name = encoding_cfg["pad"]["name"]
    pad_token = encoding_cfg["pad"]["token"]
    unk_name = encoding_cfg["unk"]["name"]
    unk_token = encoding_cfg["unk"]["token"]

    tokens = []
    regular_values = []
    for v in values:
        if v == pad_name:
            tokens.append(pad_token)
        elif v == unk_name:
            tokens.append(unk_token)
        else:
            regular_values.append(v)
    tokens.extend(map_values_to_tokens(regular_values, mapping_df, source_col, token_col))
    return tokens


def build_discard_mask(
    drop_tokens: Dict[str, List[int]],
    token_col_names: Dict[str, str]
) -> pl.Expr:
    discard_mask = pl.lit(False)
    for key, tokens in drop_tokens.items():
        if tokens:
            col_name = token_col_names.get(key)
            if col_name:
                discard_mask = discard_mask | pl.col(col_name).is_in(tokens)
    return discard_mask


def save_dictionaries(
    out_root: str,
    domain_map_df: pl.DataFrame,
    user_map_df: pl.DataFrame,
    brand_map_df: pl.DataFrame,
    item_map_df: pl.DataFrame,
    action_map_df: pl.DataFrame
) -> None:
    dict_dir = os.path.join(out_root, "dictionaries")
    os.makedirs(dict_dir, exist_ok=True)
    domain_map_df.write_parquet(os.path.join(dict_dir, "domain_dict.parquet"))
    user_map_df.write_parquet(os.path.join(dict_dir, "user_dict.parquet"))
    brand_map_df.write_parquet(os.path.join(dict_dir, "brand_dict.parquet"))
    item_map_df.write_parquet(os.path.join(dict_dir, "item_dict.parquet"))
    action_map_df.write_parquet(os.path.join(dict_dir, "action_dict.parquet"))


def save_metainfo(
    out_root: str,
    brand_map_df: pl.DataFrame,
    domain_map_df: pl.DataFrame,
    action_map_df: pl.DataFrame,
    item_map_df: pl.DataFrame,
    user_map_df: pl.DataFrame,
    start_index: int,
) -> None:
    payload = {
        "brand": start_index + int(brand_map_df.height),
        "domain": start_index + int(domain_map_df.height),
        "action": start_index + int(action_map_df.height),
        "item": start_index + int(item_map_df.height),
        "user": start_index + int(user_map_df.height),
    }
    path = os.path.join(out_root, "metainfo.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def build_items_encoded(
    raw_root: str,
    selected_domains: list[str],
    item_map: pl.LazyFrame,
    brand_map: pl.LazyFrame,
    domain_map: pl.LazyFrame
) -> pl.LazyFrame:
    items_lfs: list[pl.LazyFrame] = []
    for d in ("marketplace", "retail", "offers"):
        if d in selected_domains:
            ip = os.path.join(raw_root, d, "items.pq")
            if os.path.exists(ip):
                items_lfs.append(
                    pl.scan_parquet(ip)
                    .select([pl.col("item_id"), pl.col("brand_id")])
                    .with_columns(pl.lit(d).alias("domain"))
                )

    if items_lfs:
        items_union = pl.concat(items_lfs, how="vertical_relaxed")
    else:
        empty_items_df = pl.DataFrame({
                "item_id": pl.Series([], dtype=pl.Utf8),
                "brand_id": pl.Series([], dtype=pl.UInt64),
                "domain": pl.Series([], dtype=pl.Utf8),
        })
        items_union = empty_items_df.lazy()

    return (
        items_union
        .join(item_map, on="item_id", how="left")
        .join(brand_map, on="brand_id", how="left")
        .join(domain_map, on="domain", how="left")
        .select(["item_id", "item_token", "brand_id", "brand_token", "domain", "domain_token"])
    )


def compute_period_boundaries(cfg: DictConfig) -> Dict[str, int]:
    """Compute day boundaries for all periods.

    Timeline:
    |<-- train -->|gap|<-- val -->|gap|<-- test -->|

    Returns dict with keys:
        train_start, train_end,
        val_gap_day,
        val_start, val_end,
        test_gap_day,
        test_start, test_end
    """
    train_start = cfg.splits.start_day
    train_end = cfg.splits.end_day
    gap_days = cfg.splits.gap_days
    val_days = cfg.splits.val_days
    test_days = cfg.splits.test_days

    val_gap_day = train_end + 1
    val_start = train_end + 1 + gap_days
    val_end = val_start + val_days - 1

    test_gap_day = val_end + 1
    test_start = val_end + 1 + gap_days
    test_end = test_start + test_days - 1

    return {
        "train_start": train_start,
        "train_end": train_end,
        "val_gap_day": val_gap_day,
        "val_start": val_start,
        "val_end": val_end,
        "test_gap_day": test_gap_day,
        "test_start": test_start,
        "test_end": test_end,
    }


def process_split_mds(
    all_events: pl.LazyFrame,
    user_map_df: pl.DataFrame,
    item_map: pl.LazyFrame,
    brand_map: pl.LazyFrame,
    domain_map_df: pl.DataFrame,
    action_map_df: pl.DataFrame,
    items_encoded: pl.LazyFrame,
    drop_train_tokens: Dict[str, List[int]],
    drop_target_tokens: Dict[str, List[int]],
    cfg: DictConfig,
    out_root: str,
    enc_unk_token: int
) -> None:
    """Process events into separate train/val/test MDS datasets.

    Train MDS: sequences for users with len(train) >= min_len
    Val MDS: history (train) + unique targets for users with train >= 1 AND val >= 1
    Test MDS: history (train + val_gap + val) + unique targets for users with history >= 1 AND test >= 1
    """
    boundaries = compute_period_boundaries(cfg)

    print(f"Period boundaries:")
    print(f"  Train: [{boundaries['train_start']}, {boundaries['train_end']}]")
    print(f"  Val gap: {boundaries['val_gap_day']}")
    print(f"  Val: [{boundaries['val_start']}, {boundaries['val_end']}]")
    print(f"  Test gap: {boundaries['test_gap_day']} (not stored)")
    print(f"  Test: [{boundaries['test_start']}, {boundaries['test_end']}]")

    mds_root = os.path.join(out_root, "mds")
    train_dir = os.path.join(mds_root, "train")
    val_dir = os.path.join(mds_root, "val")
    test_dir = os.path.join(mds_root, "test")
    for d in [train_dir, val_dir, test_dir]:
        os.makedirs(d, exist_ok=True)

    # Column schemas
    train_cols: Dict[str, str] = {
        "user": "int",
        "domain": "ndarray:uint32",
        "item": "ndarray:uint32",
        "brand": "ndarray:uint32",
        "action": "ndarray:uint32",
    }

    eval_cols: Dict[str, str] = {
        "user": "int",
        "domain": "ndarray:uint32",
        "item": "ndarray:uint32",
        "brand": "ndarray:uint32",
        "action": "ndarray:uint32",
        "target_domain": "ndarray:uint32",
        "target_item": "ndarray:uint32",
        "target_brand": "ndarray:uint32",
        "target_action": "ndarray:uint32",
    }

    size_limit = int(cfg.sequences.mds.size_limit_mb) * (1 << 22)
    user_batch_size = int(cfg.sequences.mds.user_batch_size)
    max_user_token = int(user_map_df["user_token"].max())
    max_len = cfg.sequences.max_len
    min_len = cfg.sequences.min_len

    print(f"User batch size: {user_batch_size}")
    print(f"Max user token: {max_user_token}")
    print(f"Max sequence length: {max_len}")
    print(f"Min train length: {min_len}")

    token_col_names = {
        "domain": "domain_token",
        "item": "item_token",
        "brand": "brand_token",
        "action": "action_token"
    }

    discard_train = build_discard_mask(drop_train_tokens, token_col_names)
    discard_target = build_discard_mask(drop_target_tokens, token_col_names)

    # Load items->brand mapping for enrichment
    items_brand_map = items_encoded.select(["item_token", "brand_token"]).unique()

    # Domain statistics counters
    num_domain_tokens = int(domain_map_df["domain_token"].max()) + 1
    train_domain_counts = np.zeros(num_domain_tokens, dtype=np.int64)
    val_domain_counts = np.zeros(num_domain_tokens, dtype=np.int64)
    test_domain_counts = np.zeros(num_domain_tokens, dtype=np.int64)

    # Sequence length collectors (use lists, convert to numpy at the end)
    train_lengths: List[int] = []
    val_history_lengths: List[int] = []
    val_target_lengths: List[int] = []
    test_history_lengths: List[int] = []
    test_target_lengths: List[int] = []

    # User filtering statistics
    total_users_processed = 0
    skip_reasons: Dict[str, int] = {
        "train_too_short": 0,
        "no_val_targets": 0,
        "no_test_targets": 0,
        "no_train_history": 0,
        "no_test_history": 0,
    }

    # Item coverage tracking: {domain_token: set of item_tokens}
    train_items_by_domain: Dict[int, set] = {i: set() for i in range(num_domain_tokens)}
    val_target_items_by_domain: Dict[int, set] = {i: set() for i in range(num_domain_tokens)}
    test_target_items_by_domain: Dict[int, set] = {i: set() for i in range(num_domain_tokens)}

    # Cross-domain tracking: {user_token: set of domain_tokens}
    user_domains: Dict[int, set] = {}

    # Day conditions
    day_expr = pl.col("timestamp").dt.total_days()

    # Period conditions
    train_cond = (day_expr >= boundaries["train_start"]) & (day_expr <= boundaries["train_end"])
    val_gap_cond = (day_expr == boundaries["val_gap_day"])
    val_cond = (day_expr >= boundaries["val_start"]) & (day_expr <= boundaries["val_end"])
    test_cond = (day_expr >= boundaries["test_start"]) & (day_expr <= boundaries["test_end"])

    all_periods_cond = train_cond | val_gap_cond | val_cond | test_cond

    total_train = 0
    total_val = 0
    total_test = 0

    mds_kwargs = {
        "compression": str(cfg.sequences.mds.compression),
        "hashes": list(cfg.sequences.mds.hashes),
        "size_limit": size_limit,
    }

    parallel = None
    if "parallel" in cfg and cfg.parallel.machines_count > 1:
        parallel = cfg.parallel
        train_dir = os.path.join(train_dir, f"chunk_{parallel.machine_index }")
        val_dir = os.path.join(val_dir, f"chunk_{parallel.machine_index }")
        test_dir = os.path.join(test_dir, f"chunk_{parallel.machine_index }")

        users_per_chunk = ((max_user_token + 1) // parallel.machines_count)

    with MDSWriter(out=train_dir, columns=train_cols, **mds_kwargs) as train_writer, \
         MDSWriter(out=val_dir, columns=eval_cols, **mds_kwargs) as val_writer, \
         MDSWriter(out=test_dir, columns=eval_cols, **mds_kwargs) as test_writer:

        chunk_start = (
            0 if parallel is None else parallel.machine_index * users_per_chunk
        )
        chunk_end = (
            max_user_token if parallel is None
            else min((parallel.machine_index + 1) * users_per_chunk, max_user_token)
        )

        batch_idx = 0
        num_batches = (chunk_end - chunk_start) // user_batch_size + ( 1 if (chunk_end - chunk_start) % user_batch_size > 0 else 0)
        print(f"Processing {num_batches} batches...")

        for lo in range(chunk_start, chunk_end, user_batch_size):
            hi = min(lo + user_batch_size - 1, chunk_end)
            batch_idx += 1
            print(f"{f'Machine {parallel.machine_index + 1}/{parallel.machines_count}' if parallel is not None else ''} Batch {batch_idx}/{num_batches}: users {lo}-{hi}")

            user_batch = (
                user_map_df.lazy()
                .select([pl.col("user_id"), pl.col("user_token")])
                .filter((pl.col("user_token") >= lo) & (pl.col("user_token") <= hi))
            )
            events_batch = (
                all_events
                .filter(all_periods_cond)
                .join(user_batch, on="user_id", how="inner")
                .join(item_map, on="item_id", how="left")
                .join(brand_map, on="brand_id", how="left")
                .join(domain_map_df.lazy(), on="domain", how="left")
                .join(action_map_df.lazy(), on="action_type", how="left")
                .with_columns([
                    pl.col("user_token").fill_null(enc_unk_token).cast(pl.UInt32),
                    pl.col("item_token").fill_null(enc_unk_token).cast(pl.UInt32),
                    pl.col("brand_token").fill_null(enc_unk_token).cast(pl.UInt32),
                    pl.col("domain_token").fill_null(enc_unk_token).cast(pl.UInt32),
                    pl.col("action_token").fill_null(enc_unk_token).cast(pl.UInt32),
                ])
            )

            # Enrich brand from items and sort
            sorted_batch = (
                events_batch
                .join(items_brand_map, on="item_token", how="left")
                .with_columns([
                    pl.coalesce([pl.col("brand_token_right"), pl.col("brand_token")]).alias("brand_token")
                ])
                .drop("brand_token_right", strict=False)
                .with_columns(pl.col("brand_token").fill_null(enc_unk_token).cast(pl.UInt32))
                .sort(["user_token", "timestamp"])
            )

            # Build keep conditions for each period
            keep_train = train_cond & (~discard_train)
            keep_val_gap = val_gap_cond & (~discard_train)
            keep_val = val_cond & (~discard_train)
            keep_val_target = val_cond & (~discard_target)
            keep_test_target = test_cond & (~discard_target)

            agg = (
                sorted_batch
                .group_by("user_token", maintain_order=True)
                .agg([
                    pl.col("domain_token").filter(keep_train).alias("train_domain"),
                    pl.col("item_token").filter(keep_train).alias("train_item"),
                    pl.col("brand_token").filter(keep_train).alias("train_brand"),
                    pl.col("action_token").filter(keep_train).alias("train_action"),

                    pl.col("domain_token").filter(keep_val_gap).alias("val_gap_domain"),
                    pl.col("item_token").filter(keep_val_gap).alias("val_gap_item"),
                    pl.col("brand_token").filter(keep_val_gap).alias("val_gap_brand"),
                    pl.col("action_token").filter(keep_val_gap).alias("val_gap_action"),

                    pl.col("domain_token").filter(keep_val).alias("val_domain"),
                    pl.col("item_token").filter(keep_val).alias("val_item"),
                    pl.col("brand_token").filter(keep_val).alias("val_brand"),
                    pl.col("action_token").filter(keep_val).alias("val_action"),

                    pl.col("domain_token").filter(keep_val_target).alias("val_target_domain"),
                    pl.col("item_token").filter(keep_val_target).alias("val_target_item"),
                    pl.col("brand_token").filter(keep_val_target).alias("val_target_brand"),
                    pl.col("action_token").filter(keep_val_target).alias("val_target_action"),

                    pl.col("domain_token").filter(keep_test_target).alias("test_target_domain"),
                    pl.col("item_token").filter(keep_test_target).alias("test_target_item"),
                    pl.col("brand_token").filter(keep_test_target).alias("test_target_brand"),
                    pl.col("action_token").filter(keep_test_target).alias("test_target_action"),
                ])
            )

            if max_len is not None:
                agg = agg.with_columns([
                    pl.col("train_domain").list.slice(-max_len),
                    pl.col("train_item").list.slice(-max_len),
                    pl.col("train_brand").list.slice(-max_len),
                    pl.col("train_action").list.slice(-max_len),
                    pl.col("val_gap_domain").list.slice(-max_len),
                    pl.col("val_gap_item").list.slice(-max_len),
                    pl.col("val_gap_brand").list.slice(-max_len),
                    pl.col("val_gap_action").list.slice(-max_len),
                    pl.col("val_domain").list.slice(-max_len),
                    pl.col("val_item").list.slice(-max_len),
                    pl.col("val_brand").list.slice(-max_len),
                    pl.col("val_action").list.slice(-max_len),
                ])

            # Compute lengths for filtering
            agg = agg.with_columns([
                pl.col("train_domain").list.len().alias("train_len"),
                pl.col("val_target_domain").list.len().alias("val_target_len"),
                pl.col("test_target_domain").list.len().alias("test_target_len"),
                (pl.col("train_domain").list.len() +
                 pl.col("val_gap_domain").list.len() +
                 pl.col("val_domain").list.len()).alias("test_history_len"),
            ])

            agg = (
                agg
                .rename({"user_token": "user"})
                .sort("user")
                .collect(engine="streaming")
            )

            if agg.height == 0:
                continue

            batch_train = 0
            batch_val = 0
            batch_test = 0
            total_users_processed += agg.height

            for row in agg.iter_rows(named=True):
                train_len = row["train_len"]
                val_target_len = row["val_target_len"]
                test_target_len = row["test_target_len"]
                test_history_len = row["test_history_len"]

                # Track skip reasons (a user can be skipped for multiple splits)
                if train_len < min_len:
                    skip_reasons["train_too_short"] += 1
                if train_len < 1:
                    skip_reasons["no_train_history"] += 1
                if val_target_len < 1:
                    skip_reasons["no_val_targets"] += 1
                if test_history_len < 1:
                    skip_reasons["no_test_history"] += 1
                if test_target_len < 1:
                    skip_reasons["no_test_targets"] += 1

                if train_len >= min_len:
                    train_writer.write({
                        "user": int(row["user"]),
                        "domain": np.asarray(row["train_domain"], dtype=np.uint32),
                        "item": np.asarray(row["train_item"], dtype=np.uint32),
                        "brand": np.asarray(row["train_brand"], dtype=np.uint32),
                        "action": np.asarray(row["train_action"], dtype=np.uint32),
                    })
                    batch_train += 1
                    train_domain_counts += np.bincount(row["train_domain"], minlength=num_domain_tokens)
                    train_lengths.append(train_len)
                    # Track unique items per domain in train
                    for d_tok, i_tok in zip(row["train_domain"], row["train_item"]):
                        train_items_by_domain[d_tok].add(i_tok)
                    # Track domains per user
                    user_domains[row["user"]] = set(row["train_domain"])

                if train_len >= 1 and val_target_len >= 1:
                    val_writer.write({
                        "user": int(row["user"]),
                        "domain": np.asarray(row["train_domain"], dtype=np.uint32),
                        "item": np.asarray(row["train_item"], dtype=np.uint32),
                        "brand": np.asarray(row["train_brand"], dtype=np.uint32),
                        "action": np.asarray(row["train_action"], dtype=np.uint32),
                        "target_domain": np.asarray(row["val_target_domain"], dtype=np.uint32),
                        "target_item": np.asarray(row["val_target_item"], dtype=np.uint32),
                        "target_brand": np.asarray(row["val_target_brand"], dtype=np.uint32),
                        "target_action": np.asarray(row["val_target_action"], dtype=np.uint32),
                    })
                    batch_val += 1
                    val_domain_counts += np.bincount(row["val_target_domain"], minlength=num_domain_tokens)
                    val_history_lengths.append(train_len)
                    val_target_lengths.append(val_target_len)
                    # Track unique items per domain in val targets
                    for d_tok, i_tok in zip(row["val_target_domain"], row["val_target_item"]):
                        val_target_items_by_domain[d_tok].add(i_tok)

                if test_history_len >= 1 and test_target_len >= 1:
                    # Concatenate history: train + val_gap + val
                    history_domain = np.concatenate([
                        row["train_domain"], row["val_gap_domain"], row["val_domain"]
                    ]).astype(np.uint32)
                    history_item = np.concatenate([
                        row["train_item"], row["val_gap_item"], row["val_item"]
                    ]).astype(np.uint32)
                    history_brand = np.concatenate([
                        row["train_brand"], row["val_gap_brand"], row["val_brand"]
                    ]).astype(np.uint32)
                    history_action = np.concatenate([
                        row["train_action"], row["val_gap_action"], row["val_action"]
                    ]).astype(np.uint32)

                    if max_len is not None and len(history_domain) > max_len:
                        history_domain = history_domain[-max_len:]
                        history_item = history_item[-max_len:]
                        history_brand = history_brand[-max_len:]
                        history_action = history_action[-max_len:]

                    test_writer.write({
                        "user": int(row["user"]),
                        "domain": history_domain,
                        "item": history_item,
                        "brand": history_brand,
                        "action": history_action,
                        "target_domain": np.asarray(row["test_target_domain"], dtype=np.uint32),
                        "target_item": np.asarray(row["test_target_item"], dtype=np.uint32),
                        "target_brand": np.asarray(row["test_target_brand"], dtype=np.uint32),
                        "target_action": np.asarray(row["test_target_action"], dtype=np.uint32),
                    })
                    batch_test += 1
                    test_domain_counts += np.bincount(row["test_target_domain"], minlength=num_domain_tokens)
                    test_history_lengths.append(len(history_domain))
                    test_target_lengths.append(test_target_len)
                    # Track unique items per domain in test targets
                    for d_tok, i_tok in zip(row["test_target_domain"], row["test_target_item"]):
                        test_target_items_by_domain[d_tok].add(i_tok)

            total_train += batch_train
            total_val += batch_val
            total_test += batch_test
            print(f"  Written: train={batch_train}, val={batch_val}, test={batch_test}")

    print(f"\nTotal written:")
    print(f"  Train: {total_train} users")
    print(f"  Val: {total_val} users")
    print(f"  Test: {total_test} users")

    print_domain_stats(train_domain_counts, domain_map_df, "Domain Distribution (Train)")
    print_domain_stats(val_domain_counts, domain_map_df, "Domain Distribution (Val Targets)")
    print_domain_stats(test_domain_counts, domain_map_df, "Domain Distribution (Test Targets)")

    print_length_distribution(np.array(train_lengths), "Train Sequence Lengths")
    print_length_distribution(np.array(val_history_lengths), "Val History Lengths")
    print_length_distribution(np.array(val_target_lengths), "Val Target Lengths")
    print_length_distribution(np.array(test_history_lengths), "Test History Lengths")
    print_length_distribution(np.array(test_target_lengths), "Test Target Lengths")

    print_filtering_stats(total_users_processed, total_train, total_val, total_test, skip_reasons)

    print_item_coverage_stats(
        train_items_by_domain, val_target_items_by_domain, domain_map_df,
        "Item Coverage: Train History vs Val Targets"
    )
    print_item_coverage_stats(
        train_items_by_domain, test_target_items_by_domain, domain_map_df,
        "Item Coverage: Train History vs Test Targets"
    )

    print_cross_domain_stats(user_domains, domain_map_df)


@hydra.main(version_base=None, config_path="../configs", config_name="preprocess")
def main(cfg: DictConfig) -> None:
    configure_polars(cfg.polars)
    print(OmegaConf.to_yaml(cfg))

    raw_root = cfg.raw.root_dir
    out_root = cfg.preprocessed.root_dir

    enc_pad_token = int(cfg.encoding.pad.token)
    enc_unk_token = int(cfg.encoding.unk.token)
    enc_start_index = int(cfg.encoding.start_index)
    if enc_start_index <= max(enc_pad_token, enc_unk_token):
        raise ValueError(
            "encoding.start_index must be greater than pad_token and unk_token"
        )

    boundaries = compute_period_boundaries(cfg)

    print("Building vocabularies...")
    print("  Building domain vocabulary...")
    domain_map_df = build_domain_map(cfg.raw.domains, enc_start_index)
    print("  Building user vocabulary...")
    user_map_df = build_user_dict(raw_root, enc_start_index)
    print("  Building brand vocabulary...")
    brand_map_df = build_brand_dict(raw_root, cfg.raw.domains, enc_start_index, boundaries)
    print("  Building item vocabulary...")
    item_map_df = build_item_dict(raw_root, cfg.raw.domains, enc_start_index, boundaries)
    print("  Building action vocabulary...")
    action_map_df = build_action_dict(raw_root, cfg.raw.domains,
                                      enc_start_index, boundaries)

    print("Actions:")
    print(action_map_df)

    save_dictionaries(out_root, domain_map_df, user_map_df, brand_map_df,
                      item_map_df, action_map_df)
    save_metainfo(out_root, brand_map_df, domain_map_df, action_map_df,
                  item_map_df, user_map_df, enc_start_index)

    print("Building event streams...")
    payments_lf = None
    if "payments" in cfg.raw.domains:
        payments_lf = expand_payments_with_receipts(raw_root, boundaries)

    domain_lfs: list[pl.LazyFrame] = []
    for domain in cfg.raw.domains:
        if domain == "payments":
            base = payments_lf
        else:
            base = scan_events_for_domain(raw_root, domain, boundaries)
            base = normalize_schemas(domain, base)
        base = add_domain(base, domain)
        domain_lfs.append(base)

    all_events = pl.concat(domain_lfs, how="vertical")

    print("Counting raw events by domain...")
    raw_domain_counts = (all_events.group_by("domain").agg(
        pl.len().alias("count")).collect(engine="streaming"))
    num_domains = domain_map_df["domain_token"].max() + 1
    raw_counts = np.zeros(num_domains, dtype=np.int64)
    for row in raw_domain_counts.iter_rows(named=True):
        domain_name = row["domain"]
        count = row["count"]
        token_row = domain_map_df.filter(pl.col("domain") == domain_name)
        if token_row.height > 0:
            token = token_row["domain_token"][0]
            raw_counts[token] = count
    print_domain_stats(raw_counts, domain_map_df,
                       "Domain Distribution (Raw Events)")

    # Collect action_type by domain statistics (single streaming pass)
    print("Counting action types by domain...")
    action_domain_stats = (all_events.group_by(["domain", "action_type"]).agg(
        pl.len().alias("count")).collect(engine="streaming"))

    num_actions = int(action_map_df["action_token"].max()) + 1
    num_domains = int(domain_map_df["domain_token"].max()) + 1
    action_domain_counts = np.zeros((num_actions, num_domains), dtype=np.int64)

    for row in action_domain_stats.iter_rows(named=True):
        domain_name = row["domain"]
        action_name = row["action_type"]
        count = row["count"]

        domain_row = domain_map_df.filter(pl.col("domain") == domain_name)
        action_row = action_map_df.filter(pl.col("action_type") == action_name)

        if domain_row.height > 0 and action_row.height > 0:
            d_token = int(domain_row["domain_token"][0])
            a_token = int(action_row["action_token"][0])
            action_domain_counts[a_token, d_token] = count

    print_action_domain_stats(action_domain_counts, action_map_df,
                              domain_map_df,
                              "Action Types by Domain (Raw Events)")

    domain_map = domain_map_df.lazy()
    user_map = user_map_df.lazy()
    brand_map = brand_map_df.lazy()
    item_map = item_map_df.lazy()
    action_map = action_map_df.lazy()

    print("Encoding items...")
    items_encoded = build_items_encoded(raw_root, cfg.raw.domains, item_map,
                                        brand_map, domain_map)

    print("Counting items per domain...")
    items_per_domain = (items_encoded.group_by("domain").agg(
        pl.col("item_token").n_unique().alias("unique_items")).collect(
            engine="streaming"))
    print(f"\n{'='*60}")
    print("Item Catalog Size by Domain")
    print(f"{'='*60}")
    print(f"{'Domain':<20} {'Unique Items':>18}")
    print("-" * 60)
    total_items = 0
    for row in items_per_domain.sort("unique_items",
                                     descending=True).iter_rows(named=True):
        print(f"{row['domain']:<20} {row['unique_items']:>18,}")
        total_items += row['unique_items']
    print("-" * 60)
    print(f"{'TOTAL':<20} {total_items:>18,}")
    print()

    print("Saving auxiliary files...")
    aux_dir = os.path.join(out_root, "aux")
    os.makedirs(aux_dir, exist_ok=True)

    users_encoded = pl.scan_parquet(os.path.join(raw_root, "users.pq")).join(
        user_map, on="user_id", how="left")
    brands_path = os.path.join(raw_root, "brands.pq")
    brands_encoded = pl.scan_parquet(brands_path).join(
        brand_map, on="brand_id",
        how="left") if os.path.exists(brands_path) else brand_map

    items_encoded.sink_parquet(
        os.path.join(aux_dir, "items_encoded.parquet"),
        compression=cfg.preprocessed.parquet_compression)
    users_encoded.sink_parquet(
        os.path.join(aux_dir, "users_encoded.parquet"),
        compression=cfg.preprocessed.parquet_compression)
    brands_encoded.sink_parquet(
        os.path.join(aux_dir, "brands_encoded.parquet"),
        compression=cfg.preprocessed.parquet_compression)

    if cfg.sequences.mds.enabled:
        print("Building unified MDS dataset...")

        encoding_cfg = cfg.encoding

        drop_train_tokens = {
            "domain":
            resolve_drop_tokens(cfg.drop.train_domain, domain_map_df, "domain",
                                "domain_token", encoding_cfg),
            "item":
            resolve_drop_tokens(cfg.drop.train_item, item_map_df, "item_id",
                                "item_token", encoding_cfg),
            "brand":
            resolve_drop_tokens(cfg.drop.train_brand, brand_map_df, "brand_id",
                                "brand_token", encoding_cfg),
            "action":
            resolve_drop_tokens(cfg.drop.train_action, action_map_df,
                                "action_type", "action_token", encoding_cfg),
        }

        drop_target_tokens = {
            "domain":
            resolve_drop_tokens(cfg.drop.target_domain, domain_map_df,
                                "domain", "domain_token", encoding_cfg),
            "item":
            resolve_drop_tokens(cfg.drop.target_item, item_map_df, "item_id",
                                "item_token", encoding_cfg),
            "brand":
            resolve_drop_tokens(cfg.drop.target_brand, brand_map_df,
                                "brand_id", "brand_token", encoding_cfg),
            "action":
            resolve_drop_tokens(cfg.drop.target_action, action_map_df,
                                "action_type", "action_token", encoding_cfg),
        }

        process_split_mds(all_events, user_map_df, item_map, brand_map,
                          domain_map_df, action_map_df, items_encoded,
                          drop_train_tokens, drop_target_tokens, cfg, out_root,
                          enc_unk_token)

    print("Done!")


if __name__ == "__main__":
    main()
