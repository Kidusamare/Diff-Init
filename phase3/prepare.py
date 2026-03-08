from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, List

import torch

from .dataset import GraphDiffusionDataset
from .utils import (
    DEFAULT_NORMALIZATION_MODE,
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_PHASE2_DIR,
    DEFAULT_SPLIT_SEED,
    DEFAULT_VAL_FRACTION,
    ROW_SLOT_FEATURE_NAMES,
    active_value_summary,
    build_phase3_path,
    build_sparse_edge_index,
    compute_mask_stats,
    edge_density,
    ensure_dir,
    load_phase2_index,
    load_phase2_sample,
    owner_vocab_payload,
    remap_owner_ids,
    save_json,
    save_jsonl,
    slot_vocab_payload,
    stratified_split,
    timestamp_iso,
)


def _record_summary(index_row: Dict[str, object], sample: Dict[str, object]) -> Dict[str, object]:
    metadata_raw = sample["metadata_raw"]
    return {
        "run_id": str(index_row["run_id"]),
        "sample_path": str(index_row["sample_path"]),
        "schema_hash": str(index_row["schema_hash"]),
        "num_conv_blocks": int(metadata_raw["num_conv_blocks"]),
    }


def run_audit(args: argparse.Namespace) -> Dict[str, object]:
    phase2_dir = Path(args.phase2_dir)
    rows = load_phase2_index(phase2_dir=phase2_dir, limit=args.limit)
    if not rows:
        raise ValueError(f"no Phase 2 index rows found in {phase2_dir}")

    owner_values: set[int] = set()
    dense_densities: List[float] = []
    sparse_densities: List[float] = []
    metadata_dims: set[int] = set()
    row_counts: List[int] = []
    summaries: List[Dict[str, object]] = []

    for row in rows:
        sample = load_phase2_sample(Path(str(row["sample_path"])))
        layer2 = torch.as_tensor(sample["layer2"], dtype=torch.float32)
        row_owner = torch.as_tensor(sample["row_owner"], dtype=torch.long)
        sparse_edge_index = build_sparse_edge_index(row_owner)
        owner_values.update(int(v) for v in row_owner.unique().tolist())
        dense_densities.append(float(layer2.mean().item()))
        sparse_densities.append(edge_density(sparse_edge_index, num_nodes=int(row_owner.numel())))
        metadata_dims.add(int(torch.as_tensor(sample["metadata_cond"]).numel()))
        row_counts.append(int(row_owner.numel()))
        summaries.append(_record_summary(row, sample))

    return {
        "timestamp_iso": timestamp_iso(),
        "mode": "audit",
        "phase2_dir": str(phase2_dir),
        "records_scanned": len(rows),
        "dense_layer2_density_mean": float(sum(dense_densities) / len(dense_densities)),
        "dense_layer2_density_min": float(min(dense_densities)),
        "dense_layer2_density_max": float(max(dense_densities)),
        "sparse_edge_density_mean": float(sum(sparse_densities) / len(sparse_densities)),
        "sparse_edge_density_min": float(min(sparse_densities)),
        "sparse_edge_density_max": float(max(sparse_densities)),
        "row_owner_raw_values": sorted(owner_values),
        "metadata_cond_dims": sorted(metadata_dims),
        "row_counts": sorted(set(row_counts)),
        "sample_runs": [row["run_id"] for row in summaries[:5]],
    }


def _build_owner_vocab(rows: List[Dict[str, object]]) -> Dict[str, object]:
    raw_values: set[int] = set()
    for row in rows:
        sample = load_phase2_sample(Path(str(row["sample_path"])))
        row_owner = torch.as_tensor(sample["row_owner"], dtype=torch.long)
        raw_values.update(int(v) for v in row_owner.unique().tolist())
    return owner_vocab_payload(sorted(raw_values))


def _build_slot_vocab(rows: List[Dict[str, object]]) -> Dict[str, object]:
    if not rows:
        raise ValueError("cannot build slot vocab from empty row set")
    sample = load_phase2_sample(Path(str(rows[0]["sample_path"])))
    return slot_vocab_payload(list(sample["tensor_slices"].keys()))


def _build_stats_and_edges(
    rows: List[Dict[str, object]],
    owner_vocab: Dict[str, object],
    slot_vocab: Dict[str, object],
    prep_dir: Path,
    normalization_mode: str,
) -> tuple[Dict[str, object], Dict[str, object], Dict[str, object], List[Dict[str, object]]]:
    raw_to_mapped = {int(raw): int(mapped) for raw, mapped in owner_vocab["raw_to_mapped"].items()}
    per_owner_values: Dict[int, List[torch.Tensor]] = {mapped: [] for mapped in raw_to_mapped.values()}
    per_slot_values: Dict[str, List[torch.Tensor]] = {slot: [] for slot in slot_vocab["slot_order"]}
    all_values: List[torch.Tensor] = []
    prepared_rows: List[Dict[str, object]] = []
    metadata_dims: set[int] = set()
    sparse_densities: List[float] = []
    dense_densities: List[float] = []

    edge_dir = ensure_dir(prep_dir / "edge_index")

    for row in rows:
        sample_path = Path(str(row["sample_path"]))
        sample = load_phase2_sample(sample_path)
        layer1 = torch.as_tensor(sample["layer1_fp32"], dtype=torch.float32)
        layer2 = torch.as_tensor(sample["layer2"], dtype=torch.float32)
        layer3 = torch.as_tensor(sample["layer3"], dtype=torch.float32)
        row_owner = torch.as_tensor(sample["row_owner"], dtype=torch.long)
        owner_ids = remap_owner_ids(row_owner=row_owner, raw_to_mapped=raw_to_mapped)
        flat_layer1 = layer1.contiguous().view(-1)

        active = layer1[layer3.to(torch.bool)]
        all_values.append(active.to(torch.float32))

        for mapped_id in sorted(set(raw_to_mapped.values())):
            owner_rows = owner_ids == mapped_id
            if bool(owner_rows.any().item()):
                owner_values = layer1[owner_rows][layer3[owner_rows].to(torch.bool)]
                if owner_values.numel() > 0:
                    per_owner_values[mapped_id].append(owner_values.to(torch.float32))

        for slot_name in slot_vocab["slot_order"]:
            slot_slice = sample["tensor_slices"][slot_name]
            start = int(slot_slice["start"])
            numel = int(slot_slice["numel"])
            if numel > 0:
                per_slot_values[slot_name].append(flat_layer1[start : start + numel].to(torch.float32))

        edge_index = build_sparse_edge_index(row_owner)
        edge_path = edge_dir / f"{row['run_id']}.pt"
        torch.save(edge_index.cpu(), edge_path)

        dense_densities.append(float(layer2.mean().item()))
        sparse_densities.append(edge_density(edge_index=edge_index, num_nodes=int(row_owner.numel())))
        metadata_dims.add(int(torch.as_tensor(sample["metadata_cond"]).numel()))

        prepared_rows.append(
            {
                "run_id": str(row["run_id"]),
                "sample_path": str(sample_path),
                "edge_index_path": str(edge_path),
                "num_conv_blocks": int(sample["metadata_raw"]["num_conv_blocks"]),
                "schema_hash": str(row["schema_hash"]),
            }
        )

    concatenated = torch.cat(all_values, dim=0) if all_values else torch.tensor([], dtype=torch.float32)
    global_mu, global_sigma, global_count = compute_mask_stats(concatenated, torch.ones_like(concatenated))

    per_owner_stats: Dict[str, object] = {}
    for mapped_id, tensors in per_owner_values.items():
        if tensors:
            joined = torch.cat(tensors, dim=0)
            mu, sigma, count = compute_mask_stats(joined, torch.ones_like(joined))
        else:
            mu, sigma, count = 0.0, 1.0, 0
        per_owner_stats[str(mapped_id)] = {
            "mu": mu,
            "sigma": sigma,
            "count": count,
            "raw_owner": int(owner_vocab["mapped_to_raw"][str(mapped_id)]),
        }

    norm_stats = {
        "timestamp_iso": timestamp_iso(),
        "global_mu": global_mu,
        "global_sigma": global_sigma,
        "active_entry_count": global_count,
        "metadata_cond_dim": int(next(iter(metadata_dims))) if metadata_dims else 0,
        "raw_to_mapped": owner_vocab["raw_to_mapped"],
        "dense_layer2_density_mean": float(sum(dense_densities) / len(dense_densities)),
        "sparse_edge_density_mean": float(sum(sparse_densities) / len(sparse_densities)),
    }

    per_owner_payload = {
        "timestamp_iso": timestamp_iso(),
        "owner_stats": per_owner_stats,
    }

    slot_stats: Dict[str, object] = {}
    for slot_name in slot_vocab["slot_order"]:
        tensors = per_slot_values[slot_name]
        if tensors:
            joined = torch.cat(tensors, dim=0)
            mu, sigma, count = compute_mask_stats(joined, torch.ones_like(joined))
        else:
            mu, sigma, count = 0.0, 1.0, 0
        slot_stats[slot_name] = {
            "slot_id": int(slot_vocab["slot_to_id"][slot_name]),
            "mu": mu,
            "sigma": sigma,
            "count": count,
            "is_bias": slot_name.endswith(".bias"),
        }

    slot_payload = {
        "timestamp_iso": timestamp_iso(),
        "normalization_mode": str(normalization_mode),
        "slot_order": slot_vocab["slot_order"],
        "slot_to_id": slot_vocab["slot_to_id"],
        "id_to_slot": slot_vocab["id_to_slot"],
        "slot_feature_names": list(ROW_SLOT_FEATURE_NAMES),
        "slot_feature_dim": len(ROW_SLOT_FEATURE_NAMES),
        "slot_stats": slot_stats,
    }
    return norm_stats, per_owner_payload, slot_payload, prepared_rows


def run_build(args: argparse.Namespace) -> Dict[str, object]:
    phase2_dir = Path(args.phase2_dir)
    output_root = Path(args.output_root)
    prep_dir = ensure_dir(build_phase3_path(output_root, "prep"))

    index_rows = load_phase2_index(phase2_dir=phase2_dir, limit=args.limit)
    if not index_rows:
        raise ValueError(f"no Phase 2 records found in {phase2_dir}")

    owner_vocab = _build_owner_vocab(index_rows)
    slot_vocab = _build_slot_vocab(index_rows)
    norm_stats, per_owner_stats, slot_stats, prepared_rows = _build_stats_and_edges(
        rows=index_rows,
        owner_vocab=owner_vocab,
        slot_vocab=slot_vocab,
        prep_dir=prep_dir,
        normalization_mode=str(getattr(args, "normalization_mode", DEFAULT_NORMALIZATION_MODE)),
    )
    norm_stats["normalization_mode"] = str(getattr(args, "normalization_mode", DEFAULT_NORMALIZATION_MODE))
    norm_stats["slot_feature_dim"] = len(ROW_SLOT_FEATURE_NAMES)
    norm_stats["slot_order"] = slot_vocab["slot_order"]
    norm_stats["slot_to_id"] = slot_vocab["slot_to_id"]

    split_by_run = stratified_split(
        rows=prepared_rows,
        val_fraction=float(args.val_fraction),
        split_seed=int(args.split_seed),
    )
    for row in prepared_rows:
        row["split"] = split_by_run[str(row["run_id"])]

    split_manifest = {
        "timestamp_iso": timestamp_iso(),
        "split_seed": int(args.split_seed),
        "val_fraction": float(args.val_fraction),
        "train_count": sum(1 for row in prepared_rows if row["split"] == "train"),
        "val_count": sum(1 for row in prepared_rows if row["split"] == "val"),
        "run_to_split": split_by_run,
    }

    save_json(prep_dir / "owner_vocab.json", owner_vocab)
    save_json(prep_dir / "norm_stats.json", norm_stats)
    save_json(prep_dir / "per_owner_stats.json", per_owner_stats)
    save_json(prep_dir / "slot_stats.json", slot_stats)
    save_json(prep_dir / "split_manifest.json", split_manifest)
    save_jsonl(prep_dir / "index.jsonl", prepared_rows)

    return {
        "timestamp_iso": timestamp_iso(),
        "mode": "build",
        "phase2_dir": str(phase2_dir),
        "prep_dir": str(prep_dir),
        "records_built": len(prepared_rows),
        "train_count": split_manifest["train_count"],
        "val_count": split_manifest["val_count"],
        "owner_vocab_raw_values": owner_vocab["raw_values"],
        "metadata_cond_dim": norm_stats["metadata_cond_dim"],
        "global_mu": norm_stats["global_mu"],
        "global_sigma": norm_stats["global_sigma"],
        "normalization_mode": norm_stats["normalization_mode"],
    }


def run_smoke(args: argparse.Namespace) -> Dict[str, object]:
    prep_dir = Path(args.prep_dir)
    train_dataset = GraphDiffusionDataset(prep_dir=prep_dir, split="train")
    if len(train_dataset) == 0:
        raise ValueError(f"prepared dataset at {prep_dir} has no train rows")

    item = train_dataset[0]
    active_mask = item.mask.to(torch.bool)
    active_values = item.x0[active_mask]
    summary = active_value_summary(item.x0, item.mask)
    return {
        "timestamp_iso": timestamp_iso(),
        "mode": "smoke",
        "prep_dir": str(prep_dir),
        "train_len": len(train_dataset),
        "run_id": item.run_id,
        "x0_shape": list(item.x0.shape),
        "edge_index_shape": list(item.edge_index.shape),
        "mask_shape": list(item.mask.shape),
        "cond_shape": list(item.cond.shape),
        "owner_ids_unique": sorted({int(v) for v in item.owner_ids.tolist()}),
        "slot_ids_unique": sorted({int(v) for v in item.slot_ids.tolist()}),
        "slot_features_shape": list(item.slot_features.shape),
        "active_value_mean": float(active_values.mean().item()) if active_values.numel() else 0.0,
        "active_value_std": float(active_values.std(unbiased=False).item()) if active_values.numel() else 0.0,
        "active_summary": summary,
        "normalization_mode": str(train_dataset.normalization_mode),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Phase 3 prep pipeline")
    parser.add_argument("--mode", choices=("audit", "build", "smoke"), required=True)
    parser.add_argument("--phase2-dir", default=str(DEFAULT_PHASE2_DIR))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--prep-dir", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--split-seed", type=int, default=DEFAULT_SPLIT_SEED)
    parser.add_argument("--val-fraction", type=float, default=DEFAULT_VAL_FRACTION)
    parser.add_argument("--normalization-mode", choices=("global", "per_slot"), default=DEFAULT_NORMALIZATION_MODE)
    return parser


def main(argv: List[str] | None = None) -> Dict[str, object]:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.mode == "audit":
        summary = run_audit(args)
    elif args.mode == "build":
        summary = run_build(args)
    else:
        if args.prep_dir is None:
            args.prep_dir = str(build_phase3_path(Path(args.output_root), "prep"))
        summary = run_smoke(args)

    print(json_dumps(summary))
    return summary


def json_dumps(payload: Dict[str, object]) -> str:
    import json

    return json.dumps(payload, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
