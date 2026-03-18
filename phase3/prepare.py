from __future__ import annotations

import argparse
import json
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
    GRAPH_FORMAT_HOMOGENEOUS,
    GRAPH_FORMAT_ROWSLOT_HETERO,
    GRAPH_FORMAT_ROWSLOTLAYER_TRIPARTITE,
    ROW_SLOT_FEATURE_NAMES,
    active_value_summary,
    build_phase3_path,
    build_sparse_edge_index,
    compute_mask_stats,
    edge_density,
    ensure_dir,
    graph_format_from_phase2_dir,
    load_json,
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


def _phase2_manifest(phase2_dir: Path) -> Dict[str, object]:
    manifest_path = phase2_dir / "schema_manifest.json"
    if manifest_path.exists():
        return load_json(manifest_path)
    rows = load_phase2_index(phase2_dir=phase2_dir, limit=1)
    if not rows:
        raise FileNotFoundError(f"no schema manifest or index rows found in {phase2_dir}")
    sample = load_phase2_sample(Path(str(rows[0]["sample_path"])))
    return {
        "schema_version": str(sample.get("schema_version", "graph_tensor_v1")),
        "schema_hash": str(sample.get("schema_hash", rows[0].get("schema_hash", ""))),
    }


def _overlap_audit_payload(phase2_dir: Path) -> Dict[str, object] | None:
    audit_path = phase2_dir / "overlap_audit.json"
    if not audit_path.exists():
        return None
    return load_json(audit_path)


def _record_summary(index_row: Dict[str, object], sample: Dict[str, object], graph_format: str) -> Dict[str, object]:
    metadata_raw = sample["metadata_raw"]
    summary = {
        "run_id": str(index_row["run_id"]),
        "sample_path": str(index_row["sample_path"]),
        "schema_hash": str(index_row["schema_hash"]),
        "num_conv_blocks": int(metadata_raw["num_conv_blocks"]),
        "graph_format": str(graph_format),
    }
    return summary


def run_audit(args: argparse.Namespace) -> Dict[str, object]:
    phase2_dir = Path(args.phase2_dir)
    rows = load_phase2_index(phase2_dir=phase2_dir, limit=args.limit)
    if not rows:
        raise ValueError(f"no Phase 2 index rows found in {phase2_dir}")

    graph_format = graph_format_from_phase2_dir(phase2_dir)
    metadata_dims: set[int] = set()
    row_counts: List[int] = []
    summaries: List[Dict[str, object]] = []

    if graph_format in (GRAPH_FORMAT_ROWSLOT_HETERO, GRAPH_FORMAT_ROWSLOTLAYER_TRIPARTITE):
        row_local_densities: List[float] = []
        row_slot_densities: List[float] = []
        slot_struct_densities: List[float] = []
        slot_layer_densities: List[float] = []
        layer_struct_densities: List[float] = []
        row_feature_dims: set[int] = set()
        slot_feature_dims: set[int] = set()
        slot_counts: set[int] = set()
        layer_feature_dims: set[int] = set()
        layer_counts: set[int] = set()

        for row in rows:
            sample = load_phase2_sample(Path(str(row["sample_path"])))
            row_count = int(torch.as_tensor(sample["layer3"]).shape[0])
            slot_count = int(torch.as_tensor(sample["slot_features"]).shape[0])
            row_local_edge_index = torch.as_tensor(sample["row_local_edge_index"], dtype=torch.long)
            row_slot_edge_index = torch.as_tensor(sample["row_slot_edge_index"], dtype=torch.long)
            slot_struct_edge_index = torch.as_tensor(sample["slot_struct_edge_index"], dtype=torch.long)

            metadata_dims.add(int(torch.as_tensor(sample["metadata_cond"]).numel()))
            row_counts.append(row_count)
            slot_counts.add(slot_count)
            row_feature_dims.add(int(torch.as_tensor(sample["row_features_static"]).shape[-1]))
            slot_feature_dims.add(int(torch.as_tensor(sample["slot_features"]).shape[-1]))
            row_local_densities.append(edge_density(row_local_edge_index, num_nodes=row_count))
            row_slot_densities.append(float(row_slot_edge_index.shape[1]) / float(max(row_count * slot_count, 1)))
            slot_struct_densities.append(float(slot_struct_edge_index.shape[1]) / float(max(slot_count * slot_count, 1)))
            if graph_format == GRAPH_FORMAT_ROWSLOTLAYER_TRIPARTITE:
                layer_count = int(torch.as_tensor(sample["layer_features"]).shape[0])
                slot_layer_edge_index = torch.as_tensor(sample["slot_layer_edge_index"], dtype=torch.long)
                layer_struct_edge_index = torch.as_tensor(sample["layer_struct_edge_index"], dtype=torch.long)
                layer_counts.add(layer_count)
                layer_feature_dims.add(int(torch.as_tensor(sample["layer_features"]).shape[-1]))
                slot_layer_densities.append(float(slot_layer_edge_index.shape[1]) / float(max(slot_count * layer_count, 1)))
                layer_struct_densities.append(float(layer_struct_edge_index.shape[1]) / float(max(layer_count * layer_count, 1)))
            summaries.append(_record_summary(row, sample, graph_format))

        overlap_audit = _overlap_audit_payload(phase2_dir)
        payload = {
            "timestamp_iso": timestamp_iso(),
            "mode": "audit",
            "phase2_dir": str(phase2_dir),
            "graph_format": graph_format,
            "phase2_schema_version": str(_phase2_manifest(phase2_dir)["schema_version"]),
            "records_scanned": len(rows),
            "row_local_edge_density_mean": float(sum(row_local_densities) / len(row_local_densities)),
            "row_local_edge_density_min": float(min(row_local_densities)),
            "row_local_edge_density_max": float(max(row_local_densities)),
            "row_slot_edge_density_mean": float(sum(row_slot_densities) / len(row_slot_densities)),
            "row_slot_edge_density_min": float(min(row_slot_densities)),
            "row_slot_edge_density_max": float(max(row_slot_densities)),
            "slot_struct_edge_density_mean": float(sum(slot_struct_densities) / len(slot_struct_densities)),
            "slot_struct_edge_density_min": float(min(slot_struct_densities)),
            "slot_struct_edge_density_max": float(max(slot_struct_densities)),
            "metadata_cond_dims": sorted(metadata_dims),
            "row_counts": sorted(set(row_counts)),
            "slot_counts": sorted(slot_counts),
            "row_feature_dims": sorted(row_feature_dims),
            "slot_feature_dims": sorted(slot_feature_dims),
            "overlap_audit_present": overlap_audit is not None,
            "overlap_audit_passed": None if overlap_audit is None else bool(overlap_audit.get("passed_hard_failures", False)),
            "sample_runs": [row["run_id"] for row in summaries[:5]],
        }
        if graph_format == GRAPH_FORMAT_ROWSLOTLAYER_TRIPARTITE:
            payload["slot_layer_edge_density_mean"] = float(sum(slot_layer_densities) / len(slot_layer_densities))
            payload["slot_layer_edge_density_min"] = float(min(slot_layer_densities))
            payload["slot_layer_edge_density_max"] = float(max(slot_layer_densities))
            payload["layer_struct_edge_density_mean"] = float(sum(layer_struct_densities) / len(layer_struct_densities))
            payload["layer_struct_edge_density_min"] = float(min(layer_struct_densities))
            payload["layer_struct_edge_density_max"] = float(max(layer_struct_densities))
            payload["layer_counts"] = sorted(layer_counts)
            payload["layer_feature_dims"] = sorted(layer_feature_dims)
        return payload

    owner_values: set[int] = set()
    dense_densities: List[float] = []
    sparse_densities: List[float] = []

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
        summaries.append(_record_summary(row, sample, graph_format))

    return {
        "timestamp_iso": timestamp_iso(),
        "mode": "audit",
        "phase2_dir": str(phase2_dir),
        "graph_format": graph_format,
        "phase2_schema_version": str(_phase2_manifest(phase2_dir)["schema_version"]),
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
        if "row_owner" not in sample:
            continue
        row_owner = torch.as_tensor(sample["row_owner"], dtype=torch.long)
        raw_values.update(int(v) for v in row_owner.unique().tolist())
    return owner_vocab_payload(sorted(raw_values))


def _build_slot_vocab(rows: List[Dict[str, object]]) -> Dict[str, object]:
    if not rows:
        raise ValueError("cannot build slot vocab from empty row set")
    sample = load_phase2_sample(Path(str(rows[0]["sample_path"])))
    return slot_vocab_payload(list(sample["tensor_slices"].keys()))


def _build_stats_and_records(
    rows: List[Dict[str, object]],
    owner_vocab: Dict[str, object],
    slot_vocab: Dict[str, object],
    prep_dir: Path,
    normalization_mode: str,
    graph_format: str,
) -> tuple[Dict[str, object], Dict[str, object], Dict[str, object], List[Dict[str, object]], Dict[str, object]]:
    raw_to_mapped = {int(raw): int(mapped) for raw, mapped in owner_vocab["raw_to_mapped"].items()}
    per_owner_values: Dict[int, List[torch.Tensor]] = {mapped: [] for mapped in raw_to_mapped.values()}
    per_slot_values: Dict[str, List[torch.Tensor]] = {slot: [] for slot in slot_vocab["slot_order"]}
    all_values: List[torch.Tensor] = []
    prepared_rows: List[Dict[str, object]] = []
    metadata_dims: set[int] = set()
    sparse_densities: List[float] = []
    dense_densities: List[float] = []
    row_feature_dims: set[int] = set()
    slot_feature_dims: set[int] = set()
    slot_counts: set[int] = set()
    layer_feature_dims: set[int] = set()
    layer_counts: set[int] = set()

    if graph_format == GRAPH_FORMAT_HOMOGENEOUS:
        edge_dir = ensure_dir(prep_dir / "edge_index")
    else:
        edge_dir = None

    for row in rows:
        sample_path = Path(str(row["sample_path"]))
        sample = load_phase2_sample(sample_path)
        layer1 = torch.as_tensor(sample["layer1_fp32"], dtype=torch.float32)
        layer3 = torch.as_tensor(sample["layer3"], dtype=torch.float32)
        flat_layer1 = layer1.contiguous().view(-1)

        active = layer1[layer3.to(torch.bool)]
        all_values.append(active.to(torch.float32))

        if "row_owner" in sample:
            owner_ids = remap_owner_ids(
                row_owner=torch.as_tensor(sample["row_owner"], dtype=torch.long),
                raw_to_mapped=raw_to_mapped,
            )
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

        metadata_dims.add(int(torch.as_tensor(sample["metadata_cond"]).numel()))

        prepared_row = {
            "run_id": str(row["run_id"]),
            "sample_path": str(sample_path),
            "num_conv_blocks": int(sample["metadata_raw"]["num_conv_blocks"]),
            "schema_hash": str(row["schema_hash"]),
            "graph_format": graph_format,
        }

        if graph_format == GRAPH_FORMAT_HOMOGENEOUS:
            layer2 = torch.as_tensor(sample["layer2"], dtype=torch.float32)
            row_owner = torch.as_tensor(sample["row_owner"], dtype=torch.long)
            edge_index = build_sparse_edge_index(row_owner)
            edge_path = edge_dir / f"{row['run_id']}.pt"
            torch.save(edge_index.cpu(), edge_path)
            dense_densities.append(float(layer2.mean().item()))
            sparse_densities.append(edge_density(edge_index=edge_index, num_nodes=int(row_owner.numel())))
            prepared_row["edge_index_path"] = str(edge_path)
        else:
            row_feature_dims.add(int(torch.as_tensor(sample["row_features_static"]).shape[-1]))
            slot_feature_dims.add(int(torch.as_tensor(sample["slot_features"]).shape[-1]))
            slot_counts.add(int(torch.as_tensor(sample["slot_features"]).shape[0]))
            if graph_format == GRAPH_FORMAT_ROWSLOTLAYER_TRIPARTITE:
                layer_feature_dims.add(int(torch.as_tensor(sample["layer_features"]).shape[-1]))
                layer_counts.add(int(torch.as_tensor(sample["layer_features"]).shape[0]))

        prepared_rows.append(prepared_row)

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
        "normalization_mode": str(normalization_mode),
        "slot_order": slot_vocab["slot_order"],
        "slot_to_id": slot_vocab["slot_to_id"],
        "graph_format": graph_format,
    }
    if graph_format == GRAPH_FORMAT_HOMOGENEOUS:
        norm_stats["dense_layer2_density_mean"] = float(sum(dense_densities) / len(dense_densities))
        norm_stats["sparse_edge_density_mean"] = float(sum(sparse_densities) / len(sparse_densities))
        norm_stats["slot_feature_dim"] = len(ROW_SLOT_FEATURE_NAMES)
    else:
        norm_stats["slot_feature_dim"] = int(next(iter(slot_feature_dims))) if slot_feature_dims else 0
        norm_stats["row_feature_dim"] = int(next(iter(row_feature_dims))) if row_feature_dims else 0
        norm_stats["num_slots"] = int(next(iter(slot_counts))) if slot_counts else 0
        if graph_format == GRAPH_FORMAT_ROWSLOTLAYER_TRIPARTITE:
            norm_stats["layer_feature_dim"] = int(next(iter(layer_feature_dims))) if layer_feature_dims else 0
            norm_stats["num_layers"] = int(next(iter(layer_counts))) if layer_counts else 0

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

    phase2_manifest = None
    if rows:
        phase2_manifest = load_json(Path(str(Path(str(rows[0]["sample_path"])).parents[1] / "schema_manifest.json")))
    slot_payload = {
        "timestamp_iso": timestamp_iso(),
        "normalization_mode": str(normalization_mode),
        "slot_order": slot_vocab["slot_order"],
        "slot_to_id": slot_vocab["slot_to_id"],
        "id_to_slot": slot_vocab["id_to_slot"],
        "slot_stats": slot_stats,
    }
    if graph_format == GRAPH_FORMAT_HOMOGENEOUS:
        slot_payload["slot_feature_names"] = list(ROW_SLOT_FEATURE_NAMES)
        slot_payload["slot_feature_dim"] = len(ROW_SLOT_FEATURE_NAMES)
    else:
        slot_payload["slot_feature_names"] = list(phase2_manifest.get("slot_feature_names", [])) if phase2_manifest else []
        slot_payload["slot_feature_dim"] = int(norm_stats["slot_feature_dim"])
        slot_payload["row_feature_names"] = list(phase2_manifest.get("row_feature_names", [])) if phase2_manifest else []
        slot_payload["row_feature_dim"] = int(norm_stats.get("row_feature_dim", 0))
        if graph_format == GRAPH_FORMAT_ROWSLOTLAYER_TRIPARTITE:
            slot_payload["layer_feature_names"] = list(phase2_manifest.get("layer_feature_names", [])) if phase2_manifest else []
            slot_payload["layer_feature_dim"] = int(norm_stats.get("layer_feature_dim", 0))

    prep_metadata = {
        "timestamp_iso": timestamp_iso(),
        "phase2_dir": str(Path(str(rows[0]["sample_path"])).parents[1]) if rows else "",
        "phase2_schema_version": str(phase2_manifest.get("schema_version", "")) if phase2_manifest else "",
        "graph_format": graph_format,
        "metadata_cond_dim": int(norm_stats["metadata_cond_dim"]),
        "normalization_mode": str(normalization_mode),
        "slot_feature_dim": int(norm_stats["slot_feature_dim"]),
        "row_feature_dim": int(norm_stats.get("row_feature_dim", 0)),
        "num_slots": int(norm_stats.get("num_slots", len(slot_vocab["slot_order"]))),
    }
    if graph_format == GRAPH_FORMAT_ROWSLOTLAYER_TRIPARTITE:
        prep_metadata["layer_feature_dim"] = int(norm_stats.get("layer_feature_dim", 0))
        prep_metadata["num_layers"] = int(norm_stats.get("num_layers", 0))
    return norm_stats, per_owner_payload, slot_payload, prepared_rows, prep_metadata


def run_build(args: argparse.Namespace) -> Dict[str, object]:
    phase2_dir = Path(args.phase2_dir)
    output_root = Path(args.output_root)
    prep_dir = ensure_dir(build_phase3_path(output_root, "prep"))
    graph_format = graph_format_from_phase2_dir(phase2_dir)

    if graph_format in (GRAPH_FORMAT_ROWSLOT_HETERO, GRAPH_FORMAT_ROWSLOTLAYER_TRIPARTITE):
        overlap_audit = _overlap_audit_payload(phase2_dir)
        if overlap_audit is None:
            raise FileNotFoundError(f"missing overlap audit for row-slot phase2 dir: {phase2_dir / 'overlap_audit.json'}")
        if not bool(overlap_audit.get("passed_hard_failures", False)):
            raise AssertionError(f"phase2 overlap audit failed for {phase2_dir}")

    index_rows = load_phase2_index(phase2_dir=phase2_dir, limit=args.limit)
    if not index_rows:
        raise ValueError(f"no Phase 2 records found in {phase2_dir}")

    owner_vocab = _build_owner_vocab(index_rows)
    slot_vocab = _build_slot_vocab(index_rows)
    norm_stats, per_owner_stats, slot_stats, prepared_rows, prep_metadata = _build_stats_and_records(
        rows=index_rows,
        owner_vocab=owner_vocab,
        slot_vocab=slot_vocab,
        prep_dir=prep_dir,
        normalization_mode=str(getattr(args, "normalization_mode", DEFAULT_NORMALIZATION_MODE)),
        graph_format=graph_format,
    )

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
        "graph_format": graph_format,
        "phase2_schema_version": str(_phase2_manifest(phase2_dir)["schema_version"]),
    }
    if graph_format == GRAPH_FORMAT_ROWSLOT_HETERO:
        split_manifest["overlap_audit_path"] = str(phase2_dir / "overlap_audit.json")

    save_json(prep_dir / "owner_vocab.json", owner_vocab)
    save_json(prep_dir / "norm_stats.json", norm_stats)
    save_json(prep_dir / "per_owner_stats.json", per_owner_stats)
    save_json(prep_dir / "slot_stats.json", slot_stats)
    save_json(prep_dir / "split_manifest.json", split_manifest)
    save_json(prep_dir / "prep_metadata.json", prep_metadata)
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
        "graph_format": graph_format,
    }


def run_smoke(args: argparse.Namespace) -> Dict[str, object]:
    prep_dir = Path(args.prep_dir)
    train_dataset = GraphDiffusionDataset(prep_dir=prep_dir, split="train")
    if len(train_dataset) == 0:
        raise ValueError(f"prepared dataset at {prep_dir} has no train rows")

    item = train_dataset[0]
    if train_dataset.graph_format == GRAPH_FORMAT_ROWSLOTLAYER_TRIPARTITE:
        row_store = item["row"]
        slot_store = item["slot"]
        layer_store = item["layer"]
        active_mask = row_store.mask.to(torch.bool)
        active_values = row_store.x0[active_mask]
        summary = active_value_summary(row_store.x0, row_store.mask)
        return {
            "timestamp_iso": timestamp_iso(),
            "mode": "smoke",
            "prep_dir": str(prep_dir),
            "graph_format": train_dataset.graph_format,
            "train_len": len(train_dataset),
            "run_id": item.run_id,
            "row_x0_shape": list(row_store.x0.shape),
            "row_mask_shape": list(row_store.mask.shape),
            "slot_x_shape": list(slot_store.x.shape),
            "layer_x_shape": list(layer_store.x.shape),
            "row_local_edge_shape": list(item["row", "local", "row"].edge_index.shape),
            "row_slot_edge_shape": list(item["row", "overlaps", "slot"].edge_index.shape),
            "slot_struct_edge_shape": list(item["slot", "struct", "slot"].edge_index.shape),
            "slot_layer_edge_shape": list(item["slot", "belongs_to", "layer"].edge_index.shape),
            "layer_struct_edge_shape": list(item["layer", "forward", "layer"].edge_index.shape),
            "cond_shape": list(item.cond.shape),
            "row_feature_shape": list(row_store.row_features_static.shape),
            "slot_feature_shape": list(slot_store.x.shape),
            "layer_feature_shape": list(layer_store.x.shape),
            "active_value_mean": float(active_values.mean().item()) if active_values.numel() else 0.0,
            "active_value_std": float(active_values.std(unbiased=False).item()) if active_values.numel() else 0.0,
            "active_summary": summary,
            "normalization_mode": str(train_dataset.normalization_mode),
        }

    if train_dataset.graph_format == GRAPH_FORMAT_ROWSLOT_HETERO:
        row_store = item["row"]
        slot_store = item["slot"]
        active_mask = row_store.mask.to(torch.bool)
        active_values = row_store.x0[active_mask]
        summary = active_value_summary(row_store.x0, row_store.mask)
        return {
            "timestamp_iso": timestamp_iso(),
            "mode": "smoke",
            "prep_dir": str(prep_dir),
            "graph_format": train_dataset.graph_format,
            "train_len": len(train_dataset),
            "run_id": item.run_id,
            "row_x0_shape": list(row_store.x0.shape),
            "row_mask_shape": list(row_store.mask.shape),
            "slot_x_shape": list(slot_store.x.shape),
            "row_local_edge_shape": list(item["row", "local", "row"].edge_index.shape),
            "row_slot_edge_shape": list(item["row", "overlaps", "slot"].edge_index.shape),
            "slot_struct_edge_shape": list(item["slot", "struct", "slot"].edge_index.shape),
            "cond_shape": list(item.cond.shape),
            "row_feature_shape": list(row_store.row_features_static.shape),
            "slot_feature_shape": list(slot_store.x.shape),
            "active_value_mean": float(active_values.mean().item()) if active_values.numel() else 0.0,
            "active_value_std": float(active_values.std(unbiased=False).item()) if active_values.numel() else 0.0,
            "active_summary": summary,
            "normalization_mode": str(train_dataset.normalization_mode),
        }

    active_mask = item.mask.to(torch.bool)
    active_values = item.x0[active_mask]
    summary = active_value_summary(item.x0, item.mask)
    return {
        "timestamp_iso": timestamp_iso(),
        "mode": "smoke",
        "prep_dir": str(prep_dir),
        "graph_format": train_dataset.graph_format,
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


def json_dumps(payload: Dict[str, object]) -> str:
    return json.dumps(payload, indent=2, sort_keys=True)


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


if __name__ == "__main__":
    main()
