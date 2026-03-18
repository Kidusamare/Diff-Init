#!/usr/bin/env python3
"""Phase 2 v2 converter: CNN model zoo -> row-slot heterograph tensors for Phase 3 v4."""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, MutableMapping, Sequence, Tuple

import torch


MODULE_PATH = Path(__file__).resolve().parent / "phase2_graph_tensor_dataset.py"
SPEC = importlib.util.spec_from_file_location("phase2_graph_tensor_dataset", MODULE_PATH)
phase2_v1 = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
sys.modules.setdefault("phase2_graph_tensor_dataset", phase2_v1)
SPEC.loader.exec_module(phase2_v1)


SCHEMA_VERSION = "graph_tensor_v2_rowslot_hetero"
DEFAULT_OUTPUT_DIR = "artifacts/phase2_graph_tensors/cnn_v2"
SLOT_STRUCT_EDGE_TYPE_MAP = {
    "weight_bias_pair": 0,
    "forward_adjacent": 1,
}
ROW_FEATURE_NAMES: Tuple[str, ...] = (
    "active_frac",
    "padding_frac",
    "row_index_norm",
)
SLOT_FEATURE_NAMES: Tuple[str, ...] = (
    "slot_id",
    "is_active",
    "is_bias",
    "layer_index",
    "family_id",
    "fan_in_log1p",
    "fan_out_log1p",
    "numel_frac_of_capacity",
    "capacity_frac_of_global",
)
FAMILY_ID_MAP = {
    "conv": 0.0,
    "fc": 1.0,
}


def _infer_fan_in_out(shape: Sequence[int]) -> tuple[float, float]:
    dims = [int(v) for v in shape]
    if not dims:
        return 0.0, 0.0
    if len(dims) == 1:
        value = float(dims[0])
        return value, value
    if len(dims) == 2:
        return float(dims[1]), float(dims[0])
    receptive_field = 1
    for dim in dims[2:]:
        receptive_field *= int(dim)
    fan_in = float(dims[1] * receptive_field)
    fan_out = float(dims[0] * receptive_field)
    return fan_in, fan_out


def timestamp_iso() -> str:
    return phase2_v1.timestamp_iso()


def canonical_hash(payload: Mapping[str, object]) -> str:
    return phase2_v1.canonical_hash(payload)


def tensor_sha256(tensor: torch.Tensor) -> str:
    return phase2_v1.tensor_sha256(tensor)


def load_accepted_records(phase1_dir: Path, limit: int | None = None) -> List[Dict[str, object]]:
    return phase2_v1.load_accepted_records(phase1_dir=phase1_dir, limit=limit)


def list_missing_weight_files(records: Sequence[Mapping[str, object]], weights_dir: Path) -> List[str]:
    return phase2_v1.list_missing_weight_files(records=records, weights_dir=weights_dir)


def find_record_by_run_id(records: Sequence[Mapping[str, object]], run_id: str) -> Dict[str, object]:
    return phase2_v1.find_record_by_run_id(records=records, run_id=run_id)


def save_manifest(manifest: Mapping[str, object], path: Path) -> None:
    phase2_v1.save_manifest(manifest=manifest, path=path)


def load_manifest(path: Path) -> Dict[str, object]:
    manifest = phase2_v1.load_manifest(path)
    if str(manifest.get("schema_version")) != SCHEMA_VERSION:
        raise ValueError(f"manifest at {path} is not {SCHEMA_VERSION}")
    return manifest


def emit_progress(payload: Mapping[str, object]) -> None:
    print(json.dumps(dict(payload), sort_keys=True), flush=True)


def build_manifest(
    records: Sequence[Mapping[str, object]],
    phase1_dir: Path,
    rows: int,
    cols: int,
) -> Dict[str, object]:
    base_manifest = phase2_v1.build_manifest(records=records, phase1_dir=phase1_dir, rows=rows, cols=cols)
    manifest = copy.deepcopy(base_manifest)
    manifest["schema_version"] = SCHEMA_VERSION
    manifest["source_phase1_dir"] = str(phase1_dir)
    manifest["graph_contract"] = {
        "row_nodes": int(rows),
        "slot_nodes": len(phase2_v1.LOGICAL_TENSOR_ORDER),
        "row_edge_types": ["local"],
        "bipartite_edge_types": ["overlaps", "contains"],
        "slot_edge_types": list(SLOT_STRUCT_EDGE_TYPE_MAP.keys()),
    }
    manifest["slot_feature_names"] = list(SLOT_FEATURE_NAMES)
    manifest["row_feature_names"] = list(ROW_FEATURE_NAMES)
    manifest["slot_struct_edge_type_map"] = dict(SLOT_STRUCT_EDGE_TYPE_MAP)
    manifest["dtype_contract"] = {
        "layer1_fp32": "float32",
        "layer1_fp16": "float16_optional",
        "layer3": "uint8",
        "metadata_cond": "float32",
        "slot_mask": "uint8",
        "row_local_edge_index": "int64[2,E_local]",
        "row_slot_edge_index": "int64[2,E_bipartite]",
        "row_slot_edge_attr": "float32[E_bipartite,3]",
        "slot_struct_edge_index": "int64[2,E_slot]",
        "slot_struct_edge_type": "int16[E_slot]",
        "slot_features": "float32[10,F_slot]",
        "row_features_static": "float32[256,F_row]",
        "tensor_slices": "json",
    }
    manifest["packing_rule"] = "fixed slot capacities in canonical order; zero-fill unused cells"
    manifest["row_owner_policy"] = "legacy_debug_only; not required for v4"
    manifest["adjacency_rule"] = "heterograph payload replaces dense layer2"
    manifest["schema_hash"] = ""
    manifest["schema_hash"] = canonical_hash(manifest)
    return manifest


def run_scan(args: argparse.Namespace) -> Dict[str, object]:
    phase1_dir = Path(args.phase1_dir)
    output_dir = Path(args.output_dir)
    manifest_path = Path(args.manifest_path) if args.manifest_path else output_dir / "schema_manifest.json"

    records = load_accepted_records(phase1_dir=phase1_dir, limit=args.limit)
    missing = list_missing_weight_files(records, phase1_dir / "weights")
    if missing:
        raise FileNotFoundError(f"missing {len(missing)} weight files, first={missing[:5]}")

    manifest = build_manifest(records=records, phase1_dir=phase1_dir, rows=args.rows, cols=args.cols)
    save_manifest(manifest, manifest_path)
    summary = {
        "timestamp_iso": timestamp_iso(),
        "mode": "scan",
        "phase1_dir": str(phase1_dir),
        "manifest_path": str(manifest_path),
        "records_scanned": int(len(records)),
        "rows": int(manifest["rows"]),
        "cols": int(manifest["cols"]),
        "capacity": int(manifest["capacity"]),
        "max_total_params": int(manifest["max_total_params"]),
        "schema_hash": str(manifest["schema_hash"]),
        "schema_version": str(manifest["schema_version"]),
    }
    return summary


def _slot_span(slot_name: str, manifest: Mapping[str, object]) -> tuple[int, int]:
    start, end = manifest["logical_tensor_offsets"][slot_name]
    return int(start), int(end)


def _slot_capacity(slot_name: str, manifest: Mapping[str, object]) -> int:
    return int(manifest["logical_tensor_capacities"][slot_name])


def _slot_family(slot_name: str) -> float:
    return FAMILY_ID_MAP["fc"] if str(slot_name).startswith("fc") else FAMILY_ID_MAP["conv"]


def _slot_layer_index(slot_name: str) -> float:
    prefix = str(slot_name).split(".", 1)[0]
    if prefix.startswith("conv"):
        return float(int(prefix.replace("conv", "")))
    if prefix.startswith("fc"):
        return float(3 + int(prefix.replace("fc", "")))
    raise ValueError(f"unsupported slot prefix: {slot_name}")


def _slot_presence(record: Mapping[str, object]) -> List[str]:
    return phase2_v1.layer_presence(record)


def _build_slot_struct_graph(record: Mapping[str, object]) -> tuple[torch.Tensor, torch.Tensor]:
    present_layers = _slot_presence(record)
    edges: set[Tuple[int, int, int]] = set()

    for layer in present_layers:
        weight_slot, bias_slot = phase2_v1.LAYER_TO_SLOTS[layer]
        src = phase2_v1.SLOT_TO_OWNER[weight_slot]
        dst = phase2_v1.SLOT_TO_OWNER[bias_slot]
        edge_type = SLOT_STRUCT_EDGE_TYPE_MAP["weight_bias_pair"]
        edges.add((src, dst, edge_type))
        edges.add((dst, src, edge_type))

    for prev_layer, next_layer in zip(present_layers, present_layers[1:]):
        prev_slots = phase2_v1.LAYER_TO_SLOTS[prev_layer]
        next_slots = phase2_v1.LAYER_TO_SLOTS[next_layer]
        edge_type = SLOT_STRUCT_EDGE_TYPE_MAP["forward_adjacent"]
        for prev_slot in prev_slots:
            for next_slot in next_slots:
                src = phase2_v1.SLOT_TO_OWNER[prev_slot]
                dst = phase2_v1.SLOT_TO_OWNER[next_slot]
                edges.add((src, dst, edge_type))
                edges.add((dst, src, edge_type))

    sorted_edges = sorted(edges)
    if not sorted_edges:
        return torch.empty((2, 0), dtype=torch.long), torch.empty((0,), dtype=torch.int16)
    edge_index = torch.tensor([[src, dst] for src, dst, _ in sorted_edges], dtype=torch.long).t().contiguous()
    edge_type = torch.tensor([edge_type for _, _, edge_type in sorted_edges], dtype=torch.int16)
    return edge_index, edge_type


def _row_slot_overlap_details(
    sample: Mapping[str, object],
    manifest: Mapping[str, object],
) -> Dict[str, object]:
    layer3 = torch.as_tensor(sample["layer3"], dtype=torch.uint8)
    rows, cols = tuple(layer3.shape)
    flat_mask = layer3.contiguous().view(-1)

    edge_index: List[List[int]] = [[], []]
    edge_attr: List[List[float]] = []
    capacity_cells_per_row = torch.zeros((rows,), dtype=torch.long)
    active_cells_per_row = torch.zeros((rows,), dtype=torch.long)
    capacity_cells_per_slot = torch.zeros((len(phase2_v1.LOGICAL_TENSOR_ORDER),), dtype=torch.long)
    active_cells_per_slot = torch.zeros((len(phase2_v1.LOGICAL_TENSOR_ORDER),), dtype=torch.long)
    row_overlap_slots: List[List[int]] = [[] for _ in range(rows)]
    row_primary_slot = torch.zeros((rows,), dtype=torch.long)
    boundary_crossing_rows = 0

    for row_idx in range(rows):
        row_start = row_idx * cols
        row_end = row_start + cols
        row_active = int(layer3[row_idx].sum().item())
        best_slot = 0
        best_overlap = -1

        for slot_id, slot_name in enumerate(phase2_v1.LOGICAL_TENSOR_ORDER):
            slot_start, slot_end = _slot_span(slot_name, manifest)
            overlap_start = max(row_start, slot_start)
            overlap_end = min(row_end, slot_end)
            overlap_capacity = max(0, overlap_end - overlap_start)
            if overlap_capacity <= 0:
                continue

            overlap_active = int(flat_mask[overlap_start:overlap_end].sum().item())
            row_midpoint = float(row_start + (cols - 1) / 2.0)
            slot_capacity = max(1, slot_end - slot_start)
            midpoint_norm = (row_midpoint - float(slot_start)) / float(max(slot_capacity - 1, 1))
            midpoint_norm = max(0.0, min(1.0, midpoint_norm))

            edge_index[0].append(row_idx)
            edge_index[1].append(slot_id)
            edge_attr.append(
                [
                    float(overlap_capacity) / float(cols),
                    float(overlap_active) / float(max(row_active, 1)),
                    float(midpoint_norm),
                ]
            )

            capacity_cells_per_row[row_idx] += int(overlap_capacity)
            active_cells_per_row[row_idx] += int(overlap_active)
            capacity_cells_per_slot[slot_id] += int(overlap_capacity)
            active_cells_per_slot[slot_id] += int(overlap_active)
            row_overlap_slots[row_idx].append(slot_id)

            if overlap_capacity > best_overlap:
                best_overlap = overlap_capacity
                best_slot = slot_id

        row_primary_slot[row_idx] = int(best_slot)
        if len(row_overlap_slots[row_idx]) > 1:
            boundary_crossing_rows += 1

    if edge_attr:
        row_slot_edge_index = torch.tensor(edge_index, dtype=torch.long)
        row_slot_edge_attr = torch.tensor(edge_attr, dtype=torch.float32)
    else:
        row_slot_edge_index = torch.empty((2, 0), dtype=torch.long)
        row_slot_edge_attr = torch.empty((0, 3), dtype=torch.float32)

    return {
        "row_slot_edge_index": row_slot_edge_index,
        "row_slot_edge_attr": row_slot_edge_attr,
        "capacity_cells_per_row": capacity_cells_per_row,
        "active_cells_per_row": active_cells_per_row,
        "capacity_cells_per_slot": capacity_cells_per_slot,
        "active_cells_per_slot": active_cells_per_slot,
        "row_overlap_slots": row_overlap_slots,
        "row_primary_slot": row_primary_slot,
        "boundary_crossing_rows": int(boundary_crossing_rows),
    }


def _build_row_local_edge_index(row_primary_slot: torch.Tensor) -> torch.Tensor:
    rows = int(row_primary_slot.numel())
    edges: set[Tuple[int, int]] = set()
    for row_idx in range(rows - 1):
        if int(row_primary_slot[row_idx].item()) != int(row_primary_slot[row_idx + 1].item()):
            continue
        edges.add((row_idx, row_idx + 1))
        edges.add((row_idx + 1, row_idx))
    if not edges:
        return torch.empty((2, 0), dtype=torch.long)
    ordered = sorted(edges)
    return torch.tensor(ordered, dtype=torch.long).t().contiguous()


def _build_slot_features(
    sample: Mapping[str, object],
    manifest: Mapping[str, object],
) -> tuple[torch.Tensor, torch.Tensor]:
    total_capacity = float(max(int(manifest["capacity"]), 1))
    slot_features = torch.zeros((len(phase2_v1.LOGICAL_TENSOR_ORDER), len(SLOT_FEATURE_NAMES)), dtype=torch.float32)
    slot_mask = torch.zeros((len(phase2_v1.LOGICAL_TENSOR_ORDER),), dtype=torch.uint8)

    for slot_id, slot_name in enumerate(phase2_v1.LOGICAL_TENSOR_ORDER):
        slot_slice = sample["tensor_slices"][slot_name]
        slot_numel = int(slot_slice["numel"])
        slot_capacity = max(1, int(slot_slice["capacity_numel"]))
        fan_in, fan_out = _infer_fan_in_out(slot_slice["shape"])
        is_active = 1.0 if bool(slot_slice["active"]) else 0.0
        slot_mask[slot_id] = int(is_active)
        slot_features[slot_id] = torch.tensor(
            [
                float(slot_id),
                is_active,
                1.0 if str(slot_name).endswith(".bias") else 0.0,
                _slot_layer_index(slot_name),
                _slot_family(slot_name),
                float(math.log1p(max(fan_in, 0.0))),
                float(math.log1p(max(fan_out, 0.0))),
                float(slot_numel) / float(slot_capacity),
                float(slot_capacity) / total_capacity,
            ],
            dtype=torch.float32,
        )

    return slot_features, slot_mask


def _build_row_features(sample: Mapping[str, object]) -> torch.Tensor:
    layer3 = torch.as_tensor(sample["layer3"], dtype=torch.float32)
    rows = int(layer3.shape[0])
    cols = int(layer3.shape[1])
    row_features = torch.zeros((rows, len(ROW_FEATURE_NAMES)), dtype=torch.float32)

    for row_idx in range(rows):
        active_frac = float(layer3[row_idx].mean().item())
        padding_frac = 1.0 - active_frac
        row_index_norm = float(row_idx) / float(max(rows - 1, 1))
        row_features[row_idx] = torch.tensor(
            [active_frac, padding_frac, row_index_norm],
            dtype=torch.float32,
        )

    return row_features


def _compute_overlap_audit(
    sample: Mapping[str, object],
    manifest: Mapping[str, object],
    original_state_dict: Mapping[str, torch.Tensor] | None = None,
) -> Dict[str, object]:
    layer3 = torch.as_tensor(sample["layer3"], dtype=torch.uint8)
    details = _row_slot_overlap_details(sample=sample, manifest=manifest)
    rows, cols = tuple(layer3.shape)

    hard_failures: List[str] = []

    total_slot_capacity = sum(int(manifest["logical_tensor_capacities"][slot]) for slot in phase2_v1.LOGICAL_TENSOR_ORDER)

    row_active = layer3.sum(dim=1).to(torch.long)
    padding_cells = cols - details["capacity_cells_per_row"]
    if not torch.equal(details["capacity_cells_per_row"] + padding_cells, torch.full((rows,), cols, dtype=torch.long)):
        hard_failures.append("row_capacity_plus_padding_mismatch")
    if not torch.equal(details["active_cells_per_row"], row_active):
        hard_failures.append("row_active_overlap_mismatch")

    for slot_id, slot_name in enumerate(phase2_v1.LOGICAL_TENSOR_ORDER):
        slot_capacity = _slot_capacity(slot_name, manifest)
        slot_numel = int(sample["tensor_slices"][slot_name]["numel"])
        if int(details["capacity_cells_per_slot"][slot_id].item()) != slot_capacity:
            hard_failures.append(f"slot_capacity_overlap_mismatch:{slot_name}")
        if int(details["active_cells_per_slot"][slot_id].item()) != slot_numel:
            hard_failures.append(f"slot_active_overlap_mismatch:{slot_name}")

    row_overlap_counts = [len(slots) for slots in details["row_overlap_slots"]]
    if any(count > 4 for count in row_overlap_counts):
        hard_failures.append("row_overlaps_more_than_four_slots")

    if original_state_dict is not None:
        try:
            decoded = phase2_v1.decode_layer1_to_state_dict(sample=sample, manifest=manifest, layer1_key="layer1_fp32")
            phase2_v1.assert_state_dict_equal(expected=original_state_dict, actual=decoded)
        except AssertionError:
            hard_failures.append("decode_roundtrip_mismatch")

    boundary_crossing_rows = sum(1 for count in row_overlap_counts if count > 1)
    active_row_indices = [idx for idx in range(rows) if int(row_active[idx].item()) > 0]
    low_dominance_rows = 0
    for row_idx in active_row_indices:
        edge_mask = details["row_slot_edge_index"][0] == row_idx
        if not bool(edge_mask.any().item()):
            continue
        max_overlap = float(details["row_slot_edge_attr"][edge_mask][:, 0].max().item())
        if max_overlap < 0.8:
            low_dominance_rows += 1

    warning_metrics = {
        "active_rows_with_max_capacity_overlap_lt_0p8_frac": float(low_dominance_rows) / float(max(len(active_row_indices), 1)),
        "boundary_crossing_rows": int(boundary_crossing_rows),
        "boundary_crossing_rows_frac": float(boundary_crossing_rows) / float(rows),
        "row_overlap_count_max": int(max(row_overlap_counts) if row_overlap_counts else 0),
        "slot_struct_edge_density": float(sample["slot_struct_edge_index"].shape[1]) / float(max(len(phase2_v1.LOGICAL_TENSOR_ORDER) ** 2, 1)),
        "total_slot_capacity": int(total_slot_capacity),
    }

    return {
        "run_id": str(sample["run_id"]),
        "hard_failures": hard_failures,
        "warning_metrics": warning_metrics,
        "boundary_crossing_rows": int(boundary_crossing_rows),
        "row_overlap_count_max": int(max(row_overlap_counts) if row_overlap_counts else 0),
    }


def encode_to_rowslot_hetero(
    record: Mapping[str, object],
    state_dict: Mapping[str, torch.Tensor],
    manifest: Mapping[str, object],
    include_fp16: bool = True,
) -> Dict[str, object]:
    sample = phase2_v1.encode_to_three_layers(
        record=record,
        state_dict=state_dict,
        manifest=manifest,
        include_fp16=include_fp16,
    )

    details = _row_slot_overlap_details(sample=sample, manifest=manifest)
    row_local_edge_index = _build_row_local_edge_index(details["row_primary_slot"])
    slot_struct_edge_index, slot_struct_edge_type = _build_slot_struct_graph(record=record)
    slot_features, slot_mask = _build_slot_features(sample=sample, manifest=manifest)
    row_features_static = _build_row_features(sample=sample)

    sample["slot_mask"] = slot_mask
    sample["row_local_edge_index"] = row_local_edge_index
    sample["row_slot_edge_index"] = details["row_slot_edge_index"]
    sample["row_slot_edge_attr"] = details["row_slot_edge_attr"]
    sample["slot_struct_edge_index"] = slot_struct_edge_index
    sample["slot_struct_edge_type"] = slot_struct_edge_type
    sample["slot_features"] = slot_features
    sample["row_features_static"] = row_features_static
    sample["graph_payload_version"] = "rowslot_hetero_v1"
    sample["schema_version"] = SCHEMA_VERSION
    sample["schema_hash"] = str(manifest["schema_hash"])
    sample["row_primary_slot_id"] = details["row_primary_slot"].to(torch.long)
    sample["overlap_warning_metrics"] = _compute_overlap_audit(sample=sample, manifest=manifest)["warning_metrics"]

    # Dense adjacency is intentionally removed in v2; row_owner remains as a lightweight debug signal.
    sample.pop("layer2", None)
    return sample


def _audit_records(
    records: Sequence[Mapping[str, object]],
    phase1_dir: Path,
    manifest: Mapping[str, object],
    progress_every: int = 0,
) -> Dict[str, object]:
    weights_dir = phase1_dir / "weights"
    per_run: List[Dict[str, object]] = []
    hard_failures: List[str] = []
    active_rows_lt_0p8: List[float] = []
    boundary_crossing_counts: List[int] = []
    slot_struct_edge_densities: List[float] = []

    for index, record in enumerate(records, start=1):
        state = torch.load(weights_dir / f"{record['run_id']}.pt", map_location="cpu", weights_only=True)
        sample = encode_to_rowslot_hetero(record=record, state_dict=state, manifest=manifest, include_fp16=False)
        audit = _compute_overlap_audit(sample=sample, manifest=manifest, original_state_dict=state)
        per_run.append(audit)
        hard_failures.extend([f"{record['run_id']}:{failure}" for failure in audit["hard_failures"]])
        active_rows_lt_0p8.append(float(audit["warning_metrics"]["active_rows_with_max_capacity_overlap_lt_0p8_frac"]))
        boundary_crossing_counts.append(int(audit["boundary_crossing_rows"]))
        slot_struct_edge_densities.append(float(audit["warning_metrics"]["slot_struct_edge_density"]))
        if progress_every > 0 and (index % progress_every == 0 or index == len(records)):
            emit_progress(
                {
                    "timestamp_iso": timestamp_iso(),
                    "mode": "overlap-audit-progress",
                    "completed_records": int(index),
                    "total_records": int(len(records)),
                    "run_id": str(record["run_id"]),
                    "hard_failure_count_so_far": int(len(hard_failures)),
                }
            )

    return {
        "timestamp_iso": timestamp_iso(),
        "records_audited": int(len(records)),
        "passed_hard_failures": len(hard_failures) == 0,
        "hard_failures": hard_failures,
        "warning_metrics": {
            "active_rows_with_max_capacity_overlap_lt_0p8_frac_mean": float(sum(active_rows_lt_0p8) / max(len(active_rows_lt_0p8), 1)),
            "boundary_crossing_rows_mean": float(sum(boundary_crossing_counts) / max(len(boundary_crossing_counts), 1)),
            "boundary_crossing_rows_max": int(max(boundary_crossing_counts) if boundary_crossing_counts else 0),
            "slot_struct_edge_density_mean": float(sum(slot_struct_edge_densities) / max(len(slot_struct_edge_densities), 1)),
            "slot_struct_edge_density_min": float(min(slot_struct_edge_densities) if slot_struct_edge_densities else 0.0),
            "slot_struct_edge_density_max": float(max(slot_struct_edge_densities) if slot_struct_edge_densities else 0.0),
        },
        "sample_audits": per_run[: min(10, len(per_run))],
    }


def run_overlap_audit(args: argparse.Namespace) -> Dict[str, object]:
    phase1_dir = Path(args.phase1_dir)
    output_dir = Path(args.output_dir)
    manifest_path = Path(args.manifest_path) if args.manifest_path else output_dir / "schema_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest not found: {manifest_path}. run scan first")

    manifest = load_manifest(manifest_path)
    records = load_accepted_records(phase1_dir=phase1_dir, limit=args.limit)
    audit = _audit_records(
        records=records,
        phase1_dir=phase1_dir,
        manifest=manifest,
        progress_every=max(0, int(getattr(args, "progress_every", 0))),
    )
    audit["mode"] = "overlap-audit"
    audit["phase1_dir"] = str(phase1_dir)
    audit["manifest_path"] = str(manifest_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "overlap_audit.json").open("w", encoding="utf-8") as fh:
        json.dump(audit, fh, indent=2, sort_keys=True)
    if not audit["passed_hard_failures"]:
        raise AssertionError(f"overlap audit hard failures found: {audit['hard_failures'][:5]}")
    return audit


def sample_integrity_summary(sample: Mapping[str, object]) -> Dict[str, object]:
    layer1_fp32 = torch.as_tensor(sample["layer1_fp32"], dtype=torch.float32)
    layer3 = torch.as_tensor(sample["layer3"], dtype=torch.uint8)
    return {
        "run_id": str(sample["run_id"]),
        "schema_version": str(sample["schema_version"]),
        "schema_hash": str(sample["schema_hash"]),
        "layer1_fp32_sha256": tensor_sha256(layer1_fp32),
        "layer3_sha256": tensor_sha256(layer3),
        "active_cells": int(layer3.sum().item()),
        "total_cells": int(layer3.numel()),
    }


def run_build(args: argparse.Namespace) -> Dict[str, object]:
    phase1_dir = Path(args.phase1_dir)
    output_dir = Path(args.output_dir)
    manifest_path = Path(args.manifest_path) if args.manifest_path else output_dir / "schema_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest not found: {manifest_path}. run scan first")

    manifest = load_manifest(manifest_path)
    records = load_accepted_records(phase1_dir=phase1_dir, limit=args.limit)
    missing = list_missing_weight_files(records, phase1_dir / "weights")
    if missing:
        raise FileNotFoundError(f"missing {len(missing)} weight files, first={missing[:5]}")

    audit = _audit_records(
        records=records,
        phase1_dir=phase1_dir,
        manifest=manifest,
        progress_every=max(0, int(getattr(args, "progress_every", 0))),
    )
    audit["mode"] = "overlap-audit"
    audit["phase1_dir"] = str(phase1_dir)
    audit["manifest_path"] = str(manifest_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "overlap_audit.json").open("w", encoding="utf-8") as fh:
        json.dump(audit, fh, indent=2, sort_keys=True)
    if not audit["passed_hard_failures"]:
        raise AssertionError(f"overlap audit hard failures found: {audit['hard_failures'][:5]}")

    samples_dir = output_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    index_path = output_dir / "index.jsonl"
    built = 0
    skipped = 0

    progress_every = max(0, int(getattr(args, "progress_every", 0)))

    with index_path.open("w", encoding="utf-8") as index_fh:
        for record in records:
            run_id = str(record["run_id"])
            sample_path = samples_dir / f"{run_id}.pt"
            if sample_path.exists() and not args.overwrite:
                skipped += 1
                continue

            state = torch.load(phase1_dir / "weights" / f"{run_id}.pt", map_location="cpu", weights_only=True)
            sample = encode_to_rowslot_hetero(
                record=record,
                state_dict=state,
                manifest=manifest,
                include_fp16=args.include_fp16,
            )
            torch.save(sample, sample_path)

            integrity = sample_integrity_summary(sample)
            index_row = {
                "run_id": run_id,
                "sample_path": str(sample_path),
                "schema_version": str(manifest["schema_version"]),
                "schema_hash": str(manifest["schema_hash"]),
                "arch_hash": str(record.get("arch_hash", "")),
                "source_state_sha256": str(sample["source_state_sha256"]),
                "layer1_fp32_sha256": integrity["layer1_fp32_sha256"],
                "layer3_sha256": integrity["layer3_sha256"],
                "active_cells": integrity["active_cells"],
                "total_cells": integrity["total_cells"],
            }
            index_fh.write(json.dumps(index_row, sort_keys=True) + "\n")
            built += 1
            if progress_every > 0 and (built % progress_every == 0 or built == len(records)):
                emit_progress(
                    {
                        "timestamp_iso": timestamp_iso(),
                        "mode": "build-progress",
                        "completed_records": int(built),
                        "total_records": int(len(records)),
                        "run_id": run_id,
                        "samples_skipped_existing": int(skipped),
                    }
                )

    summary = {
        "timestamp_iso": timestamp_iso(),
        "mode": "build",
        "phase1_dir": str(phase1_dir),
        "output_dir": str(output_dir),
        "manifest_path": str(manifest_path),
        "records_targeted": int(len(records)),
        "samples_built": int(built),
        "samples_skipped_existing": int(skipped),
        "index_path": str(index_path),
        "overlap_audit_path": str(output_dir / "overlap_audit.json"),
    }

    with (output_dir / "build_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, sort_keys=True)

    return summary


def run_smoke(args: argparse.Namespace) -> Dict[str, object]:
    phase1_dir = Path(args.phase1_dir)
    output_dir = Path(args.output_dir)
    manifest_path = Path(args.manifest_path) if args.manifest_path else output_dir / "schema_manifest.json"
    manifest = load_manifest(manifest_path)
    records = load_accepted_records(phase1_dir=phase1_dir, limit=None)
    record = find_record_by_run_id(records, args.run_id) if args.run_id else dict(records[0])
    state = torch.load(phase1_dir / "weights" / f"{record['run_id']}.pt", map_location="cpu", weights_only=True)

    sample = encode_to_rowslot_hetero(record=record, state_dict=state, manifest=manifest, include_fp16=True)
    audit = _compute_overlap_audit(sample=sample, manifest=manifest, original_state_dict=state)
    if audit["hard_failures"]:
        raise AssertionError(f"smoke overlap hard failures: {audit['hard_failures']}")

    decoded = phase2_v1.decode_layer1_to_state_dict(sample=sample, manifest=manifest, layer1_key="layer1_fp32")
    phase2_v1.assert_state_dict_equal(expected=state, actual=decoded)

    rebuilt_model = phase2_v1.rebuild_model_from_sample(sample=sample, manifest=manifest, layer1_key="layer1_fp32")
    source_model = phase2_v1.build_model_from_record(record)
    source_model.load_state_dict(state, strict=True)

    with torch.no_grad():
        x = torch.randn(4, 1, 28, 28)
        y_src = source_model(x)
        y_reb = rebuilt_model(x)

    if not torch.equal(y_src, y_reb):
        max_diff = float((y_src - y_reb).abs().max().item())
        raise AssertionError(f"forward parity failed, max_abs_diff={max_diff}")

    smoke_dir = output_dir / "smoke"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    sample_out = smoke_dir / f"sample_{record['run_id']}.pt"
    torch.save(sample, sample_out)

    summary = {
        "timestamp_iso": timestamp_iso(),
        "mode": "smoke",
        "run_id": str(record["run_id"]),
        "manifest_path": str(manifest_path),
        "sample_path": str(sample_out),
        "state_roundtrip_exact": True,
        "forward_parity_exact": True,
        "row_local_edge_shape": list(sample["row_local_edge_index"].shape),
        "row_slot_edge_shape": list(sample["row_slot_edge_index"].shape),
        "slot_struct_edge_shape": list(sample["slot_struct_edge_index"].shape),
        "slot_features_shape": list(sample["slot_features"].shape),
        "row_features_shape": list(sample["row_features_static"].shape),
        "overlap_hard_failures": audit["hard_failures"],
    }

    with (smoke_dir / "smoke_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, sort_keys=True)
    return summary


def run_decode_check(args: argparse.Namespace) -> Dict[str, object]:
    sample_path = Path(args.sample_path)
    output_dir = Path(args.output_dir)
    manifest_path = Path(args.manifest_path) if args.manifest_path else output_dir / "schema_manifest.json"
    manifest = load_manifest(manifest_path)
    sample = torch.load(sample_path, map_location="cpu", weights_only=False)
    model = phase2_v1.rebuild_model_from_sample(sample=sample, manifest=manifest, layer1_key="layer1_fp32")

    with torch.no_grad():
        out = model(torch.randn(2, 1, 28, 28))

    summary = {
        "timestamp_iso": timestamp_iso(),
        "mode": "decode-check",
        "sample_path": str(sample_path),
        "manifest_path": str(manifest_path),
        "run_id": str(sample.get("run_id", "unknown")),
        "output_shape": list(out.shape),
        "status": "ok",
    }
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Phase 2 v2 row-slot heterograph converter")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    scan = subparsers.add_parser("scan")
    scan.add_argument("--phase1-dir", default=phase2_v1.DEFAULT_PHASE1_DIR)
    scan.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    scan.add_argument("--manifest-path", default=None)
    scan.add_argument("--limit", type=int, default=None)
    scan.add_argument("--rows", type=int, default=phase2_v1.DEFAULT_ROWS)
    scan.add_argument("--cols", type=int, default=phase2_v1.DEFAULT_COLS)

    audit = subparsers.add_parser("overlap-audit")
    audit.add_argument("--phase1-dir", default=phase2_v1.DEFAULT_PHASE1_DIR)
    audit.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    audit.add_argument("--manifest-path", default=None)
    audit.add_argument("--limit", type=int, default=None)
    audit.add_argument("--progress-every", type=int, default=100)

    build = subparsers.add_parser("build")
    build.add_argument("--phase1-dir", default=phase2_v1.DEFAULT_PHASE1_DIR)
    build.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    build.add_argument("--manifest-path", default=None)
    build.add_argument("--limit", type=int, default=None)
    build.add_argument("--include-fp16", action="store_true", default=True)
    build.add_argument("--overwrite", action="store_true")
    build.add_argument("--progress-every", type=int, default=100)

    smoke = subparsers.add_parser("smoke")
    smoke.add_argument("--phase1-dir", default=phase2_v1.DEFAULT_PHASE1_DIR)
    smoke.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    smoke.add_argument("--manifest-path", default=None)
    smoke.add_argument("--run-id", default=None)

    decode = subparsers.add_parser("decode-check")
    decode.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    decode.add_argument("--manifest-path", default=None)
    decode.add_argument("--sample-path", required=True)
    return parser


def main(argv: List[str] | None = None) -> Dict[str, object]:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.mode == "scan":
        summary = run_scan(args)
    elif args.mode == "overlap-audit":
        summary = run_overlap_audit(args)
    elif args.mode == "build":
        summary = run_build(args)
    elif args.mode == "smoke":
        summary = run_smoke(args)
    elif args.mode == "decode-check":
        summary = run_decode_check(args)
    else:
        raise ValueError(f"unsupported mode: {args.mode}")
    print(json.dumps(summary, sort_keys=True))
    return summary


if __name__ == "__main__":
    main()
