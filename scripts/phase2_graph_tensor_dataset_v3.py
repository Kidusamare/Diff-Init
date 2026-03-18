#!/usr/bin/env python3
"""Phase 2 v3 converter: CNN model zoo -> row-slot-layer tripartite tensors for Phase 3 v5."""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Mapping, MutableMapping, Sequence, Tuple

import torch


MODULE_PATH = Path(__file__).resolve().parent / "phase2_graph_tensor_dataset_v2.py"
SPEC = importlib.util.spec_from_file_location("phase2_graph_tensor_dataset_v2", MODULE_PATH)
phase2_v2 = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
sys.modules.setdefault("phase2_graph_tensor_dataset_v2", phase2_v2)
SPEC.loader.exec_module(phase2_v2)

phase2_v1 = phase2_v2.phase2_v1


SCHEMA_VERSION = "graph_tensor_v3_rowslotlayer_tripartite"
DEFAULT_OUTPUT_DIR = "artifacts/phase2_graph_tensors/cnn_v3"
LAYER_ORDER: Tuple[str, ...] = ("conv0", "conv1", "conv2", "fc0", "fc1")
LAYER_ID_MAP: Dict[str, int] = {name: idx for idx, name in enumerate(LAYER_ORDER)}
SLOT_LAYER_EDGE_TYPE_MAP = {
    "weight_member": 0,
    "bias_member": 1,
}
LAYER_STRUCT_EDGE_TYPE_MAP = {
    "forward_adjacent": 0,
}
LAYER_FEATURE_NAMES: Tuple[str, ...] = (
    "layer_id",
    "is_active",
    "family_id",
    "depth_index_norm",
    "in_width_log1p",
    "out_width_log1p",
    "kernel_size_norm",
    "has_pool_after",
    "is_classifier_output",
)
MAX_KERNEL_SIZE = 5.0
FAMILY_ID_MAP = {
    "conv": 0.0,
    "fc": 1.0,
}


def timestamp_iso() -> str:
    return phase2_v2.timestamp_iso()


def canonical_hash(payload: Mapping[str, object]) -> str:
    return phase2_v2.canonical_hash(payload)


def tensor_sha256(tensor: torch.Tensor) -> str:
    return phase2_v2.tensor_sha256(tensor)


def load_accepted_records(phase1_dir: Path, limit: int | None = None) -> List[Dict[str, object]]:
    return phase2_v2.load_accepted_records(phase1_dir=phase1_dir, limit=limit)


def list_missing_weight_files(records: Sequence[Mapping[str, object]], weights_dir: Path) -> List[str]:
    return phase2_v2.list_missing_weight_files(records=records, weights_dir=weights_dir)


def find_record_by_run_id(records: Sequence[Mapping[str, object]], run_id: str) -> Dict[str, object]:
    return phase2_v2.find_record_by_run_id(records=records, run_id=run_id)


def save_manifest(manifest: Mapping[str, object], path: Path) -> None:
    phase2_v1.save_manifest(manifest=manifest, path=path)


def load_manifest(path: Path) -> Dict[str, object]:
    manifest = phase2_v1.load_manifest(path)
    if str(manifest.get("schema_version")) != SCHEMA_VERSION:
        raise ValueError(f"manifest at {path} is not {SCHEMA_VERSION}")
    return manifest


def emit_progress(payload: Mapping[str, object]) -> None:
    print(json.dumps(dict(payload), sort_keys=True), flush=True)


def _layer_family(layer_name: str) -> float:
    return FAMILY_ID_MAP["fc"] if str(layer_name).startswith("fc") else FAMILY_ID_MAP["conv"]


def _layer_depth_norm(layer_name: str) -> float:
    return float(LAYER_ID_MAP[str(layer_name)]) / float(max(len(LAYER_ORDER) - 1, 1))


def _layer_is_active(layer_name: str, record: Mapping[str, object]) -> bool:
    return str(layer_name) in set(phase2_v1.layer_presence(record))


def _slot_membership_edge_type(slot_name: str) -> int:
    if str(slot_name).endswith(".bias"):
        return SLOT_LAYER_EDGE_TYPE_MAP["bias_member"]
    return SLOT_LAYER_EDGE_TYPE_MAP["weight_member"]


def _weight_shape_for_layer(layer_name: str, sample: Mapping[str, object]) -> List[int]:
    weight_slot = phase2_v1.LAYER_TO_SLOTS[str(layer_name)][0]
    return [int(v) for v in sample["tensor_slices"][weight_slot].get("shape", [])]


def _build_layer_features(
    record: Mapping[str, object],
    sample: Mapping[str, object],
) -> tuple[torch.Tensor, torch.Tensor]:
    features = torch.zeros((len(LAYER_ORDER), len(LAYER_FEATURE_NAMES)), dtype=torch.float32)
    layer_mask = torch.zeros((len(LAYER_ORDER),), dtype=torch.uint8)
    pooling = [int(v) for v in record["pooling_pattern"]]

    for layer_id, layer_name in enumerate(LAYER_ORDER):
        is_active = 1.0 if _layer_is_active(layer_name, record) else 0.0
        layer_mask[layer_id] = int(is_active)
        family_id = _layer_family(layer_name)
        depth_norm = _layer_depth_norm(layer_name)
        in_width = 0.0
        out_width = 0.0
        kernel_norm = 0.0
        has_pool_after = 0.0
        is_classifier_output = 1.0 if layer_name == "fc1" else 0.0

        weight_shape = _weight_shape_for_layer(layer_name, sample) if is_active > 0.0 else []
        if layer_name.startswith("conv") and len(weight_shape) == 4:
            out_width = float(weight_shape[0])
            in_width = float(weight_shape[1])
            kernel_norm = float(weight_shape[2]) / MAX_KERNEL_SIZE
            conv_index = int(layer_name.replace("conv", ""))
            has_pool_after = float(pooling[conv_index]) if conv_index < len(pooling) else 0.0
        elif layer_name.startswith("fc") and len(weight_shape) == 2:
            out_width = float(weight_shape[0])
            in_width = float(weight_shape[1])

        features[layer_id] = torch.tensor(
            [
                float(layer_id),
                is_active,
                family_id,
                depth_norm,
                float(math.log1p(max(in_width, 0.0))),
                float(math.log1p(max(out_width, 0.0))),
                kernel_norm,
                has_pool_after,
                is_classifier_output,
            ],
            dtype=torch.float32,
        )

    return features, layer_mask


def _build_slot_layer_graph(record: Mapping[str, object]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    present_layers = set(phase2_v1.layer_presence(record))
    slot_edges: List[Tuple[int, int, int]] = []
    layer_edges: List[Tuple[int, int, int]] = []

    for layer_name in LAYER_ORDER:
        if layer_name not in present_layers:
            continue
        layer_id = LAYER_ID_MAP[layer_name]
        weight_slot, bias_slot = phase2_v1.LAYER_TO_SLOTS[layer_name]
        for slot_name in (weight_slot, bias_slot):
            slot_id = phase2_v1.SLOT_TO_OWNER[slot_name]
            slot_edges.append((slot_id, layer_id, _slot_membership_edge_type(slot_name)))

    active_layer_ids = [LAYER_ID_MAP[layer] for layer in LAYER_ORDER if layer in present_layers]
    for src, dst in zip(active_layer_ids, active_layer_ids[1:]):
        layer_edges.append((src, dst, LAYER_STRUCT_EDGE_TYPE_MAP["forward_adjacent"]))

    if slot_edges:
        slot_layer_edge_index = torch.tensor([[src, dst] for src, dst, _ in slot_edges], dtype=torch.long).t().contiguous()
        slot_layer_edge_type = torch.tensor([edge_type for _, _, edge_type in slot_edges], dtype=torch.int16)
    else:
        slot_layer_edge_index = torch.empty((2, 0), dtype=torch.long)
        slot_layer_edge_type = torch.empty((0,), dtype=torch.int16)

    if layer_edges:
        layer_struct_edge_index = torch.tensor([[src, dst] for src, dst, _ in layer_edges], dtype=torch.long).t().contiguous()
        layer_struct_edge_type = torch.tensor([edge_type for _, _, edge_type in layer_edges], dtype=torch.int16)
    else:
        layer_struct_edge_index = torch.empty((2, 0), dtype=torch.long)
        layer_struct_edge_type = torch.empty((0,), dtype=torch.int16)

    return slot_layer_edge_index, slot_layer_edge_type, layer_struct_edge_index, layer_struct_edge_type


def _compute_tripartite_audit(
    record: Mapping[str, object],
    sample: Mapping[str, object],
    manifest: Mapping[str, object],
    original_state_dict: Mapping[str, torch.Tensor] | None = None,
) -> Dict[str, object]:
    base_audit = phase2_v2._compute_overlap_audit(sample=sample, manifest=manifest, original_state_dict=original_state_dict)
    hard_failures = list(base_audit["hard_failures"])
    warning_metrics = dict(base_audit["warning_metrics"])

    slot_mask = torch.as_tensor(sample["slot_mask"], dtype=torch.uint8)
    layer_mask = torch.as_tensor(sample["layer_mask"], dtype=torch.uint8)
    slot_features = torch.as_tensor(sample["slot_features"], dtype=torch.float32)
    layer_features = torch.as_tensor(sample["layer_features"], dtype=torch.float32)
    slot_layer_edge_index = torch.as_tensor(sample["slot_layer_edge_index"], dtype=torch.long)
    slot_layer_edge_type = torch.as_tensor(sample["slot_layer_edge_type"], dtype=torch.long)
    layer_struct_edge_index = torch.as_tensor(sample["layer_struct_edge_index"], dtype=torch.long)

    active_layer_ids = {idx for idx, value in enumerate(layer_mask.tolist()) if int(value) == 1}
    active_slot_ids = {idx for idx, value in enumerate(slot_mask.tolist()) if int(value) == 1}

    for slot_id in active_slot_ids:
        edge_mask = slot_layer_edge_index[0] == int(slot_id)
        if int(edge_mask.sum().item()) != 1:
            hard_failures.append(f"active_slot_membership_count_mismatch:{slot_id}")
            continue
        layer_id = int(slot_layer_edge_index[1][edge_mask][0].item())
        if layer_id not in active_layer_ids:
            hard_failures.append(f"active_slot_points_to_inactive_layer:{slot_id}->{layer_id}")

    for slot_id in range(int(slot_mask.numel())):
        if slot_id in active_slot_ids:
            continue
        edge_mask = slot_layer_edge_index[0] == int(slot_id)
        if bool(edge_mask.any().item()):
            hard_failures.append(f"inactive_slot_has_membership_edge:{slot_id}")

    for edge_idx in range(int(slot_layer_edge_index.shape[1])):
        slot_id = int(slot_layer_edge_index[0, edge_idx].item())
        observed_type = int(slot_layer_edge_type[edge_idx].item())
        is_bias = bool(round(float(slot_features[slot_id, 2].item())))
        expected_type = SLOT_LAYER_EDGE_TYPE_MAP["bias_member"] if is_bias else SLOT_LAYER_EDGE_TYPE_MAP["weight_member"]
        if observed_type != expected_type:
            hard_failures.append(f"slot_layer_edge_type_mismatch:{slot_id}")

    expected_features, expected_layer_mask = _build_layer_features(record=record, sample=sample)
    if not torch.equal(layer_mask.cpu(), expected_layer_mask):
        hard_failures.append("layer_mask_mismatch")
    if not torch.allclose(layer_features.cpu(), expected_features, atol=1e-6, rtol=0.0):
        hard_failures.append("layer_features_mismatch")

    expected_forward_edges = [
        (src, dst)
        for src, dst in zip(sorted(active_layer_ids), sorted(active_layer_ids)[1:])
    ]
    observed_forward_edges = [(int(src), int(dst)) for src, dst in layer_struct_edge_index.t().tolist()]
    if observed_forward_edges != expected_forward_edges:
        hard_failures.append("layer_struct_edge_order_mismatch")

    warning_metrics.update(
        {
            "slot_layer_edge_density": float(slot_layer_edge_index.shape[1]) / float(max(slot_mask.numel() * layer_mask.numel(), 1)),
            "layer_struct_edge_density": float(layer_struct_edge_index.shape[1]) / float(max(layer_mask.numel() * layer_mask.numel(), 1)),
            "active_layer_count": int(layer_mask.sum().item()),
        }
    )

    return {
        "run_id": str(sample["run_id"]),
        "hard_failures": hard_failures,
        "warning_metrics": warning_metrics,
        "boundary_crossing_rows": int(base_audit["boundary_crossing_rows"]),
        "row_overlap_count_max": int(base_audit["row_overlap_count_max"]),
    }


def build_manifest(
    records: Sequence[Mapping[str, object]],
    phase1_dir: Path,
    rows: int,
    cols: int,
) -> Dict[str, object]:
    base_manifest = phase2_v2.build_manifest(records=records, phase1_dir=phase1_dir, rows=rows, cols=cols)
    manifest = copy.deepcopy(base_manifest)
    manifest["schema_version"] = SCHEMA_VERSION
    manifest["source_phase1_dir"] = str(phase1_dir)
    manifest["graph_contract"] = {
        "row_nodes": int(rows),
        "slot_nodes": len(phase2_v1.LOGICAL_TENSOR_ORDER),
        "layer_nodes": len(LAYER_ORDER),
        "row_edge_types": ["local"],
        "bipartite_edge_types": ["overlaps", "contains", "belongs_to", "has_slot"],
        "slot_edge_types": list(phase2_v2.SLOT_STRUCT_EDGE_TYPE_MAP.keys()),
        "layer_edge_types": list(LAYER_STRUCT_EDGE_TYPE_MAP.keys()),
    }
    manifest["slot_feature_names"] = list(phase2_v2.SLOT_FEATURE_NAMES)
    manifest["row_feature_names"] = list(phase2_v2.ROW_FEATURE_NAMES)
    manifest["layer_feature_names"] = list(LAYER_FEATURE_NAMES)
    manifest["slot_struct_edge_type_map"] = dict(phase2_v2.SLOT_STRUCT_EDGE_TYPE_MAP)
    manifest["slot_layer_edge_type_map"] = dict(SLOT_LAYER_EDGE_TYPE_MAP)
    manifest["layer_struct_edge_type_map"] = dict(LAYER_STRUCT_EDGE_TYPE_MAP)
    manifest["layer_order"] = list(LAYER_ORDER)
    manifest["dtype_contract"] = {
        "layer1_fp32": "float32",
        "layer1_fp16": "float16_optional",
        "layer3": "uint8",
        "metadata_cond": "float32",
        "slot_mask": "uint8[10]",
        "layer_mask": "uint8[5]",
        "row_local_edge_index": "int64[2,E_local]",
        "row_slot_edge_index": "int64[2,E_row_slot]",
        "row_slot_edge_attr": "float32[E_row_slot,3]",
        "slot_struct_edge_index": "int64[2,E_slot]",
        "slot_struct_edge_type": "int16[E_slot]",
        "slot_layer_edge_index": "int64[2,E_slot_layer]",
        "slot_layer_edge_type": "int16[E_slot_layer]",
        "layer_struct_edge_index": "int64[2,E_layer]",
        "layer_struct_edge_type": "int16[E_layer]",
        "slot_features": "float32[10,F_slot]",
        "layer_features": f"float32[{len(LAYER_ORDER)},F_layer]",
        "row_features_static": "float32[256,F_row]",
        "tensor_slices": "json",
    }
    manifest["packing_rule"] = "fixed slot capacities in canonical order; zero-fill unused cells"
    manifest["row_owner_policy"] = "legacy_debug_only; not required for v5"
    manifest["adjacency_rule"] = "tripartite heterograph payload replaces dense layer2"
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


def encode_to_rowslotlayer_tripartite(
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

    details = phase2_v2._row_slot_overlap_details(sample=sample, manifest=manifest)
    row_local_edge_index = phase2_v2._build_row_local_edge_index(details["row_primary_slot"])
    slot_struct_edge_index, slot_struct_edge_type = phase2_v2._build_slot_struct_graph(record=record)
    slot_features, slot_mask = phase2_v2._build_slot_features(sample=sample, manifest=manifest)
    row_features_static = phase2_v2._build_row_features(sample=sample)
    layer_features, layer_mask = _build_layer_features(record=record, sample=sample)
    (
        slot_layer_edge_index,
        slot_layer_edge_type,
        layer_struct_edge_index,
        layer_struct_edge_type,
    ) = _build_slot_layer_graph(record=record)

    sample["slot_mask"] = slot_mask
    sample["layer_mask"] = layer_mask
    sample["row_local_edge_index"] = row_local_edge_index
    sample["row_slot_edge_index"] = details["row_slot_edge_index"]
    sample["row_slot_edge_attr"] = details["row_slot_edge_attr"]
    sample["slot_struct_edge_index"] = slot_struct_edge_index
    sample["slot_struct_edge_type"] = slot_struct_edge_type
    sample["slot_layer_edge_index"] = slot_layer_edge_index
    sample["slot_layer_edge_type"] = slot_layer_edge_type
    sample["layer_struct_edge_index"] = layer_struct_edge_index
    sample["layer_struct_edge_type"] = layer_struct_edge_type
    sample["slot_features"] = slot_features
    sample["layer_features"] = layer_features
    sample["row_features_static"] = row_features_static
    sample["graph_payload_version"] = "rowslotlayer_tripartite_v1"
    sample["schema_version"] = SCHEMA_VERSION
    sample["schema_hash"] = str(manifest["schema_hash"])
    sample["row_primary_slot_id"] = details["row_primary_slot"].to(torch.long)
    sample["overlap_warning_metrics"] = phase2_v2._compute_overlap_audit(sample=sample, manifest=manifest)["warning_metrics"]
    sample["tripartite_warning_metrics"] = _compute_tripartite_audit(record=record, sample=sample, manifest=manifest)["warning_metrics"]

    sample.pop("layer2", None)
    return sample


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
    slot_layer_edge_densities: List[float] = []
    layer_struct_edge_densities: List[float] = []

    for index, record in enumerate(records, start=1):
        state = torch.load(weights_dir / f"{record['run_id']}.pt", map_location="cpu", weights_only=True)
        sample = encode_to_rowslotlayer_tripartite(record=record, state_dict=state, manifest=manifest, include_fp16=False)
        audit = _compute_tripartite_audit(record=record, sample=sample, manifest=manifest, original_state_dict=state)
        per_run.append(audit)
        hard_failures.extend([f"{record['run_id']}:{failure}" for failure in audit["hard_failures"]])
        active_rows_lt_0p8.append(float(audit["warning_metrics"]["active_rows_with_max_capacity_overlap_lt_0p8_frac"]))
        boundary_crossing_counts.append(int(audit["boundary_crossing_rows"]))
        slot_struct_edge_densities.append(float(audit["warning_metrics"]["slot_struct_edge_density"]))
        slot_layer_edge_densities.append(float(audit["warning_metrics"]["slot_layer_edge_density"]))
        layer_struct_edge_densities.append(float(audit["warning_metrics"]["layer_struct_edge_density"]))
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
            "slot_layer_edge_density_mean": float(sum(slot_layer_edge_densities) / max(len(slot_layer_edge_densities), 1)),
            "slot_layer_edge_density_min": float(min(slot_layer_edge_densities) if slot_layer_edge_densities else 0.0),
            "slot_layer_edge_density_max": float(max(slot_layer_edge_densities) if slot_layer_edge_densities else 0.0),
            "layer_struct_edge_density_mean": float(sum(layer_struct_edge_densities) / max(len(layer_struct_edge_densities), 1)),
            "layer_struct_edge_density_min": float(min(layer_struct_edge_densities) if layer_struct_edge_densities else 0.0),
            "layer_struct_edge_density_max": float(max(layer_struct_edge_densities) if layer_struct_edge_densities else 0.0),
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

    with index_path.open("w", encoding="utf-8") as index_fh:
        for record in records:
            run_id = str(record["run_id"])
            sample_path = samples_dir / f"{run_id}.pt"
            if sample_path.exists() and not args.overwrite:
                skipped += 1
                continue

            state = torch.load(phase1_dir / "weights" / f"{run_id}.pt", map_location="cpu", weights_only=True)
            sample = encode_to_rowslotlayer_tripartite(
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
            if args.progress_every > 0 and (built % int(args.progress_every) == 0 or built == len(records)):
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

    sample = encode_to_rowslotlayer_tripartite(record=record, state_dict=state, manifest=manifest, include_fp16=True)
    audit = _compute_tripartite_audit(record=record, sample=sample, manifest=manifest, original_state_dict=state)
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
        "slot_layer_edge_shape": list(sample["slot_layer_edge_index"].shape),
        "layer_struct_edge_shape": list(sample["layer_struct_edge_index"].shape),
        "slot_features_shape": list(sample["slot_features"].shape),
        "layer_features_shape": list(sample["layer_features"].shape),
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
    parser = argparse.ArgumentParser(description="Phase 2 v3 row-slot-layer tripartite converter")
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
