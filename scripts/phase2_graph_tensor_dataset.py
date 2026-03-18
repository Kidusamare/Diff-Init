#!/usr/bin/env python3
"""Phase 2 converter: CNN model zoo -> fixed 3-layer graph tensors for DDPM.

Schema v1 uses fixed geometry (rows=256, cols=13363):
- Layer1: packed parameters (fp32 canonical, optional fp16 cache)
- Layer2: row-level undirected adjacency (uint8)
- Layer3: element-wise active mask (uint8)

DDPM v1 conditions on metadata + Layer2 + Layer3 and predicts Layer1.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import sys
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn

try:
    from scripts.phase1_cnn_model_zoo import CNNArchitecture, RunConfig, build_cnn
except ModuleNotFoundError:
    phase1_path = Path(__file__).resolve().parent / "phase1_cnn_model_zoo.py"
    spec = importlib.util.spec_from_file_location("phase1_cnn_model_zoo", phase1_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"unable to load phase1 module from {phase1_path}")
    phase1 = importlib.util.module_from_spec(spec)
    sys.modules["phase1_cnn_model_zoo"] = phase1
    spec.loader.exec_module(phase1)
    CNNArchitecture = phase1.CNNArchitecture
    RunConfig = phase1.RunConfig
    build_cnn = phase1.build_cnn


SCHEMA_VERSION = "graph_tensor_v1"
SUPPORTED_SCHEMA_VERSIONS = {
    SCHEMA_VERSION,
    "graph_tensor_v2_rowslot_hetero",
    "graph_tensor_v3_rowslotlayer_tripartite",
}
DEFAULT_ROWS = 256
DEFAULT_COLS = 13363
DEFAULT_PHASE1_DIR = "artifacts/phase1_model_zoo/cnn_pilot_200"
DEFAULT_OUTPUT_DIR = "artifacts/phase2_graph_tensors/cnn_v1"

LOGICAL_TENSOR_ORDER: Tuple[str, ...] = (
    "conv0.weight",
    "conv0.bias",
    "conv1.weight",
    "conv1.bias",
    "conv2.weight",
    "conv2.bias",
    "fc0.weight",
    "fc0.bias",
    "fc1.weight",
    "fc1.bias",
)

SLOT_TO_OWNER: Dict[str, int] = {slot: idx for idx, slot in enumerate(LOGICAL_TENSOR_ORDER)}

LAYER_TO_SLOTS: Dict[str, Tuple[str, str]] = {
    "conv0": ("conv0.weight", "conv0.bias"),
    "conv1": ("conv1.weight", "conv1.bias"),
    "conv2": ("conv2.weight", "conv2.bias"),
    "fc0": ("fc0.weight", "fc0.bias"),
    "fc1": ("fc1.weight", "fc1.bias"),
}

METADATA_FIELDS: Tuple[str, ...] = (
    "num_conv_blocks",
    "channel_0",
    "channel_1",
    "channel_2",
    "kernel_0",
    "kernel_1",
    "kernel_2",
    "pool_0",
    "pool_1",
    "pool_2",
    "head_hidden_dim",
    "optimizer_id",
    "lr",
    "momentum",
    "batch_size",
    "max_epochs",
    "seed",
)

OPTIMIZER_ID_MAP: Dict[str, int] = {
    "sgd": 0,
    "adam": 1,
}
UNKNOWN_OPTIMIZER_ID = -1


def timestamp_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def canonical_hash(payload: Mapping[str, object]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def tensor_sha256(tensor: torch.Tensor) -> str:
    h = hashlib.sha256()
    contiguous = tensor.detach().cpu().contiguous()
    h.update(str(contiguous.dtype).encode("utf-8"))
    h.update(str(tuple(contiguous.shape)).encode("utf-8"))
    h.update(contiguous.numpy().tobytes())
    return h.hexdigest()


def state_dict_sha256(state_dict: Mapping[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for key in sorted(state_dict.keys()):
        tensor = state_dict[key].detach().cpu().contiguous()
        h.update(key.encode("utf-8"))
        h.update(str(tensor.dtype).encode("utf-8"))
        h.update(str(tuple(tensor.shape)).encode("utf-8"))
        h.update(tensor.numpy().tobytes())
    return h.hexdigest()


def load_accepted_records(phase1_dir: Path, limit: Optional[int] = None) -> List[Dict[str, object]]:
    metadata_path = phase1_dir / "metadata.jsonl"
    if not metadata_path.exists():
        raise FileNotFoundError(f"missing metadata file: {metadata_path}")

    accepted: List[Dict[str, object]] = []
    with metadata_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if record.get("status") != "accepted":
                continue
            accepted.append(record)
            if limit is not None and len(accepted) >= limit:
                break

    return accepted


def list_missing_weight_files(records: Sequence[Dict[str, object]], weights_dir: Path) -> List[str]:
    missing: List[str] = []
    for rec in records:
        run_id = str(rec["run_id"])
        if not (weights_dir / f"{run_id}.pt").exists():
            missing.append(run_id)
    return missing


def record_to_architecture(record: Mapping[str, object]) -> CNNArchitecture:
    num_blocks = int(record["num_conv_blocks"])
    channels = tuple(int(v) for v in record["channels"])
    kernels = tuple(int(v) for v in record["kernel_sizes"])
    pooling = tuple(int(v) for v in record["pooling_pattern"])
    head_hidden_dim = int(record["head_hidden_dim"])

    if len(channels) != num_blocks or len(kernels) != num_blocks or len(pooling) != num_blocks:
        raise ValueError(f"inconsistent architecture record for run_id={record.get('run_id')}")

    return CNNArchitecture(
        num_conv_blocks=num_blocks,
        channels=channels,
        kernel_sizes=kernels,
        pooling_pattern=pooling,
        head_hidden_dim=head_hidden_dim,
    )


def build_model_from_record(record: Mapping[str, object]) -> nn.Module:
    arch = record_to_architecture(record)
    cfg = RunConfig(
        run_id=str(record["run_id"]),
        seed=int(record["seed"]),
        arch=arch,
        optimizer=str(record.get("optimizer", "sgd")),
        lr=float(record.get("lr", 0.03)),
        momentum=float(record.get("momentum", 0.9)),
        batch_size=int(record.get("batch_size", 128)),
        max_epochs=int(record.get("max_epochs", 20)),
    )
    return build_cnn(cfg).cpu().eval()


def build_model_from_model_spec(model_spec: Mapping[str, object]) -> nn.Module:
    arch = CNNArchitecture(
        num_conv_blocks=int(model_spec["num_conv_blocks"]),
        channels=tuple(int(v) for v in model_spec["channels"]),
        kernel_sizes=tuple(int(v) for v in model_spec["kernel_sizes"]),
        pooling_pattern=tuple(int(v) for v in model_spec["pooling_pattern"]),
        head_hidden_dim=int(model_spec["head_hidden_dim"]),
    )
    cfg = RunConfig(
        run_id=str(model_spec.get("run_id", "rebuild")),
        seed=int(model_spec.get("seed", 0)),
        arch=arch,
        optimizer=str(model_spec.get("optimizer", "sgd")),
        lr=float(model_spec.get("lr", 0.03)),
        momentum=float(model_spec.get("momentum", 0.9)),
        batch_size=int(model_spec.get("batch_size", 128)),
        max_epochs=int(model_spec.get("max_epochs", 20)),
    )
    return build_cnn(cfg).cpu().eval()


def slot_to_state_key_map(model: nn.Module) -> Dict[str, Optional[str]]:
    conv_names = [name for name, mod in model.named_modules() if isinstance(mod, nn.Conv2d)]
    linear_names = [name for name, mod in model.named_modules() if isinstance(mod, nn.Linear)]

    if len(linear_names) != 2:
        raise ValueError(f"expected 2 linear modules, found {len(linear_names)}")

    mapping: Dict[str, Optional[str]] = {slot: None for slot in LOGICAL_TENSOR_ORDER}

    for idx in range(min(3, len(conv_names))):
        mapping[f"conv{idx}.weight"] = f"{conv_names[idx]}.weight"
        mapping[f"conv{idx}.bias"] = f"{conv_names[idx]}.bias"

    mapping["fc0.weight"] = f"{linear_names[0]}.weight"
    mapping["fc0.bias"] = f"{linear_names[0]}.bias"
    mapping["fc1.weight"] = f"{linear_names[1]}.weight"
    mapping["fc1.bias"] = f"{linear_names[1]}.bias"

    return mapping


def flatten_tensor(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().cpu().contiguous().view(-1)


def metadata_vector_from_record(record: Mapping[str, object]) -> List[float]:
    channels = [int(v) for v in record["channels"]]
    kernels = [int(v) for v in record["kernel_sizes"]]
    pooling = [int(v) for v in record["pooling_pattern"]]

    while len(channels) < 3:
        channels.append(0)
    while len(kernels) < 3:
        kernels.append(0)
    while len(pooling) < 3:
        pooling.append(0)

    optimizer = str(record.get("optimizer", "sgd")).lower()
    optimizer_id = OPTIMIZER_ID_MAP.get(optimizer, UNKNOWN_OPTIMIZER_ID)

    values = {
        "num_conv_blocks": float(record["num_conv_blocks"]),
        "channel_0": float(channels[0]),
        "channel_1": float(channels[1]),
        "channel_2": float(channels[2]),
        "kernel_0": float(kernels[0]),
        "kernel_1": float(kernels[1]),
        "kernel_2": float(kernels[2]),
        "pool_0": float(pooling[0]),
        "pool_1": float(pooling[1]),
        "pool_2": float(pooling[2]),
        "head_hidden_dim": float(record["head_hidden_dim"]),
        "optimizer_id": float(optimizer_id),
        "lr": float(record["lr"]),
        "momentum": float(record["momentum"]),
        "batch_size": float(record["batch_size"]),
        "max_epochs": float(record["max_epochs"]),
        "seed": float(record["seed"]),
    }

    return [values[field] for field in METADATA_FIELDS]


def compute_metadata_stats(records: Sequence[Mapping[str, object]]) -> Dict[str, Dict[str, float]]:
    vectors = [metadata_vector_from_record(record) for record in records]
    stats: Dict[str, Dict[str, float]] = {}

    for idx, field in enumerate(METADATA_FIELDS):
        values = [vec[idx] for vec in vectors]
        n = float(len(values))
        mean = sum(values) / max(n, 1.0)
        var = sum((v - mean) ** 2 for v in values) / max(n, 1.0)
        std = math.sqrt(var)
        stats[field] = {
            "min": float(min(values)),
            "max": float(max(values)),
            "mean": float(mean),
            "std": float(std),
        }

    return stats


def encode_metadata_cond(record: Mapping[str, object], manifest: Mapping[str, object]) -> torch.Tensor:
    values = metadata_vector_from_record(record)
    stats = manifest["metadata_stats"]
    cond: List[float] = []

    for field, value in zip(METADATA_FIELDS, values):
        std = float(stats[field]["std"])
        mean = float(stats[field]["mean"])
        denom = std if std > 1e-12 else 1.0
        cond.append((float(value) - mean) / denom)

    return torch.tensor(cond, dtype=torch.float32)


def compute_slot_capacities(
    records: Sequence[Mapping[str, object]],
    weights_dir: Path,
) -> Tuple[Dict[str, int], int]:
    capacities = {slot: 0 for slot in LOGICAL_TENSOR_ORDER}
    max_total_params = 0

    for record in records:
        run_id = str(record["run_id"])
        state_path = weights_dir / f"{run_id}.pt"
        state_dict = torch.load(state_path, map_location="cpu", weights_only=True)

        model = build_model_from_record(record)
        mapping = slot_to_state_key_map(model)

        total_params = 0
        for slot in LOGICAL_TENSOR_ORDER:
            state_key = mapping[slot]
            if state_key is None:
                n = 0
            else:
                n = int(state_dict[state_key].numel())
            capacities[slot] = max(capacities[slot], n)
            total_params += n

        max_total_params = max(max_total_params, total_params)

    return capacities, max_total_params


def slot_offsets_from_capacities(capacities: Mapping[str, int]) -> Dict[str, Tuple[int, int]]:
    cursor = 0
    offsets: Dict[str, Tuple[int, int]] = {}
    for slot in LOGICAL_TENSOR_ORDER:
        size = int(capacities[slot])
        offsets[slot] = (cursor, cursor + size)
        cursor += size
    return offsets


def build_manifest(
    records: Sequence[Mapping[str, object]],
    phase1_dir: Path,
    rows: int,
    cols: int,
) -> Dict[str, object]:
    if not records:
        raise ValueError("no accepted records found")

    weights_dir = phase1_dir / "weights"
    capacities, max_total_params = compute_slot_capacities(records, weights_dir)
    offsets = slot_offsets_from_capacities(capacities)

    total_slot_capacity = sum(capacities.values())
    capacity = rows * cols
    if total_slot_capacity > capacity:
        raise ValueError(
            f"slot capacity overflow: {total_slot_capacity} > {capacity}. "
            "increase schema size or create schema v2"
        )
    if max_total_params > capacity:
        raise ValueError(
            f"max total params overflow: {max_total_params} > {capacity}. "
            "increase schema size or create schema v2"
        )

    metadata_stats = compute_metadata_stats(records)

    manifest: Dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "timestamp_iso": timestamp_iso(),
        "source_phase1_dir": str(phase1_dir),
        "rows": int(rows),
        "cols": int(cols),
        "capacity": int(capacity),
        "num_accepted_records": int(len(records)),
        "max_total_params": int(max_total_params),
        "logical_tensor_order": list(LOGICAL_TENSOR_ORDER),
        "logical_tensor_capacities": {slot: int(capacities[slot]) for slot in LOGICAL_TENSOR_ORDER},
        "logical_tensor_offsets": {
            slot: [int(offsets[slot][0]), int(offsets[slot][1])] for slot in LOGICAL_TENSOR_ORDER
        },
        "metadata_field_order": list(METADATA_FIELDS),
        "metadata_stats": metadata_stats,
        "optimizer_id_map": dict(OPTIMIZER_ID_MAP),
        "unknown_optimizer_id": UNKNOWN_OPTIMIZER_ID,
        "dtype_contract": {
            "layer1_fp32": "float32",
            "layer1_fp16": "float16_optional",
            "layer2": "uint8",
            "layer3": "uint8",
            "row_owner": "int16",
            "metadata_cond": "float32",
        },
        "flatten_rule": "tensor.detach().cpu().contiguous().view(-1)",
        "rebuild_rule": "contiguous packed slice -> view(original_shape)",
        "packing_rule": "fixed slot capacities in canonical order; zero-fill unused cells",
        "mask_rule": "layer3=1 for active cells, 0 for padding/inactive",
        "row_owner_policy": "rows map to logical slot id by maximum overlap with fixed slot segments; trailing rows use -1",
        "adjacency_rule": "undirected binary row-level adjacency from owner graph + self loops",
        "classifier_fixed_slots": ["fc1.weight", "fc1.bias"],
        "schema_hash": "",
    }

    manifest_for_hash = copy.deepcopy(manifest)
    manifest_for_hash["schema_hash"] = ""
    manifest["schema_hash"] = canonical_hash(manifest_for_hash)
    return manifest


def validate_manifest(manifest: Mapping[str, object]) -> None:
    if manifest.get("schema_version") not in SUPPORTED_SCHEMA_VERSIONS:
        raise ValueError(
            f"unsupported schema version: {manifest.get('schema_version')} not in {sorted(SUPPORTED_SCHEMA_VERSIONS)}"
        )

    check = copy.deepcopy(dict(manifest))
    expected_hash = str(check.get("schema_hash", ""))
    check["schema_hash"] = ""
    actual_hash = canonical_hash(check)
    if expected_hash != actual_hash:
        raise ValueError("manifest schema_hash mismatch")


def save_manifest(manifest: Mapping[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)


def load_manifest(path: Path) -> Dict[str, object]:
    with path.open("r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    validate_manifest(manifest)
    return manifest


def layer_presence(record: Mapping[str, object]) -> List[str]:
    num_blocks = int(record["num_conv_blocks"])
    if num_blocks == 2:
        return ["conv0", "conv1", "fc0", "fc1"]
    if num_blocks == 3:
        return ["conv0", "conv1", "conv2", "fc0", "fc1"]
    raise ValueError(f"unsupported num_conv_blocks={num_blocks}")


def build_owner_adjacency(record: Mapping[str, object]) -> torch.Tensor:
    owner_adj = torch.zeros((len(LOGICAL_TENSOR_ORDER), len(LOGICAL_TENSOR_ORDER)), dtype=torch.uint8)

    # Self-loops for every logical owner.
    for idx in range(len(LOGICAL_TENSOR_ORDER)):
        owner_adj[idx, idx] = 1

    present_layers = layer_presence(record)

    # Connect weight <-> bias inside each present layer.
    for layer in present_layers:
        slot_a, slot_b = LAYER_TO_SLOTS[layer]
        ia = SLOT_TO_OWNER[slot_a]
        ib = SLOT_TO_OWNER[slot_b]
        owner_adj[ia, ib] = 1
        owner_adj[ib, ia] = 1

    # Connect consecutive layers (undirected).
    for prev_layer, next_layer in zip(present_layers, present_layers[1:]):
        prev_slots = LAYER_TO_SLOTS[prev_layer]
        next_slots = LAYER_TO_SLOTS[next_layer]
        for slot_a in prev_slots:
            for slot_b in next_slots:
                ia = SLOT_TO_OWNER[slot_a]
                ib = SLOT_TO_OWNER[slot_b]
                owner_adj[ia, ib] = 1
                owner_adj[ib, ia] = 1

    return owner_adj


def build_row_owner(manifest: Mapping[str, object]) -> torch.Tensor:
    rows = int(manifest["rows"])
    cols = int(manifest["cols"])
    capacities = manifest["logical_tensor_capacities"]
    offsets = manifest["logical_tensor_offsets"]
    total_slot_capacity = sum(int(capacities[slot]) for slot in LOGICAL_TENSOR_ORDER)

    row_owner = torch.full((rows,), fill_value=-1, dtype=torch.int16)

    for row in range(rows):
        row_start = row * cols
        row_end = row_start + cols
        if row_start >= total_slot_capacity:
            row_owner[row] = -1
            continue

        best_owner = -1
        best_overlap = 0
        for slot in LOGICAL_TENSOR_ORDER:
            slot_start = int(offsets[slot][0])
            slot_end = int(offsets[slot][1])
            overlap = max(0, min(row_end, slot_end) - max(row_start, slot_start))
            if overlap > best_overlap:
                best_overlap = overlap
                best_owner = SLOT_TO_OWNER[slot]

        row_owner[row] = int(best_owner)

    return row_owner


def build_layer2(row_owner: torch.Tensor, owner_adj: torch.Tensor) -> torch.Tensor:
    rows = int(row_owner.numel())
    layer2 = torch.zeros((rows, rows), dtype=torch.uint8)

    for i in range(rows):
        oi = int(row_owner[i].item())
        for j in range(i, rows):
            oj = int(row_owner[j].item())
            if oi < 0 or oj < 0:
                value = 1 if i == j else 0
            else:
                value = int(owner_adj[oi, oj].item())
            layer2[i, j] = value
            layer2[j, i] = value

    # Enforce diagonal ones.
    idx = torch.arange(rows)
    layer2[idx, idx] = 1
    return layer2


def model_spec_from_record(record: Mapping[str, object]) -> Dict[str, object]:
    return {
        "run_id": str(record["run_id"]),
        "seed": int(record["seed"]),
        "num_conv_blocks": int(record["num_conv_blocks"]),
        "channels": [int(v) for v in record["channels"]],
        "kernel_sizes": [int(v) for v in record["kernel_sizes"]],
        "pooling_pattern": [int(v) for v in record["pooling_pattern"]],
        "head_hidden_dim": int(record["head_hidden_dim"]),
        "optimizer": str(record.get("optimizer", "sgd")),
        "lr": float(record.get("lr", 0.03)),
        "momentum": float(record.get("momentum", 0.9)),
        "batch_size": int(record.get("batch_size", 128)),
        "max_epochs": int(record.get("max_epochs", 20)),
        "arch_hash": str(record.get("arch_hash", "")),
    }


def encode_to_three_layers(
    record: Mapping[str, object],
    state_dict: Mapping[str, torch.Tensor],
    manifest: Mapping[str, object],
    include_fp16: bool = True,
) -> Dict[str, object]:
    validate_manifest(manifest)

    rows = int(manifest["rows"])
    cols = int(manifest["cols"])
    capacity = int(manifest["capacity"])
    offsets = manifest["logical_tensor_offsets"]
    slot_caps = manifest["logical_tensor_capacities"]

    model = build_model_from_record(record)
    mapping = slot_to_state_key_map(model)

    layer1_vec = torch.zeros((capacity,), dtype=torch.float32)
    layer3_vec = torch.zeros((capacity,), dtype=torch.uint8)

    tensor_slices: Dict[str, Dict[str, object]] = {}
    active_slot_flags: Dict[str, bool] = {}

    for slot in LOGICAL_TENSOR_ORDER:
        start = int(offsets[slot][0])
        end = int(offsets[slot][1])
        cap = int(slot_caps[slot])
        state_key = mapping[slot]

        if state_key is None:
            active = False
            numel = 0
            shape: List[int] = []
        else:
            tensor = state_dict[state_key]
            flat = flatten_tensor(tensor)
            numel = int(flat.numel())
            if numel > cap:
                raise ValueError(f"slot overflow for {slot}: {numel} > {cap}")
            layer1_vec[start : start + numel] = flat
            layer3_vec[start : start + numel] = 1
            active = True
            shape = [int(v) for v in tensor.shape]

        tensor_slices[slot] = {
            "start": start,
            "end": end,
            "capacity_numel": cap,
            "numel": int(numel),
            "shape": shape,
            "active": bool(active),
            "state_key": "" if state_key is None else state_key,
            "owner_id": int(SLOT_TO_OWNER[slot]),
        }
        active_slot_flags[slot] = bool(active)

    layer1_fp32 = layer1_vec.view(rows, cols)
    layer3 = layer3_vec.view(rows, cols)

    row_owner = build_row_owner(manifest)
    owner_adj = build_owner_adjacency(record)
    layer2 = build_layer2(row_owner=row_owner, owner_adj=owner_adj)

    metadata_raw = {
        "num_conv_blocks": int(record["num_conv_blocks"]),
        "channels": [int(v) for v in record["channels"]],
        "kernel_sizes": [int(v) for v in record["kernel_sizes"]],
        "pooling_pattern": [int(v) for v in record["pooling_pattern"]],
        "head_hidden_dim": int(record["head_hidden_dim"]),
        "optimizer": str(record.get("optimizer", "sgd")),
        "lr": float(record.get("lr", 0.03)),
        "momentum": float(record.get("momentum", 0.9)),
        "batch_size": int(record.get("batch_size", 128)),
        "max_epochs": int(record.get("max_epochs", 20)),
        "seed": int(record["seed"]),
        "arch_hash": str(record.get("arch_hash", "")),
    }

    sample: Dict[str, object] = {
        "schema_version": str(manifest["schema_version"]),
        "schema_hash": str(manifest["schema_hash"]),
        "run_id": str(record["run_id"]),
        "arch_hash": str(record.get("arch_hash", "")),
        "source_state_sha256": state_dict_sha256(state_dict),
        "model_spec": model_spec_from_record(record),
        "metadata_raw": metadata_raw,
        "metadata_cond": encode_metadata_cond(record, manifest),
        "layer1_fp32": layer1_fp32,
        "layer2": layer2,
        "layer3": layer3,
        "tensor_slices": tensor_slices,
        "row_owner": row_owner,
        "active_slot_flags": active_slot_flags,
    }

    if include_fp16:
        sample["layer1_fp16"] = layer1_fp32.to(torch.float16)

    return sample


def decode_layer1_to_state_dict(
    sample: Mapping[str, object],
    manifest: Mapping[str, object],
    layer1_key: str = "layer1_fp32",
) -> OrderedDict[str, torch.Tensor]:
    validate_manifest(manifest)
    if str(sample.get("schema_hash")) != str(manifest.get("schema_hash")):
        raise ValueError("sample schema_hash does not match manifest schema_hash")

    if layer1_key not in sample:
        raise KeyError(f"layer key not found: {layer1_key}")

    model_spec = sample["model_spec"]
    model = build_model_from_model_spec(model_spec)
    template = model.state_dict()
    mapping = slot_to_state_key_map(model)

    layer1 = torch.as_tensor(sample[layer1_key], dtype=torch.float32)
    layer3 = torch.as_tensor(sample["layer3"], dtype=torch.float32)
    packed = (layer1 * layer3).contiguous().view(-1)

    slices = sample["tensor_slices"]
    rebuilt: Dict[str, torch.Tensor] = {}

    for slot in LOGICAL_TENSOR_ORDER:
        state_key = mapping[slot]
        if state_key is None:
            continue

        sl = slices[slot]
        start = int(sl["start"])
        numel = int(sl["numel"])
        shape = tuple(int(v) for v in sl["shape"])
        expected_numel = int(template[state_key].numel())

        if numel != expected_numel:
            raise ValueError(
                f"numel mismatch for slot={slot} key={state_key}: {numel} != {expected_numel}"
            )

        flat = packed[start : start + numel]
        rebuilt[state_key] = flat.contiguous().view(shape).to(dtype=template[state_key].dtype)

    ordered = OrderedDict()
    for key in template.keys():
        if key not in rebuilt:
            raise KeyError(f"missing reconstructed key: {key}")
        ordered[key] = rebuilt[key]

    return ordered


def rebuild_model_from_sample(
    sample: Mapping[str, object],
    manifest: Mapping[str, object],
    layer1_key: str = "layer1_fp32",
) -> nn.Module:
    model = build_model_from_model_spec(sample["model_spec"])
    reconstructed = decode_layer1_to_state_dict(sample=sample, manifest=manifest, layer1_key=layer1_key)
    model.load_state_dict(reconstructed, strict=True)
    return model.cpu().eval()


def masked_ddpm_noising(
    layer1: torch.Tensor,
    layer3: torch.Tensor,
    eps: torch.Tensor,
    alpha_bar_t: float,
) -> torch.Tensor:
    alpha_bar = float(alpha_bar_t)
    if not (0.0 <= alpha_bar <= 1.0):
        raise ValueError(f"alpha_bar_t must be in [0,1], got {alpha_bar_t}")

    mask = layer3.to(layer1.dtype)
    x0 = layer1 * mask
    return math.sqrt(alpha_bar) * x0 + math.sqrt(1.0 - alpha_bar) * (eps * mask)


def masked_eps_mse_loss(eps_hat: torch.Tensor, eps: torch.Tensor, layer3: torch.Tensor) -> torch.Tensor:
    mask = layer3.to(eps_hat.dtype)
    residual = (eps_hat - eps) * mask
    denom = max(float(mask.sum().item()), 1.0)
    return residual.pow(2).sum() / denom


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
        "total_slot_capacity": int(sum(manifest["logical_tensor_capacities"].values())),
        "schema_hash": str(manifest["schema_hash"]),
    }
    return summary


def find_record_by_run_id(records: Sequence[Mapping[str, object]], run_id: str) -> Dict[str, object]:
    for record in records:
        if str(record["run_id"]) == run_id:
            return dict(record)
    raise KeyError(f"run_id not found in accepted records: {run_id}")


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

            state_path = phase1_dir / "weights" / f"{run_id}.pt"
            state = torch.load(state_path, map_location="cpu", weights_only=True)
            sample = encode_to_three_layers(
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
    }

    with (output_dir / "build_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, sort_keys=True)

    return summary


def assert_state_dict_equal(
    expected: Mapping[str, torch.Tensor],
    actual: Mapping[str, torch.Tensor],
) -> None:
    for key in expected.keys():
        lhs = expected[key].detach().cpu()
        rhs = actual[key].detach().cpu()
        if lhs.shape != rhs.shape:
            raise AssertionError(f"shape mismatch for {key}: {lhs.shape} != {rhs.shape}")
        if lhs.dtype != rhs.dtype:
            raise AssertionError(f"dtype mismatch for {key}: {lhs.dtype} != {rhs.dtype}")
        if not torch.equal(lhs, rhs):
            max_diff = float((lhs - rhs).abs().max().item())
            raise AssertionError(f"tensor mismatch for {key}, max_abs_diff={max_diff}")


def run_smoke(args: argparse.Namespace) -> Dict[str, object]:
    phase1_dir = Path(args.phase1_dir)
    output_dir = Path(args.output_dir)
    manifest_path = Path(args.manifest_path) if args.manifest_path else output_dir / "schema_manifest.json"

    manifest = load_manifest(manifest_path)
    records = load_accepted_records(phase1_dir=phase1_dir, limit=None)
    record = find_record_by_run_id(records, args.run_id) if args.run_id else dict(records[0])

    state_path = phase1_dir / "weights" / f"{record['run_id']}.pt"
    state = torch.load(state_path, map_location="cpu", weights_only=True)

    sample = encode_to_three_layers(record=record, state_dict=state, manifest=manifest, include_fp16=True)
    decoded = decode_layer1_to_state_dict(sample=sample, manifest=manifest, layer1_key="layer1_fp32")
    assert_state_dict_equal(expected=state, actual=decoded)

    # Optional fp16 decode tolerance check.
    decoded_fp16 = decode_layer1_to_state_dict(sample=sample, manifest=manifest, layer1_key="layer1_fp16")
    fp16_close = True
    fp16_max_abs_diff = 0.0
    for key in state.keys():
        diff = (decoded_fp16[key] - state[key]).abs().max().item()
        fp16_max_abs_diff = max(fp16_max_abs_diff, float(diff))
        if diff > 1e-2:
            fp16_close = False

    source_model = build_model_from_record(record)
    source_model.load_state_dict(state, strict=True)
    rebuilt_model = rebuild_model_from_sample(sample=sample, manifest=manifest, layer1_key="layer1_fp32")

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
        "fp16_roundtrip_allclose": bool(fp16_close),
        "fp16_max_abs_diff": float(fp16_max_abs_diff),
        "layer1_fp32_sha256": tensor_sha256(sample["layer1_fp32"]),
        "layer2_sha256": tensor_sha256(sample["layer2"]),
        "layer3_sha256": tensor_sha256(sample["layer3"]),
        "active_cells": int(sample["layer3"].sum().item()),
        "total_cells": int(sample["layer3"].numel()),
    }

    with (smoke_dir / "smoke_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, sort_keys=True)

    return summary


def run_decode_check(args: argparse.Namespace) -> Dict[str, object]:
    sample_path = Path(args.sample_path)
    if not sample_path.exists():
        raise FileNotFoundError(f"sample file not found: {sample_path}")

    output_dir = Path(args.output_dir)
    manifest_path = Path(args.manifest_path) if args.manifest_path else output_dir / "schema_manifest.json"
    manifest = load_manifest(manifest_path)

    sample = torch.load(sample_path, map_location="cpu", weights_only=False)
    model = rebuild_model_from_sample(sample=sample, manifest=manifest, layer1_key="layer1_fp32")

    with torch.no_grad():
        out = model(torch.randn(2, 1, 28, 28))
    if out.shape != (2, 10):
        raise AssertionError(f"unexpected output shape: {out.shape}")

    summary = {
        "timestamp_iso": timestamp_iso(),
        "mode": "decode-check",
        "sample_path": str(sample_path),
        "manifest_path": str(manifest_path),
        "run_id": str(sample.get("run_id", "unknown")),
        "output_shape": list(out.shape),
        "status": "ok",
    }

    if args.phase1_dir:
        phase1_dir = Path(args.phase1_dir)
        run_id = str(sample.get("run_id", ""))
        state_path = phase1_dir / "weights" / f"{run_id}.pt"
        if state_path.exists():
            source_state = torch.load(state_path, map_location="cpu", weights_only=True)
            decoded = decode_layer1_to_state_dict(sample=sample, manifest=manifest, layer1_key="layer1_fp32")
            assert_state_dict_equal(source_state, decoded)
            summary["source_state_match"] = True

    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Phase 2 graph tensor converter for DDPM")
    parser.add_argument("--mode", choices=("scan", "build", "smoke", "decode-check"), default="scan")
    parser.add_argument("--phase1-dir", default=DEFAULT_PHASE1_DIR)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--manifest-path", default=None)
    parser.add_argument("--sample-path", default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS)
    parser.add_argument("--cols", type=int, default=DEFAULT_COLS)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--include-fp16", action="store_true", default=True)
    parser.add_argument("--no-fp16", dest="include_fp16", action="store_false")
    parser.add_argument("--overwrite", action="store_true", default=False)
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    start = time.time()
    if args.mode == "scan":
        summary = run_scan(args)
    elif args.mode == "build":
        summary = run_build(args)
    elif args.mode == "smoke":
        summary = run_smoke(args)
    else:
        if args.sample_path is None:
            raise ValueError("--sample-path is required for --mode decode-check")
        summary = run_decode_check(args)

    summary["wall_time_sec"] = round(time.time() - start, 2)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
