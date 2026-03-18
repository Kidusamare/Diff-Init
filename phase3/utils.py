from __future__ import annotations

import importlib.util
import json
import math
import random
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Mapping, MutableMapping, Sequence, Tuple

import torch


DEFAULT_PHASE2_DIR = Path("artifacts/phase2_graph_tensors/cnn_v1")
DEFAULT_OUTPUT_ROOT = Path("artifacts/phase3_graph_diffusion/cnn_v1")
DEFAULT_SPLIT_SEED = 17
DEFAULT_VAL_FRACTION = 0.1
DEFAULT_NORMALIZATION_MODE = "per_slot"
GRAPH_FORMAT_HOMOGENEOUS = "homogeneous"
GRAPH_FORMAT_ROWSLOT_HETERO = "rowslot_hetero"
GRAPH_FORMAT_ROWSLOTLAYER_TRIPARTITE = "rowslotlayer_tripartite"
PHASE2_ROWSLOT_SCHEMA_VERSION = "graph_tensor_v2_rowslot_hetero"
PHASE2_ROWSLOTLAYER_SCHEMA_VERSION = "graph_tensor_v3_rowslotlayer_tripartite"
ROW_SLOT_FEATURE_NAMES: Tuple[str, ...] = (
    "is_bias",
    "row_index_in_slot_norm",
    "rows_in_slot_log1p",
    "fan_in_log1p",
    "fan_out_log1p",
)


def timestamp_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_json(path: Path) -> Dict[str, object]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def save_json(path: Path, payload: Mapping[str, object]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)


def load_jsonl(path: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def save_jsonl(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(dict(row), sort_keys=True) + "\n")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_phase2_module():
    module_path = Path(__file__).resolve().parents[1] / "scripts" / "phase2_graph_tensor_dataset.py"
    spec = importlib.util.spec_from_file_location("phase2_graph_tensor_dataset", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"unable to load phase2 module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("phase2_graph_tensor_dataset", module)
    spec.loader.exec_module(module)
    return module


def load_phase1_module():
    module_path = Path(__file__).resolve().parents[1] / "scripts" / "phase1_cnn_model_zoo.py"
    spec = importlib.util.spec_from_file_location("phase1_cnn_model_zoo", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"unable to load phase1 module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("phase1_cnn_model_zoo", module)
    spec.loader.exec_module(module)
    return module


def load_phase2_index(phase2_dir: Path, limit: int | None = None) -> List[Dict[str, object]]:
    rows = load_jsonl(phase2_dir / "index.jsonl")
    if limit is not None:
        return rows[:limit]
    return rows


def load_phase2_sample(sample_path: Path) -> Dict[str, object]:
    return torch.load(sample_path, map_location="cpu", weights_only=False)


def load_phase2_manifest(sample_path: Path) -> Dict[str, object]:
    return load_json(phase2_manifest_path_for_sample(sample_path))


def phase2_schema_version(phase2_dir: Path) -> str:
    manifest_path = phase2_dir / "schema_manifest.json"
    if manifest_path.exists():
        manifest = load_json(manifest_path)
        return str(manifest.get("schema_version", ""))
    rows = load_jsonl(phase2_dir / "index.jsonl")
    if not rows:
        return ""
    first_row = rows[0]
    if "schema_version" in first_row:
        return str(first_row["schema_version"])
    sample = load_phase2_sample(Path(str(first_row["sample_path"])))
    return str(sample.get("schema_version", "graph_tensor_v1"))


def graph_format_from_schema_version(schema_version: str) -> str:
    if str(schema_version) == PHASE2_ROWSLOT_SCHEMA_VERSION:
        return GRAPH_FORMAT_ROWSLOT_HETERO
    if str(schema_version) == PHASE2_ROWSLOTLAYER_SCHEMA_VERSION:
        return GRAPH_FORMAT_ROWSLOTLAYER_TRIPARTITE
    return GRAPH_FORMAT_HOMOGENEOUS


def graph_format_from_phase2_dir(phase2_dir: Path) -> str:
    return graph_format_from_schema_version(phase2_schema_version(phase2_dir))


def graph_format_from_prep(prep_dir: Path) -> str:
    metadata_path = prep_dir / "prep_metadata.json"
    if metadata_path.exists():
        metadata = load_json(metadata_path)
        return str(metadata.get("graph_format", GRAPH_FORMAT_HOMOGENEOUS))
    rows = load_jsonl(prep_dir / "index.jsonl")
    if rows:
        return str(rows[0].get("graph_format", GRAPH_FORMAT_HOMOGENEOUS))
    return GRAPH_FORMAT_HOMOGENEOUS


def remap_owner_ids(row_owner: torch.Tensor, raw_to_mapped: Mapping[int, int]) -> torch.Tensor:
    mapped = torch.empty_like(row_owner, dtype=torch.long)
    for raw_value, mapped_value in raw_to_mapped.items():
        mapped[row_owner == int(raw_value)] = int(mapped_value)
    unknown_mask = torch.ones_like(row_owner, dtype=torch.bool)
    for raw_value in raw_to_mapped.keys():
        unknown_mask &= row_owner != int(raw_value)
    if bool(unknown_mask.any().item()):
        unknown = sorted({int(v) for v in row_owner[unknown_mask].tolist()})
        raise ValueError(f"encountered unknown raw row_owner ids: {unknown}")
    return mapped


def contiguous_segments(values: Sequence[int]) -> List[Tuple[int, int, int]]:
    if not values:
        return []
    segments: List[Tuple[int, int, int]] = []
    start = 0
    current = int(values[0])
    for idx in range(1, len(values)):
        value = int(values[idx])
        if value != current:
            segments.append((start, idx, current))
            start = idx
            current = value
    segments.append((start, len(values), current))
    return segments


def _sorted_edge_index(edges: Iterable[Tuple[int, int]], num_nodes: int) -> torch.Tensor:
    unique = sorted({(int(src), int(dst)) for src, dst in edges if 0 <= src < num_nodes and 0 <= dst < num_nodes})
    if not unique:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.tensor(unique, dtype=torch.long).t().contiguous()


def build_sparse_edge_index(row_owner: torch.Tensor) -> torch.Tensor:
    num_nodes = int(row_owner.numel())
    values = [int(v) for v in row_owner.tolist()]
    segments = contiguous_segments(values)

    edges: set[Tuple[int, int]] = set()
    anchor_rows: List[int] = []

    for node in range(num_nodes):
        edges.add((node, node))

    for start, end, _owner in segments:
        anchor = start
        anchor_rows.append(anchor)
        for node in range(start, end):
            edges.add((anchor, node))
            edges.add((node, anchor))
        for node in range(start, end - 1):
            edges.add((node, node + 1))
            edges.add((node + 1, node))

    for prev_anchor, next_anchor in zip(anchor_rows, anchor_rows[1:]):
        edges.add((prev_anchor, next_anchor))
        edges.add((next_anchor, prev_anchor))

    return _sorted_edge_index(edges, num_nodes)


def edge_density(edge_index: torch.Tensor, num_nodes: int) -> float:
    if num_nodes <= 0:
        return 0.0
    edge_count = int(edge_index.shape[1])
    return float(edge_count) / float(num_nodes * num_nodes)


def compute_mask_stats(values: torch.Tensor, mask: torch.Tensor) -> Tuple[float, float, int]:
    mask_bool = mask.to(torch.bool)
    active = values[mask_bool].to(torch.float64)
    count = int(active.numel())
    if count == 0:
        return 0.0, 1.0, 0
    mean = float(active.mean().item())
    if count == 1:
        return mean, 1.0, 1
    std = float(active.std(unbiased=False).item())
    return mean, max(std, 1e-8), count


def stratified_split(
    rows: Sequence[Mapping[str, object]],
    val_fraction: float,
    split_seed: int,
) -> Dict[str, str]:
    by_blocks: Dict[int, List[str]] = defaultdict(list)
    for row in rows:
        by_blocks[int(row["num_conv_blocks"])].append(str(row["run_id"]))

    rng = random.Random(split_seed)
    split_by_run: Dict[str, str] = {}

    for run_ids in by_blocks.values():
        run_ids = sorted(run_ids)
        rng.shuffle(run_ids)
        if len(run_ids) <= 1:
            val_count = 0
        else:
            val_count = max(1, int(round(len(run_ids) * val_fraction)))
            val_count = min(val_count, len(run_ids) - 1)
        val_ids = set(run_ids[:val_count])
        for run_id in run_ids:
            split_by_run[run_id] = "val" if run_id in val_ids else "train"

    return split_by_run


def phase2_manifest_path_for_sample(sample_path: Path) -> Path:
    return sample_path.parents[1] / "schema_manifest.json"


def owner_vocab_payload(raw_values: Sequence[int]) -> Dict[str, object]:
    raw_sorted = sorted(int(v) for v in raw_values)
    raw_to_mapped = {str(raw): idx for idx, raw in enumerate(raw_sorted)}
    mapped_to_raw = {str(idx): raw for idx, raw in enumerate(raw_sorted)}
    return {
        "raw_values": raw_sorted,
        "raw_to_mapped": raw_to_mapped,
        "mapped_to_raw": mapped_to_raw,
    }


def slot_vocab_payload(slot_names: Sequence[str]) -> Dict[str, object]:
    slot_order = [str(slot) for slot in slot_names]
    slot_to_id = {slot: idx for idx, slot in enumerate(slot_order)}
    id_to_slot = {str(idx): slot for idx, slot in enumerate(slot_order)}
    return {
        "slot_order": slot_order,
        "slot_to_id": slot_to_id,
        "id_to_slot": id_to_slot,
    }


def slot_name_is_bias(slot_name: str) -> bool:
    return str(slot_name).endswith(".bias")


def infer_fan_in_out(shape: Sequence[int]) -> Tuple[float, float]:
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


def infer_slot_fan_in_out(slot_name: str, tensor_slices: Mapping[str, Mapping[str, object]]) -> Tuple[float, float]:
    slot = str(slot_name)
    shape = [int(v) for v in tensor_slices[slot].get("shape", [])]
    if shape:
        return infer_fan_in_out(shape)
    if slot_name_is_bias(slot):
        weight_slot = slot.replace(".bias", ".weight")
        if weight_slot in tensor_slices:
            weight_shape = [int(v) for v in tensor_slices[weight_slot].get("shape", [])]
            if weight_shape:
                return infer_fan_in_out(weight_shape)
    return 0.0, 0.0


def normalization_mode(norm_stats: Mapping[str, object], slot_stats: Mapping[str, object] | None = None) -> str:
    if "normalization_mode" in norm_stats:
        return str(norm_stats["normalization_mode"])
    if slot_stats is not None and "normalization_mode" in slot_stats:
        return str(slot_stats["normalization_mode"])
    return "global"


def normalize_layer1(
    layer1: torch.Tensor,
    mask: torch.Tensor,
    tensor_slices: Mapping[str, Mapping[str, object]],
    norm_stats: Mapping[str, object],
    slot_stats: Mapping[str, object] | None = None,
) -> torch.Tensor:
    mode = normalization_mode(norm_stats=norm_stats, slot_stats=slot_stats)
    if mode != "per_slot" or slot_stats is None:
        mu = float(norm_stats["global_mu"])
        sigma = max(float(norm_stats["global_sigma"]), 1e-8)
        return ((layer1 - mu) / sigma) * mask

    flat = layer1.to(torch.float32).contiguous().view(-1)
    normalized = torch.zeros_like(flat)
    stats_by_slot = slot_stats["slot_stats"]
    for slot_name, sl in tensor_slices.items():
        start = int(sl["start"])
        end = int(sl["end"])
        slot_stat = stats_by_slot.get(str(slot_name))
        if slot_stat is None:
            mu = float(norm_stats["global_mu"])
            sigma = max(float(norm_stats["global_sigma"]), 1e-8)
        else:
            mu = float(slot_stat["mu"])
            sigma = max(float(slot_stat["sigma"]), 1e-8)
        normalized[start:end] = (flat[start:end] - mu) / sigma
    return normalized.view_as(layer1) * mask


def denormalize_layer1(
    normalized_layer1: torch.Tensor,
    mask: torch.Tensor,
    tensor_slices: Mapping[str, Mapping[str, object]],
    norm_stats: Mapping[str, object],
    slot_stats: Mapping[str, object] | None = None,
) -> torch.Tensor:
    mode = normalization_mode(norm_stats=norm_stats, slot_stats=slot_stats)
    if mode != "per_slot" or slot_stats is None:
        mu = float(norm_stats["global_mu"])
        sigma = max(float(norm_stats["global_sigma"]), 1e-8)
        return ((normalized_layer1 * sigma) + mu) * mask

    flat = normalized_layer1.to(torch.float32).contiguous().view(-1)
    restored = torch.zeros_like(flat)
    stats_by_slot = slot_stats["slot_stats"]
    for slot_name, sl in tensor_slices.items():
        start = int(sl["start"])
        end = int(sl["end"])
        slot_stat = stats_by_slot.get(str(slot_name))
        if slot_stat is None:
            mu = float(norm_stats["global_mu"])
            sigma = max(float(norm_stats["global_sigma"]), 1e-8)
        else:
            mu = float(slot_stat["mu"])
            sigma = max(float(slot_stat["sigma"]), 1e-8)
        restored[start:end] = flat[start:end] * sigma + mu
    return restored.view_as(normalized_layer1) * mask


def build_row_slot_assignments(
    sample: Mapping[str, object],
    slot_to_id: Mapping[str, int] | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if "layer1_fp32" in sample:
        rows, cols = tuple(torch.as_tensor(sample["layer1_fp32"]).shape)
    else:
        rows, cols = tuple(torch.as_tensor(sample["layer3"]).shape)
    tensor_slices = sample["tensor_slices"]
    slot_order = [str(slot) for slot in tensor_slices.keys()]
    if slot_to_id is None:
        slot_to_id = {slot: idx for idx, slot in enumerate(slot_order)}

    slot_meta: Dict[str, Dict[str, float]] = {}
    for slot_name in slot_order:
        sl = tensor_slices[slot_name]
        start = int(sl["start"])
        end = int(sl["end"])
        capacity = int(sl.get("capacity_numel", max(0, end - start)))
        fan_in, fan_out = infer_slot_fan_in_out(slot_name=slot_name, tensor_slices=tensor_slices)
        row_start = start // cols
        rows_in_slot = max(1, int(math.ceil(max(capacity, 1) / cols)))
        slot_meta[slot_name] = {
            "start": float(start),
            "end": float(end),
            "row_start": float(row_start),
            "rows_in_slot": float(rows_in_slot),
            "is_bias": 1.0 if slot_name_is_bias(slot_name) else 0.0,
            "fan_in": float(math.log1p(max(fan_in, 0.0))),
            "fan_out": float(math.log1p(max(fan_out, 0.0))),
        }

    slot_ids = torch.zeros((rows,), dtype=torch.long)
    slot_features = torch.zeros((rows, len(ROW_SLOT_FEATURE_NAMES)), dtype=torch.float32)

    for row_idx in range(rows):
        row_start = row_idx * cols
        row_end = row_start + cols
        best_slot = slot_order[0]
        best_overlap = -1
        for slot_name in slot_order:
            meta = slot_meta[slot_name]
            overlap = max(0, min(row_end, int(meta["end"])) - max(row_start, int(meta["start"])))
            if overlap > best_overlap:
                best_overlap = overlap
                best_slot = slot_name

        meta = slot_meta[best_slot]
        rows_in_slot = max(int(meta["rows_in_slot"]), 1)
        row_index_in_slot = max(0, row_idx - int(meta["row_start"]))
        row_index_norm = float(row_index_in_slot) / float(max(rows_in_slot - 1, 1))
        slot_ids[row_idx] = int(slot_to_id[best_slot])
        slot_features[row_idx] = torch.tensor(
            [
                float(meta["is_bias"]),
                row_index_norm,
                float(math.log1p(rows_in_slot)),
                float(meta["fan_in"]),
                float(meta["fan_out"]),
            ],
            dtype=torch.float32,
        )

    return slot_ids, slot_features


def slotwise_active_stats(
    tensor: torch.Tensor,
    mask: torch.Tensor,
    tensor_slices: Mapping[str, Mapping[str, object]],
) -> Dict[str, Dict[str, float]]:
    flat_tensor = tensor.to(torch.float64).contiguous().view(-1)
    flat_mask = mask.to(torch.bool).contiguous().view(-1)
    stats: Dict[str, Dict[str, float]] = {}
    for slot_name, sl in tensor_slices.items():
        start = int(sl["start"])
        end = int(sl["end"])
        active = flat_tensor[start:end][flat_mask[start:end]]
        if active.numel() == 0:
            stats[str(slot_name)] = {
                "count": 0,
                "mean": 0.0,
                "std": 0.0,
                "abs_mean": 0.0,
                "abs_max": 0.0,
            }
            continue
        stats[str(slot_name)] = {
            "count": int(active.numel()),
            "mean": float(active.mean().item()),
            "std": float(active.std(unbiased=False).item()) if active.numel() > 1 else 0.0,
            "abs_mean": float(active.abs().mean().item()),
            "abs_max": float(active.abs().max().item()),
        }
    return stats


def build_phase3_path(output_root: Path, *parts: str) -> Path:
    return output_root.joinpath(*parts)


def active_value_summary(layer1: torch.Tensor, layer3: torch.Tensor) -> Dict[str, float]:
    mask_bool = layer3.to(torch.bool)
    active = layer1[mask_bool].to(torch.float64)
    if active.numel() == 0:
        return {"mean": 0.0, "std": 0.0, "count": 0}
    return {
        "mean": float(active.mean().item()),
        "std": float(active.std(unbiased=False).item()),
        "count": int(active.numel()),
    }
