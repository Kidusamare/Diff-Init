from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data, HeteroData

from .utils import (
    GRAPH_FORMAT_HOMOGENEOUS,
    GRAPH_FORMAT_ROWSLOT_HETERO,
    GRAPH_FORMAT_ROWSLOTLAYER_TRIPARTITE,
    build_row_slot_assignments,
    graph_format_from_prep,
    load_json,
    load_jsonl,
    load_phase2_sample,
    normalize_layer1,
    remap_owner_ids,
)


class GraphDiffusionDataset(Dataset):
    def __init__(self, prep_dir: str | Path, split: str = "train") -> None:
        super().__init__()
        self.prep_dir = Path(prep_dir)
        self.records = self._load_records(split=split)
        self.norm_stats = load_json(self.prep_dir / "norm_stats.json")
        slot_stats_path = self.prep_dir / "slot_stats.json"
        self.slot_stats = load_json(slot_stats_path) if slot_stats_path.exists() else None
        owner_vocab_path = self.prep_dir / "owner_vocab.json"
        owner_vocab = load_json(owner_vocab_path) if owner_vocab_path.exists() else {"raw_to_mapped": {}}
        self.raw_to_mapped = {int(raw): int(mapped) for raw, mapped in owner_vocab["raw_to_mapped"].items()}
        self.slot_to_id = (
            {str(slot): int(idx) for slot, idx in self.slot_stats["slot_to_id"].items()}
            if self.slot_stats is not None and "slot_to_id" in self.slot_stats
            else {str(slot): int(idx) for idx, slot in enumerate(self.norm_stats.get("slot_order", []))}
        )
        self.graph_format = graph_format_from_prep(self.prep_dir)
        self.global_mu = float(self.norm_stats["global_mu"])
        self.global_sigma = float(self.norm_stats["global_sigma"])
        self.metadata_cond_dim = int(self.norm_stats["metadata_cond_dim"])
        self.normalization_mode = str(self.norm_stats.get("normalization_mode", "global"))
        self.slot_feature_dim = int(
            self.norm_stats.get(
                "slot_feature_dim",
                0 if self.slot_stats is None else int(self.slot_stats.get("slot_feature_dim", 0)),
            )
        )
        self.row_feature_dim = int(self.norm_stats.get("row_feature_dim", 0))

    def _load_records(self, split: str) -> List[Dict[str, object]]:
        rows = load_jsonl(self.prep_dir / "index.jsonl")
        return [row for row in rows if str(row["split"]) == split]

    def __len__(self) -> int:
        return len(self.records)

    def _common_tensors(self, row: Dict[str, object]) -> tuple[Dict[str, object], Path, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        sample_path = Path(str(row["sample_path"]))
        sample = load_phase2_sample(sample_path)
        layer1 = torch.as_tensor(sample["layer1_fp32"], dtype=torch.float32)
        mask = torch.as_tensor(sample["layer3"], dtype=torch.float32)
        node_mask = (mask.sum(dim=1) > 0).to(torch.float32)
        active_frac = mask.mean(dim=1, keepdim=True)
        x0 = normalize_layer1(
            layer1=layer1,
            mask=mask,
            tensor_slices=sample["tensor_slices"],
            norm_stats=self.norm_stats,
            slot_stats=self.slot_stats,
        )
        cond = torch.as_tensor(sample["metadata_cond"], dtype=torch.float32).unsqueeze(0)
        if cond.shape[-1] != self.metadata_cond_dim:
            raise ValueError(
                f"metadata_cond dim mismatch for run_id={row['run_id']}: "
                f"{cond.shape[-1]} != {self.metadata_cond_dim}"
            )
        return sample, sample_path, x0, mask, node_mask, active_frac, cond

    def _build_homogeneous_item(self, row: Dict[str, object]) -> Data:
        sample, sample_path, x0, mask, node_mask, active_frac, cond = self._common_tensors(row)
        edge_index = torch.load(Path(str(row["edge_index_path"])), map_location="cpu", weights_only=True)
        owner_ids = remap_owner_ids(
            row_owner=torch.as_tensor(sample["row_owner"], dtype=torch.long),
            raw_to_mapped=self.raw_to_mapped,
        )
        slot_ids, slot_features = build_row_slot_assignments(sample=sample, slot_to_id=self.slot_to_id)
        return Data(
            x0=x0,
            edge_index=edge_index.to(torch.long),
            mask=mask,
            node_mask=node_mask,
            active_frac=active_frac,
            owner_ids=owner_ids.to(torch.long),
            slot_ids=slot_ids.to(torch.long),
            slot_features=slot_features.to(torch.float32),
            cond=cond,
            run_id=str(row["run_id"]),
            sample_path=str(sample_path),
            graph_format=GRAPH_FORMAT_HOMOGENEOUS,
            num_nodes=x0.shape[0],
        )

    def _build_rowslot_item(self, row: Dict[str, object]) -> HeteroData:
        sample, sample_path, x0, mask, node_mask, active_frac, cond = self._common_tensors(row)
        row_local_edge_index = torch.as_tensor(sample["row_local_edge_index"], dtype=torch.long)
        row_slot_edge_index = torch.as_tensor(sample["row_slot_edge_index"], dtype=torch.long)
        row_slot_edge_attr = torch.as_tensor(sample["row_slot_edge_attr"], dtype=torch.float32)
        if row_slot_edge_index.numel() == 0:
            slot_contains_edge_index = torch.empty((2, 0), dtype=torch.long)
        else:
            slot_contains_edge_index = torch.stack((row_slot_edge_index[1], row_slot_edge_index[0]), dim=0)
        slot_struct_edge_index = torch.as_tensor(sample["slot_struct_edge_index"], dtype=torch.long)
        slot_struct_edge_type = torch.as_tensor(sample["slot_struct_edge_type"], dtype=torch.long)
        row_features_static = torch.as_tensor(sample["row_features_static"], dtype=torch.float32)
        slot_features = torch.as_tensor(sample["slot_features"], dtype=torch.float32)
        slot_mask = torch.as_tensor(sample["slot_mask"], dtype=torch.float32)
        primary_slot_id = torch.as_tensor(sample.get("row_primary_slot_id"), dtype=torch.long)

        data = HeteroData()
        data["row"].x0 = x0
        data["row"].mask = mask
        data["row"].node_mask = node_mask
        data["row"].active_frac = active_frac
        data["row"].row_features_static = row_features_static
        data["row"].primary_slot_id = primary_slot_id
        data["row"].num_nodes = int(x0.shape[0])

        data["slot"].x = slot_features
        data["slot"].slot_mask = slot_mask
        data["slot"].num_nodes = int(slot_features.shape[0])

        data["row", "local", "row"].edge_index = row_local_edge_index
        data["row", "overlaps", "slot"].edge_index = row_slot_edge_index
        data["row", "overlaps", "slot"].edge_attr = row_slot_edge_attr
        data["slot", "contains", "row"].edge_index = slot_contains_edge_index
        data["slot", "contains", "row"].edge_attr = row_slot_edge_attr
        data["slot", "struct", "slot"].edge_index = slot_struct_edge_index
        data["slot", "struct", "slot"].edge_type = slot_struct_edge_type

        data.cond = cond
        data.run_id = str(row["run_id"])
        data.sample_path = str(sample_path)
        data.graph_format = GRAPH_FORMAT_ROWSLOT_HETERO
        return data

    def _build_rowslotlayer_item(self, row: Dict[str, object]) -> HeteroData:
        sample, sample_path, x0, mask, node_mask, active_frac, cond = self._common_tensors(row)
        row_local_edge_index = torch.as_tensor(sample["row_local_edge_index"], dtype=torch.long)
        row_slot_edge_index = torch.as_tensor(sample["row_slot_edge_index"], dtype=torch.long)
        row_slot_edge_attr = torch.as_tensor(sample["row_slot_edge_attr"], dtype=torch.float32)
        if row_slot_edge_index.numel() == 0:
            slot_contains_edge_index = torch.empty((2, 0), dtype=torch.long)
        else:
            slot_contains_edge_index = torch.stack((row_slot_edge_index[1], row_slot_edge_index[0]), dim=0)
        slot_struct_edge_index = torch.as_tensor(sample["slot_struct_edge_index"], dtype=torch.long)
        slot_struct_edge_type = torch.as_tensor(sample["slot_struct_edge_type"], dtype=torch.long)
        slot_layer_edge_index = torch.as_tensor(sample["slot_layer_edge_index"], dtype=torch.long)
        slot_layer_edge_type = torch.as_tensor(sample["slot_layer_edge_type"], dtype=torch.long)
        if slot_layer_edge_index.numel() == 0:
            layer_has_slot_edge_index = torch.empty((2, 0), dtype=torch.long)
        else:
            layer_has_slot_edge_index = torch.stack((slot_layer_edge_index[1], slot_layer_edge_index[0]), dim=0)
        layer_struct_edge_index = torch.as_tensor(sample["layer_struct_edge_index"], dtype=torch.long)
        layer_struct_edge_type = torch.as_tensor(sample["layer_struct_edge_type"], dtype=torch.long)
        row_features_static = torch.as_tensor(sample["row_features_static"], dtype=torch.float32)
        slot_features = torch.as_tensor(sample["slot_features"], dtype=torch.float32)
        slot_mask = torch.as_tensor(sample["slot_mask"], dtype=torch.float32)
        layer_features = torch.as_tensor(sample["layer_features"], dtype=torch.float32)
        layer_mask = torch.as_tensor(sample["layer_mask"], dtype=torch.float32)
        primary_slot_id = torch.as_tensor(sample.get("row_primary_slot_id"), dtype=torch.long)

        data = HeteroData()
        data["row"].x0 = x0
        data["row"].mask = mask
        data["row"].node_mask = node_mask
        data["row"].active_frac = active_frac
        data["row"].row_features_static = row_features_static
        data["row"].primary_slot_id = primary_slot_id
        data["row"].num_nodes = int(x0.shape[0])

        data["slot"].x = slot_features
        data["slot"].slot_mask = slot_mask
        data["slot"].num_nodes = int(slot_features.shape[0])

        data["layer"].x = layer_features
        data["layer"].layer_mask = layer_mask
        data["layer"].num_nodes = int(layer_features.shape[0])

        data["row", "local", "row"].edge_index = row_local_edge_index
        data["row", "overlaps", "slot"].edge_index = row_slot_edge_index
        data["row", "overlaps", "slot"].edge_attr = row_slot_edge_attr
        data["slot", "contains", "row"].edge_index = slot_contains_edge_index
        data["slot", "contains", "row"].edge_attr = row_slot_edge_attr
        data["slot", "struct", "slot"].edge_index = slot_struct_edge_index
        data["slot", "struct", "slot"].edge_type = slot_struct_edge_type
        data["slot", "belongs_to", "layer"].edge_index = slot_layer_edge_index
        data["slot", "belongs_to", "layer"].edge_type = slot_layer_edge_type
        data["layer", "has_slot", "slot"].edge_index = layer_has_slot_edge_index
        data["layer", "has_slot", "slot"].edge_type = slot_layer_edge_type
        data["layer", "forward", "layer"].edge_index = layer_struct_edge_index
        data["layer", "forward", "layer"].edge_type = layer_struct_edge_type

        data.cond = cond
        data.run_id = str(row["run_id"])
        data.sample_path = str(sample_path)
        data.graph_format = GRAPH_FORMAT_ROWSLOTLAYER_TRIPARTITE
        return data

    def __getitem__(self, index: int):
        row = self.records[index]
        if self.graph_format == GRAPH_FORMAT_ROWSLOTLAYER_TRIPARTITE:
            return self._build_rowslotlayer_item(row)
        if self.graph_format == GRAPH_FORMAT_ROWSLOT_HETERO:
            return self._build_rowslot_item(row)
        return self._build_homogeneous_item(row)
