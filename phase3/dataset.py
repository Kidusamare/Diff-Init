from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data

from .utils import (
    build_row_slot_assignments,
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
        owner_vocab = load_json(self.prep_dir / "owner_vocab.json")
        self.raw_to_mapped = {int(raw): int(mapped) for raw, mapped in owner_vocab["raw_to_mapped"].items()}
        self.slot_to_id = (
            {str(slot): int(idx) for slot, idx in self.slot_stats["slot_to_id"].items()}
            if self.slot_stats is not None
            else {str(slot): int(idx) for idx, slot in enumerate(self.norm_stats.get("slot_order", []))}
        )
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

    def _load_records(self, split: str) -> List[Dict[str, object]]:
        rows = load_jsonl(self.prep_dir / "index.jsonl")
        return [row for row in rows if str(row["split"]) == split]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Data:
        row = self.records[index]
        sample_path = Path(str(row["sample_path"]))
        sample = load_phase2_sample(sample_path)
        edge_index = torch.load(Path(str(row["edge_index_path"])), map_location="cpu", weights_only=True)

        layer1 = torch.as_tensor(sample["layer1_fp32"], dtype=torch.float32)
        mask = torch.as_tensor(sample["layer3"], dtype=torch.float32)
        node_mask = (mask.sum(dim=1) > 0).to(torch.float32)
        active_frac = mask.mean(dim=1, keepdim=True)
        owner_ids = remap_owner_ids(
            row_owner=torch.as_tensor(sample["row_owner"], dtype=torch.long),
            raw_to_mapped=self.raw_to_mapped,
        )
        slot_ids, slot_features = build_row_slot_assignments(sample=sample, slot_to_id=self.slot_to_id)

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
            num_nodes=x0.shape[0],
        )
