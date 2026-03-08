from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path

import torch

from phase3.eval import active_tensor_stats, nearest_neighbor_summary, select_eval_records, state_dict_stats


def test_active_tensor_stats_only_counts_masked_entries() -> None:
    tensor = torch.tensor([[1.0, 2.0], [3.0, 100.0]], dtype=torch.float32)
    mask = torch.tensor([[1.0, 0.0], [1.0, 0.0]], dtype=torch.float32)
    stats = active_tensor_stats(tensor, mask)
    assert stats["count"] == 2
    assert stats["mean"] == 2.0
    assert stats["abs_max"] == 3.0


def test_state_dict_stats_tracks_each_tensor() -> None:
    stats = state_dict_stats(
        OrderedDict(
            {
                "layer.weight": torch.tensor([[1.0, -1.0], [3.0, -3.0]], dtype=torch.float32),
                "layer.bias": torch.tensor([0.5, -0.5], dtype=torch.float32),
            }
        )
    )
    assert set(stats.keys()) == {"layer.weight", "layer.bias"}
    assert stats["layer.weight"]["numel"] == 4
    assert stats["layer.bias"]["abs_mean"] == 0.5


def test_nearest_neighbor_summary_picks_highest_similarity() -> None:
    query = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32)
    summary = nearest_neighbor_summary(
        query=query,
        candidates=[
            ("run_a", torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32)),
            ("run_b", torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32)),
        ],
    )
    assert summary["nearest_run_id"] == "run_b"
    assert summary["candidate_count"] == 2
    assert summary["nearest_cosine_similarity"] == 1.0


def test_select_eval_records_prefers_val_split(tmp_path: Path) -> None:
    prep_dir = tmp_path / "prep"
    prep_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        {"run_id": "run_000000", "sample_path": "a.pt", "split": "train"},
        {"run_id": "run_000001", "sample_path": "b.pt", "split": "val"},
        {"run_id": "run_000002", "sample_path": "c.pt", "split": "val"},
    ]
    with (prep_dir / "index.jsonl").open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")

    selected = select_eval_records(prep_dir=prep_dir, sample_paths=None, num_eval_samples=1)
    assert len(selected) == 1
    assert selected[0]["run_id"] == "run_000001"

    explicit = select_eval_records(prep_dir=prep_dir, sample_paths=["c.pt"], num_eval_samples=1)
    assert len(explicit) == 1
    assert explicit[0]["run_id"] == "run_000002"
