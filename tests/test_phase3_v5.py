from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch
from torch.optim import AdamW
from torch_geometric.loader import DataLoader

from phase3.dataset import GraphDiffusionDataset
from phase3.model import build_denoiser
from phase3.prepare import run_audit, run_build, run_smoke
from phase3.sample import build_sampling_tensors, sample_with_ema
from phase3.schedule import DiffusionSchedule
from phase3.train import ModelEma, compute_batch_metrics, make_lr_scheduler, save_checkpoint
from phase3.utils import GRAPH_FORMAT_ROWSLOTLAYER_TRIPARTITE, load_json


MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "phase2_graph_tensor_dataset_v3.py"
SPEC = importlib.util.spec_from_file_location("phase2_graph_tensor_dataset_v3", MODULE_PATH)
phase2_v3 = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
sys.modules["phase2_graph_tensor_dataset_v3"] = phase2_v3
SPEC.loader.exec_module(phase2_v3)

PHASE1_DIR = Path("artifacts/phase1_model_zoo/cnn_pilot_200")


def _build_phase2_v3_subset(tmp_path: Path) -> Path:
    out_dir = tmp_path / "phase2_v3_subset"
    manifest_path = out_dir / "schema_manifest.json"
    phase2_v3.run_scan(
        argparse.Namespace(
            phase1_dir=str(PHASE1_DIR),
            output_dir=str(out_dir),
            manifest_path=str(manifest_path),
            limit=8,
            rows=256,
            cols=13363,
        )
    )
    phase2_v3.run_overlap_audit(
        argparse.Namespace(
            phase1_dir=str(PHASE1_DIR),
            output_dir=str(out_dir),
            manifest_path=str(manifest_path),
            limit=8,
            progress_every=100,
        )
    )
    phase2_v3.run_build(
        argparse.Namespace(
            phase1_dir=str(PHASE1_DIR),
            output_dir=str(out_dir),
            manifest_path=str(manifest_path),
            limit=8,
            include_fp16=True,
            overwrite=True,
            progress_every=100,
        )
    )
    return out_dir


def _build_prep_v5(tmp_path: Path) -> Path:
    phase2_dir = _build_phase2_v3_subset(tmp_path)
    output_root = tmp_path / "phase3_v5_out"
    run_build(
        argparse.Namespace(
            phase2_dir=str(phase2_dir),
            output_root=str(output_root),
            limit=None,
            split_seed=17,
            val_fraction=0.1,
            normalization_mode="per_slot",
        )
    )
    return output_root / "prep"


def test_rowslotlayer_prep_pipeline_and_smoke(tmp_path: Path) -> None:
    phase2_dir = _build_phase2_v3_subset(tmp_path)
    audit = run_audit(argparse.Namespace(phase2_dir=str(phase2_dir), limit=8))
    assert audit["graph_format"] == GRAPH_FORMAT_ROWSLOTLAYER_TRIPARTITE
    assert audit["metadata_cond_dims"] == [17]
    assert audit["overlap_audit_passed"] is True
    assert audit["layer_counts"] == [5]
    assert audit["layer_feature_dims"] == [9]

    prep_dir = _build_prep_v5(tmp_path)
    prep_metadata = load_json(prep_dir / "prep_metadata.json")
    norm_stats = load_json(prep_dir / "norm_stats.json")
    assert prep_metadata["graph_format"] == GRAPH_FORMAT_ROWSLOTLAYER_TRIPARTITE
    assert norm_stats["slot_feature_dim"] == 9
    assert norm_stats["row_feature_dim"] == 3
    assert norm_stats["layer_feature_dim"] == 9
    assert prep_metadata["num_layers"] == 5

    smoke = run_smoke(argparse.Namespace(prep_dir=str(prep_dir)))
    assert smoke["graph_format"] == GRAPH_FORMAT_ROWSLOTLAYER_TRIPARTITE
    assert smoke["row_x0_shape"] == [256, 13363]
    assert smoke["slot_x_shape"] == [10, 9]
    assert smoke["layer_x_shape"] == [5, 9]


def test_rowslotlayer_dataset_returns_heterodata(tmp_path: Path) -> None:
    prep_dir = _build_prep_v5(tmp_path)
    dataset = GraphDiffusionDataset(prep_dir=prep_dir, split="train")
    item = dataset[0]
    assert dataset.graph_format == GRAPH_FORMAT_ROWSLOTLAYER_TRIPARTITE
    assert set(item.node_types) == {"row", "slot", "layer"}
    assert tuple(item["row"].x0.shape) == (256, 13363)
    assert tuple(item["slot"].x.shape) == (10, 9)
    assert tuple(item["layer"].x.shape) == (5, 9)
    assert tuple(item["slot", "belongs_to", "layer"].edge_index.shape)[0] == 2


def test_rowslotlayer_model_forward_optimizer_and_checkpoint(tmp_path: Path) -> None:
    prep_dir = _build_prep_v5(tmp_path)
    dataset = GraphDiffusionDataset(prep_dir=prep_dir, split="train")
    batch = next(iter(DataLoader(dataset, batch_size=2, shuffle=False)))
    model_config = {
        "model_kind": "rowslotlayer_tripartite",
        "cond_dim": 17,
        "slot_feature_dim": 9,
        "row_feature_dim": 3,
        "layer_feature_dim": 9,
    }
    model = build_denoiser(model_config)
    schedule = DiffusionSchedule()
    optimizer = AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    loss, x0_recon, _ = compute_batch_metrics(
        model=model,
        schedule=schedule,
        batch=batch,
        device=torch.device("cpu"),
        objective="pred_v",
        x0_loss_weight=0.0,
        loss_reduction="entry_mean",
    )
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss)
    assert torch.isfinite(x0_recon)

    scheduler = make_lr_scheduler(optimizer=optimizer, total_steps=2, warmup_steps=1, min_lr_ratio=0.1)
    ema = ModelEma(model, decay=0.9999)
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_path = save_checkpoint(
        checkpoint_dir=checkpoint_dir,
        epoch=1,
        global_step=1,
        model=model,
        ema=ema,
        optimizer=optimizer,
        scheduler=scheduler,
        prep_dir=prep_dir,
        model_config=model_config,
        schedule_timesteps=1000,
        objective="pred_v",
        x0_loss_weight=0.0,
        loss_reduction="entry_mean",
        slot_weight_config={},
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    assert checkpoint["model_config"]["model_kind"] == "rowslotlayer_tripartite"
    assert checkpoint["model_config"]["layer_feature_dim"] == 9


def test_rowslotlayer_sampler_preserves_inactive_entries(tmp_path: Path) -> None:
    prep_dir = _build_prep_v5(tmp_path)
    first_row = [json.loads(line) for line in (prep_dir / "index.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()][0]
    tensors = build_sampling_tensors(
        prep_dir=prep_dir,
        sample_path=Path(str(first_row["sample_path"])),
        device=torch.device("cpu"),
    )
    model = build_denoiser(
        {
            "model_kind": "rowslotlayer_tripartite",
            "cond_dim": 17,
            "slot_feature_dim": 9,
            "row_feature_dim": 3,
            "layer_feature_dim": 9,
        }
    )
    schedule = DiffusionSchedule()
    generated = sample_with_ema(model=model, schedule=schedule, tensors=tensors, objective="pred_v", num_steps_override=4)
    inactive = generated * (1.0 - tensors["mask"])
    assert float(inactive.abs().max().item()) == 0.0
