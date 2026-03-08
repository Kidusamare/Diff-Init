from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.optim import AdamW
from torch_geometric.loader import DataLoader

from phase3.dataset import GraphDiffusionDataset
from phase3.model import GraphDiffusionDenoiser
from phase3.prepare import run_audit, run_build, run_smoke
from phase3.sample import build_sampling_tensors, sample_with_ema
from phase3.schedule import DiffusionSchedule, cosine_beta_schedule
from phase3.train import build_slot_loss_weights, compute_batch_metrics, masked_eps_mse_loss, slot_balanced_mse_loss
from phase3.utils import denormalize_layer1, load_json, load_jsonl, normalize_layer1


PHASE2_DIR = Path("artifacts/phase2_graph_tensors/cnn_v1")


def _build_phase2_subset(tmp_path: Path) -> Path:
    source_rows = load_jsonl(PHASE2_DIR / "index.jsonl")
    selected = []
    seen = {2: 0, 3: 0}
    for row in source_rows:
        sample = torch.load(Path(str(row["sample_path"])), map_location="cpu", weights_only=False)
        num_blocks = int(sample["metadata_raw"]["num_conv_blocks"])
        if seen[num_blocks] < 4:
            selected.append(row)
            seen[num_blocks] += 1
        if seen[2] >= 4 and seen[3] >= 4:
            break
    subset_dir = tmp_path / "phase2_subset"
    subset_dir.mkdir(parents=True, exist_ok=True)
    with (subset_dir / "index.jsonl").open("w", encoding="utf-8") as fh:
        for row in selected:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    return subset_dir


def _build_prep_subset(tmp_path: Path) -> Path:
    phase2_subset = _build_phase2_subset(tmp_path)
    output_root = tmp_path / "phase3_out"
    args = argparse.Namespace(
        phase2_dir=str(phase2_subset),
        output_root=str(output_root),
        limit=None,
        split_seed=17,
        val_fraction=0.1,
    )
    run_build(args)
    return output_root / "prep"


def test_cosine_schedule_monotonic() -> None:
    betas = cosine_beta_schedule(1000)
    assert betas.shape == (1000,)
    assert torch.all(betas > 0)
    assert float(betas.max().item()) <= 0.999


def test_prep_pipeline_detects_metadata_dim_and_owner_vocab(tmp_path: Path) -> None:
    phase2_subset = _build_phase2_subset(tmp_path)
    audit = run_audit(argparse.Namespace(phase2_dir=str(phase2_subset), limit=8))
    assert audit["metadata_cond_dims"] == [17]

    prep_dir = _build_prep_subset(tmp_path)
    norm_stats = load_json(prep_dir / "norm_stats.json")
    owner_vocab = load_json(prep_dir / "owner_vocab.json")
    slot_stats = load_json(prep_dir / "slot_stats.json")
    assert norm_stats["metadata_cond_dim"] == 17
    assert norm_stats["normalization_mode"] == "per_slot"
    assert owner_vocab["raw_values"] == [2, 4, 6]
    assert owner_vocab["raw_to_mapped"] == {"2": 0, "4": 1, "6": 2}
    assert slot_stats["slot_feature_dim"] == 5
    assert slot_stats["slot_order"][:2] == ["conv0.weight", "conv0.bias"]


def test_sparse_edge_builder_outputs_low_density_graph(tmp_path: Path) -> None:
    prep_dir = _build_prep_subset(tmp_path)
    first_row = load_jsonl(prep_dir / "index.jsonl")[0]
    edge_index = torch.load(Path(str(first_row["edge_index_path"])), map_location="cpu", weights_only=True)
    assert edge_index.shape[0] == 2
    assert edge_index.shape[1] > 0
    density = float(edge_index.shape[1]) / float(256 * 256)
    assert density < 0.2
    assert torch.equal(edge_index, torch.unique(edge_index, dim=1))


def test_dataset_fields_shapes_and_dtypes(tmp_path: Path) -> None:
    prep_dir = _build_prep_subset(tmp_path)
    dataset = GraphDiffusionDataset(prep_dir=prep_dir, split="train")
    item = dataset[0]
    assert tuple(item.x0.shape) == (256, 13363)
    assert tuple(item.mask.shape) == (256, 13363)
    assert tuple(item.edge_index.shape)[0] == 2
    assert tuple(item.cond.shape) == (1, 17)
    assert item.owner_ids.dtype == torch.long
    assert item.slot_ids.dtype == torch.long
    assert item.active_frac.dtype == torch.float32
    assert item.slot_features.dtype == torch.float32
    assert tuple(item.slot_features.shape) == (256, 5)
    smoke = run_smoke(argparse.Namespace(prep_dir=str(prep_dir)))
    assert smoke["cond_shape"] == [1, 17]
    assert smoke["slot_features_shape"] == [256, 5]
    assert smoke["normalization_mode"] == "per_slot"


def test_per_slot_normalization_roundtrip(tmp_path: Path) -> None:
    prep_dir = _build_prep_subset(tmp_path)
    dataset = GraphDiffusionDataset(prep_dir=prep_dir, split="train")
    item = dataset[0]
    sample = torch.load(Path(str(dataset.records[0]["sample_path"])), map_location="cpu", weights_only=False)
    restored = denormalize_layer1(
        normalized_layer1=item.x0,
        mask=item.mask,
        tensor_slices=sample["tensor_slices"],
        norm_stats=dataset.norm_stats,
        slot_stats=dataset.slot_stats,
    )
    renormalized = normalize_layer1(
        layer1=restored,
        mask=item.mask,
        tensor_slices=sample["tensor_slices"],
        norm_stats=dataset.norm_stats,
        slot_stats=dataset.slot_stats,
    )
    assert torch.allclose(item.x0, renormalized, atol=1e-5)


def test_model_forward_shape(tmp_path: Path) -> None:
    prep_dir = _build_prep_subset(tmp_path)
    dataset = GraphDiffusionDataset(prep_dir=prep_dir, split="train")
    batch = next(iter(DataLoader(dataset, batch_size=2, shuffle=False)))
    model = GraphDiffusionDenoiser(num_owners=3, num_slots=10, cond_dim=17, slot_feature_dim=5)
    schedule = DiffusionSchedule()
    loss, x0_recon, _ = compute_batch_metrics(
        model=model,
        schedule=schedule,
        batch=batch,
        device=torch.device("cpu"),
        objective="pred_v",
    )
    assert torch.isfinite(loss)
    assert torch.isfinite(x0_recon)


def test_masked_loss_ignores_inactive_cells() -> None:
    eps = torch.ones((2, 2), dtype=torch.float32)
    eps_hat = torch.ones((2, 2), dtype=torch.float32)
    mask = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
    assert float(masked_eps_mse_loss(eps_hat, eps, mask).item()) == 0.0


def test_slot_balanced_loss_prevents_large_slot_domination() -> None:
    prediction = torch.tensor(
        [
            [1.0, 1.0, 1.0, 1.0],
            [2.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    target = torch.zeros_like(prediction)
    mask = torch.tensor(
        [
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    slot_ids = torch.tensor([0, 1], dtype=torch.long)
    graph_batch = torch.zeros((2,), dtype=torch.long)

    entry_mean = masked_eps_mse_loss(prediction, target, mask)
    slot_mean = slot_balanced_mse_loss(
        prediction=prediction,
        target=target,
        mask=mask,
        slot_ids=slot_ids,
        graph_batch=graph_batch,
        num_slots=2,
    )
    slot_weights, _ = build_slot_loss_weights(
        slot_order=["fc0.weight", "fc1.bias"],
        bias_slot_weight=1.25,
        fc1_weight_slot_weight=2.0,
        fc1_bias_slot_weight=2.5,
    )
    weighted_slot_mean = slot_balanced_mse_loss(
        prediction=prediction,
        target=target,
        mask=mask,
        slot_ids=slot_ids,
        graph_batch=graph_batch,
        num_slots=2,
        slot_weights=slot_weights,
    )

    assert torch.isclose(entry_mean, torch.tensor(1.6, dtype=torch.float32))
    assert torch.isclose(slot_mean, torch.tensor(2.5, dtype=torch.float32))
    assert float(weighted_slot_mean.item()) > float(slot_mean.item())


def test_one_optimizer_step_is_finite(tmp_path: Path) -> None:
    prep_dir = _build_prep_subset(tmp_path)
    dataset = GraphDiffusionDataset(prep_dir=prep_dir, split="train")
    batch = next(iter(DataLoader(dataset, batch_size=1, shuffle=False)))
    model = GraphDiffusionDenoiser(num_owners=3, num_slots=10, cond_dim=17, slot_feature_dim=5)
    schedule = DiffusionSchedule()
    optimizer = AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    loss, _, _ = compute_batch_metrics(
        model=model,
        schedule=schedule,
        batch=batch,
        device=torch.device("cpu"),
        objective="pred_v",
        x0_loss_weight=0.1,
    )
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss)


def test_sampler_preserves_inactive_entries(tmp_path: Path) -> None:
    prep_dir = _build_prep_subset(tmp_path)
    first_row = load_jsonl(prep_dir / "index.jsonl")[0]
    tensors = build_sampling_tensors(
        prep_dir=prep_dir,
        sample_path=Path(str(first_row["sample_path"])),
        device=torch.device("cpu"),
    )
    model = GraphDiffusionDenoiser(num_owners=3, num_slots=10, cond_dim=17, slot_feature_dim=5)
    schedule = DiffusionSchedule()
    generated = sample_with_ema(model=model, schedule=schedule, tensors=tensors, objective="pred_v", num_steps_override=4)
    inactive = generated * (1.0 - tensors["mask"])
    assert float(inactive.abs().max().item()) == 0.0
