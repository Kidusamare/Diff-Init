from __future__ import annotations

import argparse
import copy
import json
import math
import os
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List, Mapping, Sequence

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data.distributed import DistributedSampler
from torch_geometric.loader import DataLoader

from .dataset import GraphDiffusionDataset
from .model import build_denoiser
from .schedule import DiffusionSchedule
from .utils import DEFAULT_OUTPUT_ROOT, build_phase3_path, ensure_dir, load_json, seed_everything, timestamp_iso


def masked_eps_mse_loss(eps_hat: torch.Tensor, eps: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    residual = (eps_hat - eps) * mask
    denom = mask.sum().clamp_min(1.0)
    return residual.pow(2).sum() / denom


def masked_x0_recon_loss(x0_hat: torch.Tensor, x0: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    residual = (x0_hat - x0) * mask
    denom = mask.sum().clamp_min(1.0)
    return residual.pow(2).sum() / denom


def slot_balanced_mse_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    slot_ids: torch.Tensor,
    graph_batch: torch.Tensor,
    num_slots: int,
    slot_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    residual_sq = ((prediction - target) * mask).pow(2)
    row_num = residual_sq.sum(dim=1)
    row_denom = mask.sum(dim=1)
    active_rows = row_denom > 0
    if not bool(active_rows.any().item()):
        return residual_sq.sum() * 0.0

    slot_index = graph_batch.to(torch.long) * int(num_slots) + slot_ids.to(torch.long)
    num_graphs = int(graph_batch.max().item()) + 1 if graph_batch.numel() > 0 else 1
    slot_count = max(1, num_graphs * int(num_slots))

    slot_num = torch.zeros((slot_count,), dtype=row_num.dtype, device=row_num.device)
    slot_denom = torch.zeros((slot_count,), dtype=row_denom.dtype, device=row_denom.device)
    slot_num.index_add_(0, slot_index[active_rows], row_num[active_rows])
    slot_denom.index_add_(0, slot_index[active_rows], row_denom[active_rows])

    active_slots = slot_denom > 0
    if not bool(active_slots.any().item()):
        return residual_sq.sum() * 0.0

    slot_loss = torch.zeros_like(slot_num)
    slot_loss[active_slots] = slot_num[active_slots] / slot_denom[active_slots]

    if slot_weights is None:
        return slot_loss[active_slots].mean()

    expanded_weights = slot_weights.to(device=slot_loss.device, dtype=slot_loss.dtype).repeat(num_graphs)
    active_weights = expanded_weights[active_slots]
    return (slot_loss[active_slots] * active_weights).sum() / active_weights.sum().clamp_min(1e-8)


def predict_model_target(
    schedule: DiffusionSchedule,
    objective: str,
    x0: torch.Tensor,
    noise: torch.Tensor,
    t: torch.Tensor,
) -> torch.Tensor:
    if objective == "pred_noise":
        return noise
    if objective == "pred_v":
        return schedule.predict_v(x_start=x0, t=t, noise=noise)
    raise ValueError(f"unsupported objective: {objective}")


def model_output_to_eps_and_x0(
    schedule: DiffusionSchedule,
    objective: str,
    xt: torch.Tensor,
    t: torch.Tensor,
    model_output: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if objective == "pred_noise":
        eps_hat = model_output
        x0_hat = schedule.predict_x0_from_eps(xt, t, eps_hat)
    elif objective == "pred_v":
        eps_hat = schedule.predict_eps_from_v(xt, t, model_output)
        x0_hat = schedule.predict_x0_from_v(xt, t, model_output)
    else:
        raise ValueError(f"unsupported objective: {objective}")
    return eps_hat * mask, x0_hat * mask


class ModelEma:
    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = float(decay)
        self.ema_model = copy.deepcopy(model).eval()
        for param in self.ema_model.parameters():
            param.requires_grad_(False)

    def to(self, device: torch.device) -> None:
        self.ema_model.to(device)

    def state_dict(self) -> Dict[str, object]:
        return {
            "decay": self.decay,
            "model": self.ema_model.state_dict(),
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        self.decay = float(state["decay"])
        self.ema_model.load_state_dict(state["model"])

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        source = unwrap_model(model)
        for ema_param, param in zip(self.ema_model.parameters(), source.parameters()):
            ema_param.data.mul_(self.decay).add_(param.data, alpha=1.0 - self.decay)
        for ema_buffer, buffer in zip(self.ema_model.buffers(), source.buffers()):
            ema_buffer.copy_(buffer)


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, DDP) else model


def is_dist_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def is_main_process() -> bool:
    return not is_dist_initialized() or dist.get_rank() == 0


def reduce_scalar(value: float, device: torch.device) -> float:
    if not is_dist_initialized():
        return float(value)
    tensor = torch.tensor([value], dtype=torch.float64, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    tensor /= dist.get_world_size()
    return float(tensor.item())


def init_distributed() -> tuple[int, int, int]:
    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        return 0, 1, 0
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(backend=backend)
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    return rank, world_size, local_rank


def cleanup_distributed() -> None:
    if is_dist_initialized():
        dist.destroy_process_group()


def make_lr_scheduler(optimizer: torch.optim.Optimizer, total_steps: int, warmup_steps: int, min_lr_ratio: float) -> LambdaLR:
    def lr_lambda(step: int) -> float:
        if total_steps <= 0:
            return 1.0
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        if total_steps == warmup_steps:
            return min_lr_ratio
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


def build_dataloaders(
    prep_dir: Path,
    batch_per_gpu: int,
    num_workers: int,
    world_size: int,
    rank: int,
) -> tuple[GraphDiffusionDataset, GraphDiffusionDataset, DataLoader, DataLoader, DistributedSampler | None, DistributedSampler | None]:
    train_dataset = GraphDiffusionDataset(prep_dir=prep_dir, split="train")
    val_dataset = GraphDiffusionDataset(prep_dir=prep_dir, split="val")
    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True) if world_size > 1 else None
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False) if world_size > 1 else None

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_per_gpu,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_per_gpu,
        shuffle=False,
        sampler=val_sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_dataset, val_dataset, train_loader, val_loader, train_sampler, val_sampler


def model_config_from_prep(prep_dir: Path) -> Dict[str, int]:
    norm_stats = load_json(prep_dir / "norm_stats.json")
    prep_metadata_path = prep_dir / "prep_metadata.json"
    prep_metadata = load_json(prep_metadata_path) if prep_metadata_path.exists() else {}
    graph_format = str(prep_metadata.get("graph_format", norm_stats.get("graph_format", "homogeneous")))
    if graph_format == "rowslotlayer_tripartite":
        return {
            "model_kind": "rowslotlayer_tripartite",
            "cond_dim": int(norm_stats["metadata_cond_dim"]),
            "slot_feature_dim": int(norm_stats.get("slot_feature_dim", 0)),
            "row_feature_dim": int(norm_stats.get("row_feature_dim", 0)),
            "layer_feature_dim": int(norm_stats.get("layer_feature_dim", 0)),
        }
    if graph_format == "rowslot_hetero":
        return {
            "model_kind": "rowslot_hetero",
            "cond_dim": int(norm_stats["metadata_cond_dim"]),
            "slot_feature_dim": int(norm_stats.get("slot_feature_dim", 0)),
            "row_feature_dim": int(norm_stats.get("row_feature_dim", 0)),
        }

    owner_vocab = load_json(prep_dir / "owner_vocab.json")
    config: Dict[str, int | str] = {
        "model_kind": "homogeneous",
        "num_owners": len(owner_vocab["raw_to_mapped"]),
        "cond_dim": int(norm_stats["metadata_cond_dim"]),
        "slot_feature_dim": int(norm_stats.get("slot_feature_dim", 0)),
    }
    slot_stats_path = prep_dir / "slot_stats.json"
    if slot_stats_path.exists():
        slot_stats = load_json(slot_stats_path)
        config["num_slots"] = len(slot_stats["slot_order"])
    return config  # type: ignore[return-value]


def move_batch_to_device(batch, device: torch.device):
    return batch.to(device)


def is_hetero_batch(batch) -> bool:
    return hasattr(batch, "node_types") and "row" in batch.node_types and "slot" in batch.node_types


def compute_batch_metrics(
    model: nn.Module,
    schedule: DiffusionSchedule,
    batch,
    device: torch.device,
    objective: str = "pred_noise",
    x0_loss_weight: float = 0.0,
    loss_reduction: str = "entry_mean",
    num_slots: int | None = None,
    slot_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch = move_batch_to_device(batch, device)
    if is_hetero_batch(batch):
        row_store = batch["row"]
        slot_store = batch["slot"]
        x0 = row_store.x0
        mask = row_store.mask
        node_mask = row_store.node_mask
        row_features_static = row_store.row_features_static
        slot_features = slot_store.x
        slot_mask = slot_store.slot_mask
        cond = batch.cond
        row_batch = (
            row_store.batch
            if getattr(row_store, "batch", None) is not None
            else torch.zeros((x0.shape[0],), dtype=torch.long, device=device)
        )
        slot_batch = (
            slot_store.batch
            if getattr(slot_store, "batch", None) is not None
            else torch.zeros((slot_features.shape[0],), dtype=torch.long, device=device)
        )
        edge_index_dict = {edge_type: batch[edge_type].edge_index for edge_type in batch.edge_types}
        edge_attr_dict = {
            edge_type: batch[edge_type].edge_attr
            for edge_type in batch.edge_types
            if hasattr(batch[edge_type], "edge_attr")
        }

        num_graphs = int(cond.shape[0])
        t_graph = schedule.sample_graph_timesteps(batch_size=num_graphs, device=device)
        t_row = t_graph[row_batch]
        noise = torch.randn_like(x0) * mask
        xt = schedule.q_sample(x_start=x0, t=t_row, noise=noise, mask=mask)
        if "layer" in batch.node_types:
            layer_store = batch["layer"]
            layer_features = layer_store.x
            layer_mask = layer_store.layer_mask
            layer_batch = (
                layer_store.batch
                if getattr(layer_store, "batch", None) is not None
                else torch.zeros((layer_features.shape[0],), dtype=torch.long, device=device)
            )
            eps_hat = model(
                xt=xt,
                t=t_graph,
                edge_index_dict=edge_index_dict,
                edge_attr_dict=edge_attr_dict,
                mask=mask,
                node_mask=node_mask,
                row_features_static=row_features_static,
                slot_features=slot_features,
                slot_mask=slot_mask,
                layer_features=layer_features,
                layer_mask=layer_mask,
                cond=cond,
                row_batch=row_batch,
                slot_batch=slot_batch,
                layer_batch=layer_batch,
            )
        else:
            eps_hat = model(
                xt=xt,
                t=t_graph,
                edge_index_dict=edge_index_dict,
                edge_attr_dict=edge_attr_dict,
                mask=mask,
                node_mask=node_mask,
                row_features_static=row_features_static,
                slot_features=slot_features,
                slot_mask=slot_mask,
                cond=cond,
                row_batch=row_batch,
                slot_batch=slot_batch,
            )
        target = predict_model_target(schedule=schedule, objective=objective, x0=x0, noise=noise, t=t_row)
        _eps_hat, x0_hat = model_output_to_eps_and_x0(
            schedule=schedule,
            objective=objective,
            xt=xt,
            t=t_row,
            model_output=eps_hat,
            mask=mask,
        )
        if loss_reduction == "slot_balanced" and hasattr(row_store, "primary_slot_id"):
            slot_ids = row_store.primary_slot_id
            effective_num_slots = int(num_slots) if num_slots is not None else int(slot_ids.max().item()) + 1
            primary_loss = slot_balanced_mse_loss(
                prediction=eps_hat,
                target=target,
                mask=mask,
                slot_ids=slot_ids,
                graph_batch=row_batch,
                num_slots=effective_num_slots,
                slot_weights=slot_weights,
            )
            x0_recon = slot_balanced_mse_loss(
                prediction=x0_hat,
                target=x0,
                mask=mask,
                slot_ids=slot_ids,
                graph_batch=row_batch,
                num_slots=effective_num_slots,
                slot_weights=slot_weights,
            )
        else:
            primary_loss = masked_eps_mse_loss(eps_hat=eps_hat, eps=target, mask=mask)
            x0_recon = masked_x0_recon_loss(x0_hat=x0_hat, x0=x0, mask=mask)
    else:
        x0 = batch.x0
        mask = batch.mask
        node_mask = batch.node_mask
        owner_ids = batch.owner_ids
        slot_ids = getattr(batch, "slot_ids", None)
        active_frac = batch.active_frac
        slot_features = getattr(batch, "slot_features", None)
        edge_index = batch.edge_index
        cond = batch.cond
        graph_batch = batch.batch if getattr(batch, "batch", None) is not None else torch.zeros((x0.shape[0],), dtype=torch.long, device=device)

        num_graphs = int(cond.shape[0])
        t_graph = schedule.sample_graph_timesteps(batch_size=num_graphs, device=device)
        t_node = t_graph[graph_batch]
        noise = torch.randn_like(x0) * mask
        xt = schedule.q_sample(x_start=x0, t=t_node, noise=noise, mask=mask)
        eps_hat = model(
            xt=xt,
            t=t_graph,
            edge_index=edge_index,
            mask=mask,
            node_mask=node_mask,
            owner_ids=owner_ids,
            slot_ids=slot_ids,
            active_frac=active_frac,
            slot_features=slot_features,
            cond=cond,
            batch=graph_batch,
        )
        target = predict_model_target(schedule=schedule, objective=objective, x0=x0, noise=noise, t=t_node)
        _eps_hat, x0_hat = model_output_to_eps_and_x0(
            schedule=schedule,
            objective=objective,
            xt=xt,
            t=t_node,
            model_output=eps_hat,
            mask=mask,
        )
        if loss_reduction == "slot_balanced" and slot_ids is not None:
            effective_num_slots = int(num_slots) if num_slots is not None else int(slot_ids.max().item()) + 1
            primary_loss = slot_balanced_mse_loss(
                prediction=eps_hat,
                target=target,
                mask=mask,
                slot_ids=slot_ids,
                graph_batch=graph_batch,
                num_slots=effective_num_slots,
                slot_weights=slot_weights,
            )
            x0_recon = slot_balanced_mse_loss(
                prediction=x0_hat,
                target=x0,
                mask=mask,
                slot_ids=slot_ids,
                graph_batch=graph_batch,
                num_slots=effective_num_slots,
                slot_weights=slot_weights,
            )
        else:
            primary_loss = masked_eps_mse_loss(eps_hat=eps_hat, eps=target, mask=mask)
            x0_recon = masked_x0_recon_loss(x0_hat=x0_hat, x0=x0, mask=mask)
    loss = primary_loss + float(x0_loss_weight) * x0_recon
    return loss, x0_recon, xt


def build_slot_loss_weights(
    slot_order: Sequence[str],
    bias_slot_weight: float,
    fc1_weight_slot_weight: float,
    fc1_bias_slot_weight: float,
) -> tuple[torch.Tensor, Dict[str, float]]:
    weights = torch.ones((len(slot_order),), dtype=torch.float32)
    for idx, slot_name in enumerate(slot_order):
        if str(slot_name).endswith(".bias"):
            weights[idx] = max(weights[idx], float(bias_slot_weight))
        if str(slot_name) == "fc1.weight":
            weights[idx] = max(weights[idx], float(fc1_weight_slot_weight))
        if str(slot_name) == "fc1.bias":
            weights[idx] = max(weights[idx], float(fc1_bias_slot_weight))
    payload = {str(slot_name): float(weights[idx].item()) for idx, slot_name in enumerate(slot_order)}
    return weights, payload


def run_validation(
    model: nn.Module,
    schedule: DiffusionSchedule,
    loader: DataLoader,
    device: torch.device,
    limit_batches: int | None,
    objective: str,
    x0_loss_weight: float,
    loss_reduction: str,
    num_slots: int | None,
    slot_weights: torch.Tensor | None,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_x0 = 0.0
    count = 0
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            if limit_batches is not None and batch_idx >= limit_batches:
                break
            loss, x0_recon, _ = compute_batch_metrics(
                model=model,
                schedule=schedule,
                batch=batch,
                device=device,
                objective=objective,
                x0_loss_weight=x0_loss_weight,
                loss_reduction=loss_reduction,
                num_slots=num_slots,
                slot_weights=slot_weights,
            )
            total_loss += float(loss.item())
            total_x0 += float(x0_recon.item())
            count += 1
    if count == 0:
        return 0.0, 0.0
    return total_loss / count, total_x0 / count


def save_checkpoint(
    checkpoint_dir: Path,
    epoch: int,
    global_step: int,
    model: nn.Module,
    ema: ModelEma,
    optimizer: torch.optim.Optimizer,
    scheduler: LambdaLR,
    prep_dir: Path,
    model_config: Dict[str, int],
    schedule_timesteps: int,
    objective: str,
    x0_loss_weight: float,
    loss_reduction: str,
    slot_weight_config: Mapping[str, float],
) -> Path:
    ensure_dir(checkpoint_dir)
    checkpoint_path = checkpoint_dir / f"epoch_{epoch:03d}.pt"
    payload = {
        "epoch": int(epoch),
        "global_step": int(global_step),
        "model_state": unwrap_model(model).state_dict(),
        "ema_state": ema.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "prep_dir": str(prep_dir),
        "prep_manifest_path": str(prep_dir / "split_manifest.json"),
        "model_config": model_config,
        "schedule_timesteps": int(schedule_timesteps),
        "objective": str(objective),
        "x0_loss_weight": float(x0_loss_weight),
        "loss_reduction": str(loss_reduction),
        "slot_weight_config": dict(slot_weight_config),
        "timestamp_iso": timestamp_iso(),
    }
    torch.save(payload, checkpoint_path)
    return checkpoint_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Phase 3 baseline training")
    parser.add_argument("--prep-dir", default=str(build_phase3_path(DEFAULT_OUTPUT_ROOT, "prep")))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--batch-per-gpu", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--ema-decay", type=float, default=0.9999)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--objective", choices=("pred_noise", "pred_v"), default="pred_v")
    parser.add_argument("--x0-loss-weight", type=float, default=0.1)
    parser.add_argument("--loss-reduction", choices=("entry_mean", "slot_balanced"), default="slot_balanced")
    parser.add_argument("--bias-slot-weight", type=float, default=1.25)
    parser.add_argument("--fc1-weight-slot-weight", type=float, default=2.0)
    parser.add_argument("--fc1-bias-slot-weight", type=float, default=2.5)
    parser.add_argument("--limit-train-batches", type=int, default=None)
    parser.add_argument("--limit-val-batches", type=int, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=10)
    return parser


def main(argv: List[str] | None = None) -> Dict[str, object]:
    parser = build_parser()
    args = parser.parse_args(argv)
    rank, world_size, local_rank = init_distributed()

    try:
        seed_everything(int(args.seed) + rank)
        device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
        prep_dir = Path(args.prep_dir)
        output_root = Path(args.output_root)
        train_dir = ensure_dir(build_phase3_path(output_root, "train"))
        checkpoint_dir = ensure_dir(train_dir / "checkpoints")
        log_path = train_dir / "training_log.jsonl"

        train_dataset, val_dataset, train_loader, val_loader, train_sampler, _ = build_dataloaders(
            prep_dir=prep_dir,
            batch_per_gpu=int(args.batch_per_gpu),
            num_workers=int(args.num_workers),
            world_size=world_size,
            rank=rank,
        )

        model_config = model_config_from_prep(prep_dir)
        if str(model_config.get("model_kind", "homogeneous")) in {"rowslot_hetero", "rowslotlayer_tripartite"}:
            if float(args.x0_loss_weight) == float(parser.get_default("x0_loss_weight")):
                args.x0_loss_weight = 0.0
            if str(args.loss_reduction) == str(parser.get_default("loss_reduction")):
                args.loss_reduction = "entry_mean"
            if float(args.bias_slot_weight) == float(parser.get_default("bias_slot_weight")):
                args.bias_slot_weight = 1.0
            if float(args.fc1_weight_slot_weight) == float(parser.get_default("fc1_weight_slot_weight")):
                args.fc1_weight_slot_weight = 1.0
            if float(args.fc1_bias_slot_weight) == float(parser.get_default("fc1_bias_slot_weight")):
                args.fc1_bias_slot_weight = 1.0
        slot_order = []
        slot_weights = None
        slot_weight_config: Dict[str, float] = {}
        slot_stats_path = prep_dir / "slot_stats.json"
        if slot_stats_path.exists():
            slot_stats = load_json(slot_stats_path)
            slot_order = [str(slot) for slot in slot_stats.get("slot_order", [])]
        if slot_order:
            slot_weights, slot_weight_config = build_slot_loss_weights(
                slot_order=slot_order,
                bias_slot_weight=float(args.bias_slot_weight),
                fc1_weight_slot_weight=float(args.fc1_weight_slot_weight),
                fc1_bias_slot_weight=float(args.fc1_bias_slot_weight),
            )
            slot_weights = slot_weights.to(device)
        model_kind = str(model_config.get("model_kind", "homogeneous"))
        model = build_denoiser(model_config).to(device)
        schedule = DiffusionSchedule(timesteps=int(args.timesteps)).to(device)
        if world_size > 1:
            # The row-slot heterograph can legitimately skip relation-specific
            # parameters on a given rank depending on the sampled batch.
            model = DDP(
                model,
                device_ids=[local_rank] if torch.cuda.is_available() else None,
                find_unused_parameters=(model_kind in {"rowslot_hetero", "rowslotlayer_tripartite"}),
            )

        optimizer = AdamW(unwrap_model(model).parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
        steps_per_epoch = math.ceil(len(train_loader) / max(1, int(args.gradient_accumulation_steps)))
        if args.limit_train_batches is not None:
            steps_per_epoch = math.ceil(min(len(train_loader), int(args.limit_train_batches)) / max(1, int(args.gradient_accumulation_steps)))
        total_steps = max(1, int(args.max_epochs) * max(1, steps_per_epoch))
        scheduler = make_lr_scheduler(
            optimizer=optimizer,
            total_steps=total_steps,
            warmup_steps=int(args.warmup_steps),
            min_lr_ratio=float(args.min_lr) / float(args.lr),
        )
        ema = ModelEma(unwrap_model(model), decay=float(args.ema_decay))
        ema.to(device)

        global_step = 0
        if is_main_process():
            ensure_dir(log_path.parent)

        for epoch in range(1, int(args.max_epochs) + 1):
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)

            unwrap_model(model).train()
            total_train_loss = 0.0
            total_train_x0 = 0.0
            total_grad_norm = 0.0
            steps = 0
            train_batch_count = 0
            optimizer.zero_grad(set_to_none=True)
            effective_train_batches = min(
                len(train_loader),
                int(args.limit_train_batches) if args.limit_train_batches is not None else len(train_loader),
            )

            for batch_idx, batch in enumerate(train_loader):
                if args.limit_train_batches is not None and batch_idx >= int(args.limit_train_batches):
                    break

                sync_context = model.no_sync() if isinstance(model, DDP) and ((batch_idx + 1) % int(args.gradient_accumulation_steps) != 0) else nullcontext()
                with sync_context:
                    loss, x0_recon, _ = compute_batch_metrics(
                        model=model,
                        schedule=schedule,
                        batch=batch,
                        device=device,
                        objective=str(args.objective),
                        x0_loss_weight=float(args.x0_loss_weight),
                        loss_reduction=str(args.loss_reduction),
                        num_slots=model_config.get("num_slots"),
                        slot_weights=slot_weights,
                    )
                    loss = loss / float(args.gradient_accumulation_steps)
                    loss.backward()
                    total_train_loss += float(loss.item()) * float(args.gradient_accumulation_steps)
                    total_train_x0 += float(x0_recon.item())
                    train_batch_count += 1

                should_step = (
                    ((batch_idx + 1) % int(args.gradient_accumulation_steps) == 0)
                    or (batch_idx + 1 == effective_train_batches)
                )
                if should_step:
                    grad_norm = torch.nn.utils.clip_grad_norm_(unwrap_model(model).parameters(), float(args.grad_clip_norm))
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()
                    ema.update(model)
                    total_grad_norm += float(grad_norm.item()) if torch.is_tensor(grad_norm) else float(grad_norm)
                    global_step += 1
                    steps += 1

            train_loss = total_train_loss / max(1, steps)
            train_x0 = total_train_x0 / max(1, train_batch_count)
            grad_norm = total_grad_norm / max(1, steps)
            val_loss, val_x0 = run_validation(
                model=ema.ema_model,
                schedule=schedule,
                loader=val_loader,
                device=device,
                limit_batches=args.limit_val_batches,
                objective=str(args.objective),
                x0_loss_weight=float(args.x0_loss_weight),
                loss_reduction=str(args.loss_reduction),
                num_slots=model_config.get("num_slots"),
                slot_weights=slot_weights,
            )

            train_loss = reduce_scalar(train_loss, device=device)
            train_x0 = reduce_scalar(train_x0, device=device)
            grad_norm = reduce_scalar(grad_norm, device=device)
            val_loss = reduce_scalar(val_loss, device=device)
            val_x0 = reduce_scalar(val_x0, device=device)

            log_row = {
                "timestamp_iso": timestamp_iso(),
                "epoch": epoch,
                "global_step": global_step,
                "model_kind": model_kind,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_x0_recon_loss": train_x0,
                "val_x0_recon_loss": val_x0,
                "grad_norm": grad_norm,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "objective": str(args.objective),
                "x0_loss_weight": float(args.x0_loss_weight),
                "loss_reduction": str(args.loss_reduction),
            }
            if is_main_process():
                with log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(log_row, sort_keys=True) + "\n")
                print(json.dumps(log_row, sort_keys=True))

            if is_main_process() and (epoch % int(args.checkpoint_every) == 0 or epoch == int(args.max_epochs)):
                save_checkpoint(
                    checkpoint_dir=checkpoint_dir,
                    epoch=epoch,
                    global_step=global_step,
                    model=model,
                    ema=ema,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    prep_dir=prep_dir,
                    model_config=model_config,
                    schedule_timesteps=int(args.timesteps),
                    objective=str(args.objective),
                    x0_loss_weight=float(args.x0_loss_weight),
                    loss_reduction=str(args.loss_reduction),
                    slot_weight_config=slot_weight_config,
                )

        summary = {
            "timestamp_iso": timestamp_iso(),
            "prep_dir": str(prep_dir),
            "train_dir": str(train_dir),
            "epochs": int(args.max_epochs),
            "global_step": int(global_step),
            "world_size": int(world_size),
            "train_dataset_len": len(train_dataset),
            "val_dataset_len": len(val_dataset),
            "model_kind": model_kind,
            "objective": str(args.objective),
            "x0_loss_weight": float(args.x0_loss_weight),
            "loss_reduction": str(args.loss_reduction),
        }
        if is_main_process():
            print(json.dumps(summary, sort_keys=True))
        return summary
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
