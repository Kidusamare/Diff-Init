from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import torch

from .model import build_denoiser
from .schedule import DiffusionSchedule
from .train import model_output_to_eps_and_x0
from .utils import (
    DEFAULT_OUTPUT_ROOT,
    GRAPH_FORMAT_HOMOGENEOUS,
    GRAPH_FORMAT_ROWSLOT_HETERO,
    GRAPH_FORMAT_ROWSLOTLAYER_TRIPARTITE,
    build_row_slot_assignments,
    build_phase3_path,
    denormalize_layer1,
    graph_format_from_prep,
    load_json,
    load_jsonl,
    load_phase2_module,
    load_phase2_sample,
    normalization_mode,
    normalize_layer1,
    phase2_manifest_path_for_sample,
    remap_owner_ids,
    timestamp_iso,
)


def load_checkpoint(checkpoint_path: Path, device: torch.device) -> Dict[str, object]:
    return torch.load(checkpoint_path, map_location=device, weights_only=False)


def find_prepared_record(prep_dir: Path, sample_path: Path) -> Dict[str, object]:
    sample_str = str(sample_path)
    for row in load_jsonl(prep_dir / "index.jsonl"):
        if str(row["sample_path"]) == sample_str:
            return row
    raise KeyError(f"sample_path not found in prepared index: {sample_path}")


def checkpoint_objective(checkpoint: Dict[str, object]) -> str:
    return str(checkpoint.get("objective", "pred_noise"))


def build_sampling_tensors(prep_dir: Path, sample_path: Path, device: torch.device) -> Dict[str, object]:
    record = find_prepared_record(prep_dir=prep_dir, sample_path=sample_path)
    sample = load_phase2_sample(sample_path)
    norm_stats = load_json(prep_dir / "norm_stats.json")
    slot_stats_path = prep_dir / "slot_stats.json"
    slot_stats = load_json(slot_stats_path) if slot_stats_path.exists() else None
    graph_format = graph_format_from_prep(prep_dir)

    mask = torch.as_tensor(sample["layer3"], dtype=torch.float32, device=device)
    node_mask = (mask.sum(dim=1) > 0).to(torch.float32)
    cond = torch.as_tensor(sample["metadata_cond"], dtype=torch.float32, device=device).unsqueeze(0)
    x0 = normalize_layer1(
        layer1=torch.as_tensor(sample["layer1_fp32"], dtype=torch.float32, device=device),
        mask=mask,
        tensor_slices=sample["tensor_slices"],
        norm_stats=norm_stats,
        slot_stats=slot_stats,
    )
    payload: Dict[str, object] = {
        "record": record,
        "sample": sample,
        "mask": mask,
        "node_mask": node_mask,
        "cond": cond,
        "x0": x0,
        "global_mu": float(norm_stats["global_mu"]),
        "global_sigma": float(norm_stats["global_sigma"]),
        "norm_stats": norm_stats,
        "slot_stats": slot_stats,
        "normalization_mode": normalization_mode(norm_stats=norm_stats, slot_stats=slot_stats),
        "graph_format": graph_format,
    }

    if graph_format == GRAPH_FORMAT_ROWSLOTLAYER_TRIPARTITE:
        row_features_static = torch.as_tensor(sample["row_features_static"], dtype=torch.float32, device=device)
        slot_features = torch.as_tensor(sample["slot_features"], dtype=torch.float32, device=device)
        slot_mask = torch.as_tensor(sample["slot_mask"], dtype=torch.float32, device=device)
        layer_features = torch.as_tensor(sample["layer_features"], dtype=torch.float32, device=device)
        layer_mask = torch.as_tensor(sample["layer_mask"], dtype=torch.float32, device=device)
        row_local_edge_index = torch.as_tensor(sample["row_local_edge_index"], dtype=torch.long, device=device)
        row_slot_edge_index = torch.as_tensor(sample["row_slot_edge_index"], dtype=torch.long, device=device)
        row_slot_edge_attr = torch.as_tensor(sample["row_slot_edge_attr"], dtype=torch.float32, device=device)
        if row_slot_edge_index.numel() == 0:
            slot_contains_edge_index = torch.empty((2, 0), dtype=torch.long, device=device)
        else:
            slot_contains_edge_index = torch.stack((row_slot_edge_index[1], row_slot_edge_index[0]), dim=0)
        slot_struct_edge_index = torch.as_tensor(sample["slot_struct_edge_index"], dtype=torch.long, device=device)
        slot_layer_edge_index = torch.as_tensor(sample["slot_layer_edge_index"], dtype=torch.long, device=device)
        if slot_layer_edge_index.numel() == 0:
            layer_has_slot_edge_index = torch.empty((2, 0), dtype=torch.long, device=device)
        else:
            layer_has_slot_edge_index = torch.stack((slot_layer_edge_index[1], slot_layer_edge_index[0]), dim=0)
        layer_struct_edge_index = torch.as_tensor(sample["layer_struct_edge_index"], dtype=torch.long, device=device)
        payload.update(
            {
                "row_features_static": row_features_static,
                "slot_features": slot_features,
                "slot_mask": slot_mask,
                "layer_features": layer_features,
                "layer_mask": layer_mask,
                "edge_index_dict": {
                    ("row", "local", "row"): row_local_edge_index,
                    ("row", "overlaps", "slot"): row_slot_edge_index,
                    ("slot", "contains", "row"): slot_contains_edge_index,
                    ("slot", "struct", "slot"): slot_struct_edge_index,
                    ("slot", "belongs_to", "layer"): slot_layer_edge_index,
                    ("layer", "has_slot", "slot"): layer_has_slot_edge_index,
                    ("layer", "forward", "layer"): layer_struct_edge_index,
                },
                "edge_attr_dict": {
                    ("row", "overlaps", "slot"): row_slot_edge_attr,
                    ("slot", "contains", "row"): row_slot_edge_attr,
                },
                "row_batch": torch.zeros(mask.shape[0], dtype=torch.long, device=device),
                "slot_batch": torch.zeros(slot_features.shape[0], dtype=torch.long, device=device),
                "layer_batch": torch.zeros(layer_features.shape[0], dtype=torch.long, device=device),
            }
        )
        return payload

    if graph_format == GRAPH_FORMAT_ROWSLOT_HETERO:
        row_features_static = torch.as_tensor(sample["row_features_static"], dtype=torch.float32, device=device)
        slot_features = torch.as_tensor(sample["slot_features"], dtype=torch.float32, device=device)
        slot_mask = torch.as_tensor(sample["slot_mask"], dtype=torch.float32, device=device)
        row_local_edge_index = torch.as_tensor(sample["row_local_edge_index"], dtype=torch.long, device=device)
        row_slot_edge_index = torch.as_tensor(sample["row_slot_edge_index"], dtype=torch.long, device=device)
        row_slot_edge_attr = torch.as_tensor(sample["row_slot_edge_attr"], dtype=torch.float32, device=device)
        if row_slot_edge_index.numel() == 0:
            slot_contains_edge_index = torch.empty((2, 0), dtype=torch.long, device=device)
        else:
            slot_contains_edge_index = torch.stack((row_slot_edge_index[1], row_slot_edge_index[0]), dim=0)
        slot_struct_edge_index = torch.as_tensor(sample["slot_struct_edge_index"], dtype=torch.long, device=device)
        payload.update(
            {
                "row_features_static": row_features_static,
                "slot_features": slot_features,
                "slot_mask": slot_mask,
                "edge_index_dict": {
                    ("row", "local", "row"): row_local_edge_index,
                    ("row", "overlaps", "slot"): row_slot_edge_index,
                    ("slot", "contains", "row"): slot_contains_edge_index,
                    ("slot", "struct", "slot"): slot_struct_edge_index,
                },
                "edge_attr_dict": {
                    ("row", "overlaps", "slot"): row_slot_edge_attr,
                    ("slot", "contains", "row"): row_slot_edge_attr,
                },
                "row_batch": torch.zeros(mask.shape[0], dtype=torch.long, device=device),
                "slot_batch": torch.zeros(slot_features.shape[0], dtype=torch.long, device=device),
            }
        )
        return payload

    owner_vocab = load_json(prep_dir / "owner_vocab.json")
    raw_to_mapped = {int(raw): int(mapped) for raw, mapped in owner_vocab["raw_to_mapped"].items()}
    slot_to_id = (
        {str(slot): int(idx) for slot, idx in slot_stats["slot_to_id"].items()}
        if slot_stats is not None
        else {str(slot): int(idx) for idx, slot in enumerate(sample["tensor_slices"].keys())}
    )
    active_frac = mask.mean(dim=1, keepdim=True)
    owner_ids = remap_owner_ids(
        row_owner=torch.as_tensor(sample["row_owner"], dtype=torch.long),
        raw_to_mapped=raw_to_mapped,
    ).to(device)
    slot_ids, slot_features = build_row_slot_assignments(sample=sample, slot_to_id=slot_to_id)
    edge_index = torch.load(Path(str(record["edge_index_path"])), map_location=device, weights_only=True).to(torch.long)
    payload.update(
        {
            "active_frac": active_frac,
            "owner_ids": owner_ids,
            "slot_ids": slot_ids.to(device),
            "slot_features": slot_features.to(device),
            "edge_index": edge_index,
            "batch": torch.zeros(mask.shape[0], dtype=torch.long, device=device),
        }
    )
    return payload


@torch.no_grad()
def sample_with_ema(
    model,
    schedule: DiffusionSchedule,
    tensors: Dict[str, object],
    objective: str = "pred_noise",
    num_steps_override: int | None = None,
) -> torch.Tensor:
    graph_format = str(tensors.get("graph_format", GRAPH_FORMAT_HOMOGENEOUS))
    mask = tensors["mask"]
    node_mask = tensors["node_mask"]
    cond = tensors["cond"]

    xt = torch.randn(mask.shape, device=mask.device) * mask

    if num_steps_override is None or num_steps_override >= schedule.num_timesteps:
        steps = list(range(schedule.num_timesteps - 1, -1, -1))
    else:
        times = torch.linspace(schedule.num_timesteps - 1, 0, steps=int(num_steps_override), device=mask.device)
        rounded = times.round().long().tolist()
        steps = rounded

    for step_idx, step in enumerate(steps):
        next_step = -1 if step_idx == len(steps) - 1 else steps[step_idx + 1]
        t_graph = torch.full((cond.shape[0],), int(step), dtype=torch.long, device=mask.device)

        if graph_format == GRAPH_FORMAT_ROWSLOTLAYER_TRIPARTITE:
            row_batch = tensors["row_batch"]
            model_output = model(
                xt=xt,
                t=t_graph,
                edge_index_dict=tensors["edge_index_dict"],
                edge_attr_dict=tensors["edge_attr_dict"],
                mask=mask,
                node_mask=node_mask,
                row_features_static=tensors["row_features_static"],
                slot_features=tensors["slot_features"],
                slot_mask=tensors["slot_mask"],
                layer_features=tensors["layer_features"],
                layer_mask=tensors["layer_mask"],
                cond=cond,
                row_batch=row_batch,
                slot_batch=tensors["slot_batch"],
                layer_batch=tensors["layer_batch"],
            )
            t_node = t_graph[row_batch]
        elif graph_format == GRAPH_FORMAT_ROWSLOT_HETERO:
            row_batch = tensors["row_batch"]
            model_output = model(
                xt=xt,
                t=t_graph,
                edge_index_dict=tensors["edge_index_dict"],
                edge_attr_dict=tensors["edge_attr_dict"],
                mask=mask,
                node_mask=node_mask,
                row_features_static=tensors["row_features_static"],
                slot_features=tensors["slot_features"],
                slot_mask=tensors["slot_mask"],
                cond=cond,
                row_batch=row_batch,
                slot_batch=tensors["slot_batch"],
            )
            t_node = t_graph[row_batch]
        else:
            batch = tensors["batch"]
            model_output = model(
                xt=xt,
                t=t_graph,
                edge_index=tensors["edge_index"],
                mask=mask,
                node_mask=node_mask,
                owner_ids=tensors["owner_ids"],
                slot_ids=tensors["slot_ids"],
                active_frac=tensors["active_frac"],
                slot_features=tensors["slot_features"],
                cond=cond,
                batch=batch,
            )
            t_node = t_graph[batch]

        eps_hat, x0_hat = model_output_to_eps_and_x0(
            schedule=schedule,
            objective=objective,
            xt=xt,
            t=t_node,
            model_output=model_output,
            mask=mask,
        )

        if num_steps_override is None or num_steps_override >= schedule.num_timesteps:
            xt = schedule.p_sample(x_t=xt, t=t_node, eps_hat=eps_hat, mask=mask)
        else:
            if next_step < 0:
                xt = x0_hat
            else:
                alpha_next = schedule.alpha_bar[int(next_step)]
                xt = x0_hat * alpha_next.sqrt() + schedule.sqrt_one_minus_alpha_bar[int(next_step)] * eps_hat
        xt = xt * mask
        xt = xt * node_mask.unsqueeze(-1)

    return xt


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Phase 3 baseline sampler")
    parser.add_argument("--prep-dir", default=str(build_phase3_path(DEFAULT_OUTPUT_ROOT, "prep")))
    parser.add_argument("--checkpoint-path", required=True)
    parser.add_argument("--sample-path", required=True)
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--num-steps-override", type=int, default=None)
    return parser


def main(argv: List[str] | None = None) -> Dict[str, object]:
    parser = build_parser()
    args = parser.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prep_dir = Path(args.prep_dir)
    checkpoint_path = Path(args.checkpoint_path)
    sample_path = Path(args.sample_path)
    output_dir = build_phase3_path(Path(args.output_root), "sample_smoke")
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = load_checkpoint(checkpoint_path=checkpoint_path, device=device)
    model = build_denoiser(checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["ema_state"]["model"])
    model.eval()
    objective = checkpoint_objective(checkpoint)

    schedule = DiffusionSchedule(timesteps=int(checkpoint["schedule_timesteps"])).to(device)
    tensors = build_sampling_tensors(prep_dir=prep_dir, sample_path=sample_path, device=device)
    generated_norm = sample_with_ema(
        model=model,
        schedule=schedule,
        tensors=tensors,
        objective=objective,
        num_steps_override=args.num_steps_override,
    )
    generated = denormalize_layer1(
        normalized_layer1=generated_norm,
        mask=tensors["mask"],
        tensor_slices=tensors["sample"]["tensor_slices"],
        norm_stats=tensors["norm_stats"],
        slot_stats=tensors["slot_stats"],
    ) * tensors["node_mask"].unsqueeze(-1)

    phase2 = load_phase2_module()
    phase2_sample = dict(tensors["sample"])
    phase2_sample["layer1_fp32"] = generated.detach().cpu()
    phase2_manifest = phase2.load_manifest(phase2_manifest_path_for_sample(sample_path))
    generated_state = phase2.decode_layer1_to_state_dict(
        sample=phase2_sample,
        manifest=phase2_manifest,
        layer1_key="layer1_fp32",
    )

    out_path = output_dir / f"{phase2_sample['run_id']}_generated.pt"
    payload = {
        "timestamp_iso": timestamp_iso(),
        "checkpoint_path": str(checkpoint_path),
        "sample_path": str(sample_path),
        "generated_layer1_fp32": generated.detach().cpu(),
        "generated_state_dict": generated_state,
        "num_steps_override": args.num_steps_override,
        "objective": objective,
        "graph_format": str(tensors["graph_format"]),
    }
    torch.save(payload, out_path)

    summary = {
        "timestamp_iso": timestamp_iso(),
        "output_path": str(out_path),
        "run_id": str(phase2_sample["run_id"]),
        "inactive_abs_max": float((generated.detach().cpu() * (1.0 - tensors["mask"].detach().cpu())).abs().max().item()),
        "tensor_shape": list(generated.shape),
        "objective": objective,
        "normalization_mode": str(tensors["normalization_mode"]),
        "graph_format": str(tensors["graph_format"]),
    }
    print(json.dumps(summary, sort_keys=True))
    return summary


if __name__ == "__main__":
    main()
