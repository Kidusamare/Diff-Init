from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import torch
import torch.nn as nn
import torch.optim as optim

from .model import build_denoiser
from .sample import build_sampling_tensors, checkpoint_objective, load_checkpoint, sample_with_ema
from .schedule import DiffusionSchedule
from .utils import (
    DEFAULT_OUTPUT_ROOT,
    build_phase3_path,
    denormalize_layer1,
    ensure_dir,
    load_jsonl,
    load_phase1_module,
    load_phase2_module,
    load_phase2_sample,
    normalize_layer1,
    phase2_manifest_path_for_sample,
    slotwise_active_stats,
    timestamp_iso,
)


TRAIN_LOSS_THRESHOLD = 0.01
VAL_ACC_THRESHOLD = 0.98


def active_tensor_stats(tensor: torch.Tensor, mask: torch.Tensor) -> Dict[str, float]:
    active = tensor[mask.to(torch.bool)].to(torch.float64)
    if active.numel() == 0:
        return {
            "count": 0,
            "mean": 0.0,
            "std": 0.0,
            "abs_mean": 0.0,
            "abs_max": 0.0,
        }
    return {
        "count": int(active.numel()),
        "mean": float(active.mean().item()),
        "std": float(active.std(unbiased=False).item()),
        "abs_mean": float(active.abs().mean().item()),
        "abs_max": float(active.abs().max().item()),
    }


def state_dict_stats(state_dict: Mapping[str, torch.Tensor]) -> Dict[str, Dict[str, float]]:
    summary: Dict[str, Dict[str, float]] = {}
    for key, tensor in state_dict.items():
        value = tensor.detach().to(torch.float64).cpu()
        summary[key] = {
            "numel": int(value.numel()),
            "mean": float(value.mean().item()),
            "std": float(value.std(unbiased=False).item()) if value.numel() > 1 else 0.0,
            "abs_mean": float(value.abs().mean().item()),
            "abs_max": float(value.abs().max().item()),
        }
    return summary


def cosine_similarity(query: torch.Tensor, candidate: torch.Tensor) -> float:
    q = query.to(torch.float64).view(-1)
    c = candidate.to(torch.float64).view(-1)
    denom = q.norm().clamp_min(1e-12) * c.norm().clamp_min(1e-12)
    return float(torch.dot(q, c).item() / float(denom.item()))


def nearest_neighbor_summary(
    query: torch.Tensor,
    candidates: Iterable[Tuple[str, torch.Tensor]],
) -> Dict[str, object]:
    best_run_id = ""
    best_similarity = float("-inf")
    count = 0
    for run_id, candidate in candidates:
        similarity = cosine_similarity(query, candidate)
        count += 1
        if similarity > best_similarity:
            best_similarity = similarity
            best_run_id = run_id
    return {
        "candidate_count": count,
        "nearest_run_id": best_run_id,
        "nearest_cosine_similarity": best_similarity if count > 0 else 0.0,
    }


def normalized_layer1(
    sample: Mapping[str, object],
    norm_stats: Mapping[str, object],
    slot_stats: Mapping[str, object] | None = None,
) -> torch.Tensor:
    layer1 = torch.as_tensor(sample["layer1_fp32"], dtype=torch.float32)
    mask = torch.as_tensor(sample["layer3"], dtype=torch.float32)
    return normalize_layer1(
        layer1=layer1,
        mask=mask,
        tensor_slices=sample["tensor_slices"],
        norm_stats=norm_stats,
        slot_stats=slot_stats,
    )


def select_eval_records(
    prep_dir: Path,
    sample_paths: Sequence[str] | None,
    num_eval_samples: int,
) -> List[Dict[str, object]]:
    rows = sorted(load_jsonl(prep_dir / "index.jsonl"), key=lambda row: str(row["run_id"]))
    if sample_paths:
        wanted = {str(Path(path)) for path in sample_paths}
        selected = [row for row in rows if str(Path(str(row["sample_path"]))) in wanted]
        found = {str(Path(str(row["sample_path"]))) for row in selected}
        missing = sorted(wanted - found)
        if missing:
            raise KeyError(f"sample paths missing from prep index: {missing}")
        return selected
    val_rows = [row for row in rows if str(row["split"]) == "val"]
    return val_rows[: max(0, int(num_eval_samples))]


def build_ema_model(checkpoint: Mapping[str, object], device: torch.device) -> nn.Module:
    model = build_denoiser(checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["ema_state"]["model"])
    model.eval()
    return model


def load_mnist_support(
    data_root: Path,
    split_seed: int,
    batch_size: int,
    dataset_subset: int | None,
) -> Tuple[object, object, object]:
    phase1 = load_phase1_module()
    phase1.ensure_mnist_available(data_root)
    train_loader, val_loader = phase1.create_data_loaders(
        data_root=data_root,
        batch_size=batch_size,
        split_seed=split_seed,
        subset_size=dataset_subset,
        download=False,
    )
    return phase1, train_loader, val_loader


def build_run_config_from_model_spec(
    phase1,
    model_spec: Mapping[str, object],
    seed: int,
    batch_size: int,
    max_epochs: int,
):
    arch = phase1.CNNArchitecture(
        num_conv_blocks=int(model_spec["num_conv_blocks"]),
        channels=tuple(int(v) for v in model_spec["channels"]),
        kernel_sizes=tuple(int(v) for v in model_spec["kernel_sizes"]),
        pooling_pattern=tuple(int(v) for v in model_spec["pooling_pattern"]),
        head_hidden_dim=int(model_spec["head_hidden_dim"]),
    )
    return phase1.RunConfig(
        run_id=str(model_spec.get("run_id", "eval_compare")),
        seed=int(seed),
        arch=arch,
        optimizer=str(model_spec.get("optimizer", "sgd")),
        lr=float(model_spec.get("lr", 0.03)),
        momentum=float(model_spec.get("momentum", 0.9)),
        batch_size=int(batch_size),
        max_epochs=int(max_epochs),
    )


def denormalize_generated(generated_norm: torch.Tensor, tensors: Mapping[str, object]) -> torch.Tensor:
    generated = denormalize_layer1(
        normalized_layer1=generated_norm,
        mask=tensors["mask"],
        tensor_slices=tensors["sample"]["tensor_slices"],
        norm_stats=tensors["norm_stats"],
        slot_stats=tensors["slot_stats"],
    )
    return generated * tensors["node_mask"].unsqueeze(-1)


def rebuild_generated_state(
    sample_path: Path,
    tensors: Mapping[str, object],
    generated: torch.Tensor,
) -> Tuple[Mapping[str, torch.Tensor], Mapping[str, object], object]:
    phase2 = load_phase2_module()
    phase2_sample = dict(tensors["sample"])
    phase2_sample["layer1_fp32"] = generated.detach().cpu()
    manifest = phase2.load_manifest(phase2_manifest_path_for_sample(sample_path))
    generated_state = phase2.decode_layer1_to_state_dict(
        sample=phase2_sample,
        manifest=manifest,
        layer1_key="layer1_fp32",
    )
    return generated_state, phase2_sample, manifest


def evaluate_forward_fidelity(model: nn.Module, device: torch.device) -> Dict[str, object]:
    with torch.no_grad():
        logits = model(torch.randn(4, 1, 28, 28, device=device))
    return {
        "forward_shape": list(logits.shape),
        "forward_finite": bool(torch.isfinite(logits).all().item()),
        "logit_abs_max": float(logits.abs().max().item()),
    }


def train_split_candidates(
    prep_dir: Path,
    norm_stats: Mapping[str, object],
    slot_stats: Mapping[str, object] | None,
) -> Iterable[Tuple[str, torch.Tensor]]:
    rows = load_jsonl(prep_dir / "index.jsonl")
    for row in rows:
        if str(row["split"]) != "train":
            continue
        sample = load_phase2_sample(Path(str(row["sample_path"])))
        yield str(row["run_id"]), normalized_layer1(sample=sample, norm_stats=norm_stats, slot_stats=slot_stats)


def evaluate_generated_sample(
    checkpoint: Mapping[str, object],
    prep_dir: Path,
    record: Mapping[str, object],
    device: torch.device,
    val_loader,
    num_steps_override: int | None,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    sample_path = Path(str(record["sample_path"]))
    tensors = build_sampling_tensors(prep_dir=prep_dir, sample_path=sample_path, device=device)
    model = build_ema_model(checkpoint=checkpoint, device=device)
    schedule = DiffusionSchedule(timesteps=int(checkpoint["schedule_timesteps"])).to(device)
    objective = checkpoint_objective(dict(checkpoint))
    generated_norm = sample_with_ema(
        model=model,
        schedule=schedule,
        tensors=tensors,
        objective=objective,
        num_steps_override=num_steps_override,
    )
    generated = denormalize_generated(generated_norm=generated_norm, tensors=tensors)
    generated_state, phase2_sample, manifest = rebuild_generated_state(
        sample_path=sample_path,
        tensors=tensors,
        generated=generated,
    )

    phase1 = load_phase1_module()
    phase2 = load_phase2_module()

    generated_model = phase2.build_model_from_model_spec(phase2_sample["model_spec"]).to(device)
    generated_model.load_state_dict(generated_state, strict=True)
    generated_model.eval()

    source_model = phase2.rebuild_model_from_sample(
        sample=tensors["sample"],
        manifest=manifest,
        layer1_key="layer1_fp32",
    ).to(device)
    source_model.eval()

    zero_shot_generated = float(phase1.evaluate_model(generated_model, val_loader, device))
    zero_shot_source = float(phase1.evaluate_model(source_model, val_loader, device))

    nearest = nearest_neighbor_summary(
        query=generated_norm.detach().cpu(),
        candidates=train_split_candidates(
            prep_dir=prep_dir,
            norm_stats=tensors["norm_stats"],
            slot_stats=tensors["slot_stats"],
        ),
    )
    heldout_target_similarity = cosine_similarity(
        generated_norm.detach().cpu(),
        normalized_layer1(
            sample=tensors["sample"],
            norm_stats=tensors["norm_stats"],
            slot_stats=tensors["slot_stats"],
        ),
    )

    source_layer1 = torch.as_tensor(tensors["sample"]["layer1_fp32"], dtype=torch.float32)
    mask = torch.as_tensor(tensors["sample"]["layer3"], dtype=torch.float32)
    forward_summary = evaluate_forward_fidelity(model=generated_model, device=device)

    summary = {
        "timestamp_iso": timestamp_iso(),
        "run_id": str(record["run_id"]),
        "sample_path": str(sample_path),
        "num_steps_override": num_steps_override,
        "objective": objective,
        "graph_format": str(tensors["graph_format"]),
        "normalization_mode": str(tensors["normalization_mode"]),
        "zero_shot_val_acc_generated": zero_shot_generated,
        "zero_shot_val_acc_source": zero_shot_source,
        "heldout_target_cosine_similarity": heldout_target_similarity,
        "nearest_train_cosine_similarity": float(nearest["nearest_cosine_similarity"]),
        "nearest_train_run_id": str(nearest["nearest_run_id"]),
        "train_candidate_count": int(nearest["candidate_count"]),
        "generated_active_stats": active_tensor_stats(generated.detach().cpu(), mask.cpu()),
        "source_active_stats": active_tensor_stats(source_layer1.cpu(), mask.cpu()),
        "generated_slot_stats": slotwise_active_stats(
            tensor=generated.detach().cpu(),
            mask=mask.cpu(),
            tensor_slices=tensors["sample"]["tensor_slices"],
        ),
        "source_slot_stats": slotwise_active_stats(
            tensor=source_layer1.cpu(),
            mask=mask.cpu(),
            tensor_slices=tensors["sample"]["tensor_slices"],
        ),
        "inactive_abs_max": float((generated.detach().cpu() * (1.0 - mask.cpu())).abs().max().item()),
        "load_strict_success": True,
        "forward_summary": forward_summary,
        "generated_state_stats": state_dict_stats(generated_state),
    }
    runtime = {
        "record": dict(record),
        "generated_layer1_fp32": generated.detach().cpu(),
        "generated_state_dict": generated_state,
        "summary": summary,
    }
    return summary, runtime


def run_training_comparison(
    sample_summary: Mapping[str, object],
    runtime: Mapping[str, object],
    data_root: Path,
    split_seed: int,
    batch_size: int,
    compare_epochs: int,
    compare_seed: int,
    dataset_subset: int | None,
    device: torch.device,
    curves_dir: Path,
) -> List[Dict[str, object]]:
    phase1 = load_phase1_module()
    sample_path = Path(str(sample_summary["sample_path"]))
    sample = load_phase2_sample(sample_path)
    model_spec = sample["model_spec"]

    results: List[Dict[str, object]] = []

    for init_name in ("generated", "kaiming"):
        phase1.set_seed(compare_seed)
        config = build_run_config_from_model_spec(
            phase1=phase1,
            model_spec=model_spec,
            seed=compare_seed,
            batch_size=batch_size,
            max_epochs=compare_epochs,
        )
        train_loader, val_loader = phase1.create_data_loaders(
            data_root=data_root,
            batch_size=config.batch_size,
            split_seed=split_seed,
            subset_size=dataset_subset,
            download=False,
        )
        model = phase1.build_cnn(config).to(device)
        if init_name == "generated":
            model.load_state_dict(runtime["generated_state_dict"], strict=True)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(model.parameters(), lr=float(config.lr), momentum=float(config.momentum))
        best_train_loss = None
        best_val_acc = None
        global_step = 0
        steps_to_train_loss = None
        steps_to_val_acc = None
        steps_to_accept = None
        non_finite_loss_step = None
        non_finite_loss_kind = None
        curve_rows: List[Dict[str, object]] = []
        epoch_rows: List[Dict[str, object]] = []

        for epoch in range(1, compare_epochs + 1):
            model.train()
            running_loss = 0.0
            seen = 0
            diverged = False
            for batch_idx, (x, y) in enumerate(train_loader, start=1):
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                logits = model(x)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()

                batch_size_local = int(y.shape[0])
                loss_value = float(loss.item())
                global_step += 1
                curve_rows.append(
                    {
                        "epoch": epoch,
                        "batch_index": batch_idx,
                        "global_step": global_step,
                        "loss": loss_value if math.isfinite(loss_value) else None,
                        "loss_is_finite": bool(math.isfinite(loss_value)),
                    }
                )
                if not math.isfinite(loss_value):
                    non_finite_loss_step = global_step
                    non_finite_loss_kind = "nan" if math.isnan(loss_value) else "inf"
                    diverged = True
                    break

                running_loss += loss_value * batch_size_local
                seen += batch_size_local

            if diverged:
                epoch_rows.append(
                    {
                        "epoch": epoch,
                        "mean_train_loss": None,
                        "val_acc": None,
                        "best_train_loss": best_train_loss,
                        "best_val_acc": best_val_acc,
                        "diverged": True,
                    }
                )
                break

            mean_train_loss = float(running_loss / max(seen, 1))
            val_acc = float(phase1.evaluate_model(model, val_loader, device))
            best_train_loss = mean_train_loss if best_train_loss is None else min(best_train_loss, mean_train_loss)
            best_val_acc = val_acc if best_val_acc is None else max(best_val_acc, val_acc)

            if steps_to_train_loss is None and mean_train_loss < TRAIN_LOSS_THRESHOLD:
                steps_to_train_loss = global_step
            if steps_to_val_acc is None and val_acc > VAL_ACC_THRESHOLD:
                steps_to_val_acc = global_step
            if (
                steps_to_accept is None
                and best_train_loss is not None
                and best_val_acc is not None
                and phase1.should_accept(
                    phase1.RunMetrics(
                        best_train_loss=best_train_loss,
                        best_val_acc=best_val_acc,
                        epochs_trained=epoch,
                    )
                )
            ):
                steps_to_accept = global_step

            epoch_rows.append(
                {
                    "epoch": epoch,
                    "mean_train_loss": mean_train_loss,
                    "val_acc": val_acc,
                    "best_train_loss": best_train_loss,
                    "best_val_acc": best_val_acc,
                }
            )

        curve_path = curves_dir / f"{sample_summary['run_id']}_{init_name}_seed{compare_seed}.jsonl"
        ensure_dir(curve_path.parent)
        with curve_path.open("w", encoding="utf-8") as fh:
            for row in curve_rows:
                fh.write(json.dumps(row, sort_keys=True) + "\n")

        results.append(
            {
                "timestamp_iso": timestamp_iso(),
                "run_id": str(sample_summary["run_id"]),
                "init_name": init_name,
                "compare_seed": int(compare_seed),
                "compare_epochs": int(compare_epochs),
                "steps_to_train_loss_threshold": steps_to_train_loss,
                "steps_to_val_acc_threshold": steps_to_val_acc,
                "steps_to_accept_threshold": steps_to_accept,
                "diverged": non_finite_loss_step is not None,
                "non_finite_loss_step": non_finite_loss_step,
                "non_finite_loss_kind": non_finite_loss_kind,
                "final_epoch": epoch_rows[-1] if epoch_rows else {},
                "best_train_loss": best_train_loss,
                "best_val_acc": best_val_acc,
                "curve_path": str(curve_path),
            }
        )

    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Phase 3 evaluation and analysis")
    parser.add_argument("--prep-dir", default=None)
    parser.add_argument("--checkpoint-path", required=True)
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--data-root", default="artifacts/datasets")
    parser.add_argument("--sample-path", action="append", dest="sample_paths", default=None)
    parser.add_argument("--num-eval-samples", type=int, default=5)
    parser.add_argument("--num-steps-override", type=int, default=None)
    parser.add_argument("--split-seed", type=int, default=2026)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--dataset-subset", type=int, default=None)
    parser.add_argument("--compare-samples", type=int, default=1)
    parser.add_argument("--compare-seeds", type=int, default=3)
    parser.add_argument("--compare-epochs", type=int, default=5)
    parser.add_argument("--seed-base", type=int, default=2026)
    parser.add_argument("--eval-tag", default=None)
    return parser


def main(argv: List[str] | None = None) -> Dict[str, object]:
    parser = build_parser()
    args = parser.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = Path(args.checkpoint_path)
    checkpoint = load_checkpoint(checkpoint_path=checkpoint_path, device=device)
    prep_dir = Path(args.prep_dir) if args.prep_dir is not None else Path(str(checkpoint["prep_dir"]))
    output_root = Path(args.output_root)
    eval_leaf = checkpoint_path.stem if args.eval_tag is None else f"{checkpoint_path.stem}_{args.eval_tag}"
    eval_dir = ensure_dir(build_phase3_path(output_root, "eval", eval_leaf))
    generated_dir = ensure_dir(eval_dir / "generated")
    curves_dir = ensure_dir(eval_dir / "compare_curves")

    phase1, _train_loader, val_loader = load_mnist_support(
        data_root=Path(args.data_root),
        split_seed=int(args.split_seed),
        batch_size=int(args.batch_size),
        dataset_subset=args.dataset_subset,
    )
    del phase1, _train_loader

    records = select_eval_records(
        prep_dir=prep_dir,
        sample_paths=args.sample_paths,
        num_eval_samples=int(args.num_eval_samples),
    )
    if not records:
        raise ValueError(f"no evaluation records selected from {prep_dir}")

    sample_summaries: List[Dict[str, object]] = []
    runtimes: List[Dict[str, object]] = []
    for record in records:
        summary, runtime = evaluate_generated_sample(
            checkpoint=checkpoint,
            prep_dir=prep_dir,
            record=record,
            device=device,
            val_loader=val_loader,
            num_steps_override=args.num_steps_override,
        )
        out_path = generated_dir / f"{summary['run_id']}_generated_eval.pt"
        torch.save(
            {
                "timestamp_iso": timestamp_iso(),
                "checkpoint_path": str(checkpoint_path),
                "sample_path": summary["sample_path"],
                "generated_layer1_fp32": runtime["generated_layer1_fp32"],
                "generated_state_dict": runtime["generated_state_dict"],
                "summary": summary,
            },
            out_path,
        )
        summary["generated_payload_path"] = str(out_path)
        sample_summaries.append(summary)
        runtimes.append(runtime)

    comparison_rows: List[Dict[str, object]] = []
    for sample_summary, runtime in zip(sample_summaries[: int(args.compare_samples)], runtimes[: int(args.compare_samples)]):
        for offset in range(int(args.compare_seeds)):
            comparison_rows.extend(
                run_training_comparison(
                    sample_summary=sample_summary,
                    runtime=runtime,
                    data_root=Path(args.data_root),
                    split_seed=int(args.split_seed),
                    batch_size=int(args.batch_size),
                    compare_epochs=int(args.compare_epochs),
                    compare_seed=int(args.seed_base) + offset,
                    dataset_subset=args.dataset_subset,
                    device=device,
                    curves_dir=curves_dir,
                )
            )

    summary = {
        "timestamp_iso": timestamp_iso(),
        "checkpoint_path": str(checkpoint_path),
        "prep_dir": str(prep_dir),
        "device": str(device),
        "num_eval_samples": len(sample_summaries),
        "num_steps_override": args.num_steps_override,
        "compare_samples": int(args.compare_samples),
        "compare_seeds": int(args.compare_seeds),
        "compare_epochs": int(args.compare_epochs),
        "dataset_subset": args.dataset_subset,
        "sample_evaluations": sample_summaries,
        "comparison_evaluations": comparison_rows,
    }
    summary_path = eval_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, sort_keys=True, allow_nan=False)

    print(json.dumps({"summary_path": str(summary_path), "timestamp_iso": timestamp_iso()}, sort_keys=True))
    return summary


if __name__ == "__main__":
    main()
