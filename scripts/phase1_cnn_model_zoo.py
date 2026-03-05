#!/usr/bin/env python3
"""Phase 1 CNN-only model zoo generator for MNIST.

Notebook-first workflows can import this module directly, while the CLI supports
multi-GPU pilot generation and smoke checks.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import multiprocessing as mp
import os
import platform
import queue
import random
import shutil
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


CHANNEL_OPTIONS: Tuple[int, ...] = (16, 32, 48, 64)
KERNEL_OPTIONS: Tuple[int, ...] = (3, 5)
HEAD_OPTIONS: Tuple[int, ...] = (64, 128, 256)


@dataclass(frozen=True)
class CNNArchitecture:
    num_conv_blocks: int
    channels: Tuple[int, ...]
    kernel_sizes: Tuple[int, ...]
    pooling_pattern: Tuple[int, ...]
    head_hidden_dim: int


@dataclass(frozen=True)
class RunConfig:
    run_id: str
    seed: int
    arch: CNNArchitecture
    optimizer: str = "sgd"
    lr: float = 0.03
    momentum: float = 0.9
    batch_size: int = 128
    max_epochs: int = 20


@dataclass
class RunMetrics:
    best_train_loss: float
    best_val_acc: float
    epochs_trained: int


class DynamicCNN(nn.Module):
    """Configurable CNN for 28x28 MNIST."""

    def __init__(self, arch: CNNArchitecture) -> None:
        super().__init__()
        blocks: List[nn.Module] = []
        in_ch = 1
        for i in range(arch.num_conv_blocks):
            out_ch = arch.channels[i]
            kernel = arch.kernel_sizes[i]
            pad = kernel // 2
            blocks.append(nn.Conv2d(in_ch, out_ch, kernel_size=kernel, padding=pad, bias=True))
            blocks.append(nn.ReLU(inplace=True))
            if arch.pooling_pattern[i] == 1:
                blocks.append(nn.MaxPool2d(kernel_size=2, stride=2))
            in_ch = out_ch

        self.features = nn.Sequential(*blocks)
        flattened = self._infer_flattened_size()
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flattened, arch.head_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(arch.head_hidden_dim, 10),
        )

    def _infer_flattened_size(self) -> int:
        with torch.no_grad():
            x = torch.zeros(1, 1, 28, 28)
            x = self.features(x)
            return int(x.numel())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def timestamp_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def sample_cnn_architecture(seed: int) -> CNNArchitecture:
    rng = random.Random(seed)
    num_blocks = rng.choice((2, 3))
    channels = tuple(rng.choice(CHANNEL_OPTIONS) for _ in range(num_blocks))
    kernels = tuple(rng.choice(KERNEL_OPTIONS) for _ in range(num_blocks))
    pooling = tuple(rng.choice((0, 1)) for _ in range(num_blocks))
    if all(v == 0 for v in pooling):
        pooling = (1, *pooling[1:])
    head_hidden = rng.choice(HEAD_OPTIONS)
    return CNNArchitecture(
        num_conv_blocks=num_blocks,
        channels=channels,
        kernel_sizes=kernels,
        pooling_pattern=pooling,
        head_hidden_dim=head_hidden,
    )


def architecture_hash(arch: CNNArchitecture) -> str:
    payload = dataclasses.asdict(arch)
    encoded = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]


def build_cnn(config: RunConfig) -> nn.Module:
    return DynamicCNN(config.arch)


def create_data_loaders(
    data_root: Path,
    batch_size: int,
    split_seed: int,
    subset_size: Optional[int] = None,
    download: bool = False,
) -> Tuple[DataLoader, DataLoader]:
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    )
    full_train = datasets.MNIST(root=str(data_root), train=True, download=download, transform=transform)
    indices = list(range(len(full_train)))
    rng = random.Random(split_seed)
    rng.shuffle(indices)

    if subset_size is not None:
        subset_size = max(1000, min(subset_size, len(indices)))
        indices = indices[:subset_size]

    split = int(0.9 * len(indices))
    train_idx, val_idx = indices[:split], indices[split:]

    train_ds = Subset(full_train, train_idx)
    val_ds = Subset(full_train, val_idx)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    return train_loader, val_loader


def evaluate_model(model: nn.Module, val_loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits = model(x)
            pred = logits.argmax(dim=1)
            correct += int((pred == y).sum().item())
            total += int(y.numel())
    return float(correct / max(total, 1))


def should_accept(metrics: RunMetrics, train_loss_thr: float = 0.01, val_acc_thr: float = 0.98) -> bool:
    return (metrics.best_train_loss < train_loss_thr) or (metrics.best_val_acc > val_acc_thr)


def train_one_model(
    config: RunConfig,
    device: torch.device,
    data_root: Path,
    split_seed: int,
    batch_size_override: Optional[int] = None,
    subset_size: Optional[int] = None,
) -> Tuple[nn.Module, RunMetrics]:
    batch_size = batch_size_override if batch_size_override is not None else config.batch_size
    model = build_cnn(config).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=config.lr, momentum=config.momentum)
    train_loader, val_loader = create_data_loaders(
        data_root,
        batch_size,
        split_seed=split_seed,
        subset_size=subset_size,
        download=False,
    )

    best_train_loss = math.inf
    best_val_acc = 0.0
    epochs_trained = 0

    for epoch in range(config.max_epochs):
        model.train()
        running_loss = 0.0
        seen = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            bs = y.shape[0]
            running_loss += float(loss.item()) * bs
            seen += int(bs)

        mean_train_loss = float(running_loss / max(seen, 1))
        val_acc = evaluate_model(model, val_loader, device)

        best_train_loss = min(best_train_loss, mean_train_loss)
        best_val_acc = max(best_val_acc, val_acc)
        epochs_trained = epoch + 1

        if should_accept(RunMetrics(best_train_loss, best_val_acc, epochs_trained)):
            break

    metrics = RunMetrics(
        best_train_loss=float(best_train_loss),
        best_val_acc=float(best_val_acc),
        epochs_trained=epochs_trained,
    )
    return model, metrics


def metadata_record(
    run_config: RunConfig,
    run_hash: str,
    metrics: Optional[RunMetrics],
    status: str,
    reason: str,
    env: Dict[str, object],
) -> Dict[str, object]:
    record: Dict[str, object] = {
        "run_id": run_config.run_id,
        "timestamp_iso": timestamp_iso(),
        "status": status,
        "arch_family": "cnn",
        "num_conv_blocks": run_config.arch.num_conv_blocks,
        "channels": list(run_config.arch.channels),
        "kernel_sizes": list(run_config.arch.kernel_sizes),
        "pooling_pattern": list(run_config.arch.pooling_pattern),
        "head_hidden_dim": run_config.arch.head_hidden_dim,
        "arch_hash": run_hash,
        "optimizer": run_config.optimizer,
        "lr": run_config.lr,
        "momentum": run_config.momentum,
        "batch_size": run_config.batch_size,
        "max_epochs": run_config.max_epochs,
        "seed": run_config.seed,
        "accept_or_rule": {"train_loss_lt": 0.01, "val_acc_gt": 0.98},
        "accept_reason": reason if status == "accepted" else "",
        "reject_reason": reason if status == "rejected" else "",
        "failure_reason": reason if status == "failed" else "",
        "python_version": env["python_version"],
        "torch_version": env["torch_version"],
        "cuda_version": env["cuda_version"],
        "gpu_name": env["gpu_name"],
    }
    if metrics is None:
        record["best_train_loss"] = None
        record["best_val_acc"] = None
        record["epochs_trained"] = 0
    else:
        record["best_train_loss"] = metrics.best_train_loss
        record["best_val_acc"] = metrics.best_val_acc
        record["epochs_trained"] = metrics.epochs_trained
    return record


def save_artifacts(
    run_info: Dict[str, object],
    model: nn.Module,
    out_dir: Path,
) -> None:
    weights_dir = out_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    run_id = str(run_info["run_id"])
    out_file = weights_dir / f"{run_id}.pt"
    torch.save(model.state_dict(), out_file)


def load_existing_state(out_dir: Path) -> Tuple[set, int]:
    accepted_hashes: set = set()
    accepted_count = 0
    metadata_file = out_dir / "metadata.jsonl"
    if not metadata_file.exists():
        return accepted_hashes, accepted_count

    with metadata_file.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("status") == "accepted":
                accepted_count += 1
                arch_hash = rec.get("arch_hash")
                if arch_hash:
                    accepted_hashes.add(arch_hash)
    return accepted_hashes, accepted_count


def writer_loop(out_dir: Path, event_queue: mp.Queue, done_event: mp.Event) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "metadata.jsonl"
    with meta_path.open("a", encoding="utf-8") as fh:
        while True:
            if done_event.is_set() and event_queue.empty():
                break
            try:
                event = event_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if event is None:
                break
            fh.write(json.dumps(event, sort_keys=True) + "\n")
            fh.flush()


def worker_loop(
    worker_rank: int,
    gpu_id: int,
    num_workers: int,
    args: argparse.Namespace,
    event_queue: mp.Queue,
    accepted_hash_dict,
    accepted_count,
    accepted_lock,
    stop_event: mp.Event,
    env: Dict[str, object],
) -> None:
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")

    for attempt_idx in range(worker_rank, args.max_attempts, num_workers):
        if stop_event.is_set():
            break

        with accepted_lock:
            if accepted_count.value >= args.target_accepted:
                stop_event.set()
                break

        seed = args.global_seed + attempt_idx
        run_id = f"run_{attempt_idx:06d}"
        arch = sample_cnn_architecture(seed)
        arch_hash = architecture_hash(arch)

        if arch_hash in accepted_hash_dict:
            continue

        run_config = RunConfig(
            run_id=run_id,
            seed=seed,
            arch=arch,
            optimizer="sgd",
            lr=args.lr,
            momentum=args.momentum,
            batch_size=args.batch_size,
            max_epochs=args.max_epochs,
        )

        set_seed(seed)
        model: Optional[nn.Module] = None
        metrics: Optional[RunMetrics] = None
        status = "failed"
        reason = "unknown"

        try:
            model, metrics = train_one_model(
                run_config,
                device=device,
                data_root=Path(args.data_root),
                split_seed=args.split_seed,
                subset_size=args.dataset_subset,
            )
            if should_accept(metrics):
                with accepted_lock:
                    if arch_hash in accepted_hash_dict:
                        status = "rejected"
                        reason = "duplicate_architecture"
                    else:
                        accepted_hash_dict[arch_hash] = 1
                        accepted_count.value += 1
                        status = "accepted"
                        reason = "passed_threshold"
                        if accepted_count.value >= args.target_accepted:
                            stop_event.set()
                if status == "accepted" and model is not None:
                    save_artifacts({"run_id": run_id}, model, Path(args.output_dir))
            else:
                status = "rejected"
                reason = "did_not_meet_threshold"
        except torch.cuda.OutOfMemoryError:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            try:
                model, metrics = train_one_model(
                    run_config,
                    device=device,
                    data_root=Path(args.data_root),
                    split_seed=args.split_seed,
                    batch_size_override=max(16, args.batch_size // 2),
                    subset_size=args.dataset_subset,
                )
                if should_accept(metrics):
                    with accepted_lock:
                        if arch_hash in accepted_hash_dict:
                            status = "rejected"
                            reason = "duplicate_architecture"
                        else:
                            accepted_hash_dict[arch_hash] = 1
                            accepted_count.value += 1
                            status = "accepted"
                            reason = "passed_threshold_after_oom_retry"
                            if accepted_count.value >= args.target_accepted:
                                stop_event.set()
                    if status == "accepted" and model is not None:
                        save_artifacts({"run_id": run_id}, model, Path(args.output_dir))
                else:
                    status = "rejected"
                    reason = "did_not_meet_threshold_after_oom_retry"
            except Exception as retry_exc:  # pylint: disable=broad-except
                status = "failed"
                reason = f"oom_retry_failed:{type(retry_exc).__name__}"
        except Exception as exc:  # pylint: disable=broad-except
            status = "failed"
            reason = f"exception:{type(exc).__name__}"

        rec = metadata_record(run_config, arch_hash, metrics, status, reason, env)
        event_queue.put(rec)


def collect_env_snapshot() -> Dict[str, object]:
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return {
        "timestamp_iso": timestamp_iso(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": gpu_name,
        "deterministic": True,
    }


def ensure_mnist_available(data_root: Path) -> None:
    """Download MNIST once and recover from partial/corrupt raw files."""
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    )
    try:
        datasets.MNIST(root=str(data_root), train=True, download=True, transform=transform)
    except RuntimeError:
        raw_dir = data_root / "MNIST" / "raw"
        if raw_dir.exists():
            shutil.rmtree(raw_dir)
        datasets.MNIST(root=str(data_root), train=True, download=True, transform=transform)


def run_pilot(args: argparse.Namespace) -> Dict[str, object]:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ensure_mnist_available(Path(args.data_root))

    set_seed(args.global_seed)
    env = collect_env_snapshot()

    existing_hashes, accepted_existing = load_existing_state(out_dir)
    manager = mp.Manager()
    accepted_hash_dict = manager.dict({h: 1 for h in existing_hashes})
    accepted_count = manager.Value("i", accepted_existing)
    accepted_lock = manager.Lock()

    event_queue: mp.Queue = manager.Queue()
    stop_event = manager.Event()
    done_event = manager.Event()

    writer = mp.Process(target=writer_loop, args=(out_dir, event_queue, done_event))
    writer.start()

    visible_gpus = args.gpu_ids
    workers: List[mp.Process] = []
    for worker_rank, gpu_id in enumerate(visible_gpus):
        p = mp.Process(
            target=worker_loop,
            args=(
                worker_rank,
                gpu_id,
                len(visible_gpus),
                args,
                event_queue,
                accepted_hash_dict,
                accepted_count,
                accepted_lock,
                stop_event,
                env,
            ),
        )
        workers.append(p)
        p.start()

    for p in workers:
        p.join()

    done_event.set()
    event_queue.put(None)
    writer.join(timeout=30)

    summary = {
        "timestamp_iso": timestamp_iso(),
        "target_accepted": args.target_accepted,
        "accepted_total": int(accepted_count.value),
        "resume_from_existing": accepted_existing,
        "max_attempts": args.max_attempts,
        "output_dir": str(out_dir),
        "env": env,
        "run_config": {
            "arch_family": "cnn",
            "num_conv_blocks": [2, 3],
            "channels": list(CHANNEL_OPTIONS),
            "kernel_sizes": list(KERNEL_OPTIONS),
            "head_hidden_dims": list(HEAD_OPTIONS),
            "optimizer": "sgd",
            "lr": args.lr,
            "momentum": args.momentum,
            "batch_size": args.batch_size,
            "max_epochs": args.max_epochs,
            "accept_or_rule": "train_loss < 0.01 OR val_acc > 0.98",
            "split_seed": args.split_seed,
            "global_seed": args.global_seed,
            "gpu_ids": visible_gpus,
            "dataset_subset": args.dataset_subset,
        },
    }
    with (out_dir / "summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, sort_keys=True)

    return summary


def run_smoke_test(args: argparse.Namespace) -> Dict[str, object]:
    set_seed(args.global_seed)
    env = collect_env_snapshot()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ensure_mnist_available(Path(args.data_root))

    arch = sample_cnn_architecture(args.global_seed)
    run_config = RunConfig(
        run_id="smoke_run_000001",
        seed=args.global_seed,
        arch=arch,
        optimizer="sgd",
        lr=args.lr,
        momentum=args.momentum,
        batch_size=min(args.batch_size, 64),
        max_epochs=1,
    )

    gpu_id = args.gpu_ids[0] if args.gpu_ids else 0
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    model, metrics = train_one_model(
        run_config,
        device,
        data_root=Path(args.data_root),
        split_seed=args.split_seed,
        subset_size=4000,
    )

    save_artifacts({"run_id": run_config.run_id}, model, out_dir)
    state_path = out_dir / "weights" / f"{run_config.run_id}.pt"

    restored = build_cnn(run_config)
    restored.load_state_dict(torch.load(state_path, map_location="cpu", weights_only=True))
    restored.eval()
    with torch.no_grad():
        x = torch.randn(2, 1, 28, 28)
        y = restored(x)
        assert y.shape == (2, 10), f"unexpected output shape: {y.shape}"

    acceptance_checks = {
        "accept_case_train": should_accept(RunMetrics(best_train_loss=0.009, best_val_acc=0.10, epochs_trained=1)),
        "accept_case_val": should_accept(RunMetrics(best_train_loss=0.20, best_val_acc=0.981, epochs_trained=1)),
        "reject_case": should_accept(RunMetrics(best_train_loss=0.02, best_val_acc=0.97, epochs_trained=1)),
    }
    assert acceptance_checks["accept_case_train"] is True
    assert acceptance_checks["accept_case_val"] is True
    assert acceptance_checks["reject_case"] is False

    smoke_summary = {
        "timestamp_iso": timestamp_iso(),
        "status": "ok",
        "device": str(device),
        "weights_file": str(state_path),
        "metrics": dataclasses.asdict(metrics),
        "env": env,
        "acceptance_checks": acceptance_checks,
    }
    with (out_dir / "smoke_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(smoke_summary, fh, indent=2, sort_keys=True)
    return smoke_summary


def parse_gpu_ids(arg: Optional[str]) -> List[int]:
    if arg:
        return [int(v.strip()) for v in arg.split(",") if v.strip()]
    if torch.cuda.is_available():
        return list(range(torch.cuda.device_count()))
    return [0]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Phase 1 CNN-only model zoo pilot")
    parser.add_argument("--mode", choices=("pilot", "smoke"), default="pilot")
    parser.add_argument("--output-dir", default="artifacts/phase1_model_zoo/cnn_pilot_200")
    parser.add_argument("--data-root", default="artifacts/datasets")
    parser.add_argument("--target-accepted", type=int, default=200)
    parser.add_argument("--max-attempts", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--global-seed", type=int, default=12345)
    parser.add_argument("--split-seed", type=int, default=2026)
    parser.add_argument(
        "--gpu-ids",
        type=str,
        default=None,
        help="Comma-separated GPU IDs. Default: all visible GPUs.",
    )
    parser.add_argument(
        "--dataset-subset",
        type=int,
        default=None,
        help="Optional training-subset size for fast debugging.",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    args.gpu_ids = parse_gpu_ids(args.gpu_ids)

    start = time.time()
    if args.mode == "smoke":
        summary = run_smoke_test(args)
    else:
        summary = run_pilot(args)

    summary["wall_time_sec"] = round(time.time() - start, 2)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
