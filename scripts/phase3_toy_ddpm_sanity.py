#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from phase3.toy_ddpm import run_toy_ddpm_experiment, serializable_toy_result
from phase3.utils import ensure_dir, save_json, timestamp_iso


DEFAULT_OUTPUT_ROOT = Path("artifacts/phase3_graph_diffusion/toy_ddpm")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a non-model DDPM sanity check on a four-Gaussian toy dataset.")
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--objective", choices=("pred_noise", "pred_v"), default="pred_v")
    parser.add_argument("--num-samples", type=int, default=4096)
    parser.add_argument("--sample-points", type=int, default=4096)
    parser.add_argument("--std", type=float, default=0.15)
    parser.add_argument("--radius", type=float, default=2.0)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--timesteps", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--log-every", type=int, default=200)
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    run_name = str(args.run_name) if args.run_name else f"run_{timestamp_iso().replace(':', '-').replace('+00:00', 'Z')}"
    run_dir = ensure_dir(Path(args.output_root) / run_name)

    result = run_toy_ddpm_experiment(
        num_samples=args.num_samples,
        sample_points=args.sample_points,
        std=args.std,
        radius=args.radius,
        steps=args.steps,
        batch_size=args.batch_size,
        timesteps=args.timesteps,
        lr=args.lr,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        ema_decay=args.ema_decay,
        log_every=args.log_every,
        objective=str(args.objective),
        seed=args.seed,
        device=args.device,
    )

    metrics_path = run_dir / "metrics.json"
    save_json(metrics_path, serializable_toy_result(result))
    torch.save(
        {
            "centers": result["centers"],
            "train_points": result["train_points"],
            "generated_points": result["generated_points"],
        },
        run_dir / "points.pt",
    )

    verdict = result["verdict"]
    train_metrics = result["train_metrics"]
    generated_metrics = result["generated_metrics"]
    print(f"toy_ddpm_run_dir={run_dir}")
    print(f"toy_ddpm_metrics_path={metrics_path}")
    print(f"device={result['device']}")
    print(f"objective={result['objective']}")
    print(f"timesteps={result['timesteps']}")
    print(f"steps={result['steps']}")
    print(f"final_loss={result['final_loss']:.6f}")
    print(f"final_x0_recon={result['final_x0_recon']:.6f}")
    print(f"train_nearest_center_mean={train_metrics['nearest_center_mean']:.6f}")
    print(f"generated_nearest_center_mean={generated_metrics['nearest_center_mean']:.6f}")
    print(f"cluster_tv_distance={result['cluster_tv_distance']:.6f}")
    print(f"passes_nearest_center_gate={verdict['passes_nearest_center_gate']}")
    print(f"passes_cluster_balance_gate={verdict['passes_cluster_balance_gate']}")
    print(f"all_passed={verdict['all_passed']}")


if __name__ == "__main__":
    main()
