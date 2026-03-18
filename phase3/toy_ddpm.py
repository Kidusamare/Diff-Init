from __future__ import annotations

from typing import Dict, List, Mapping

import torch
import torch.nn as nn
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW

from .model import SinusoidalPosEmb
from .schedule import DiffusionSchedule
from .train import ModelEma, masked_eps_mse_loss, masked_x0_recon_loss, model_output_to_eps_and_x0, predict_model_target
from .utils import seed_everything


def default_gaussian_centers(radius: float = 2.0) -> torch.Tensor:
    return torch.tensor(
        [
            (-radius, -radius),
            (-radius, radius),
            (radius, -radius),
            (radius, radius),
        ],
        dtype=torch.float32,
    )


def make_four_gaussian_dataset(
    num_samples: int,
    std: float,
    seed: int,
    radius: float = 2.0,
) -> Dict[str, torch.Tensor]:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    centers = default_gaussian_centers(radius=radius)
    assignments = torch.randint(0, centers.shape[0], (int(num_samples),), generator=generator)
    noise = torch.randn((int(num_samples), 2), generator=generator, dtype=torch.float32) * float(std)
    points = centers[assignments] + noise
    return {
        "points": points,
        "assignments": assignments.to(torch.long),
        "centers": centers,
    }


def _resolve_device(device: str | torch.device | None) -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device is None or str(device) == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(str(device))


class ToyPointDenoiser(nn.Module):
    def __init__(self, point_dim: int = 2, time_dim: int = 64, hidden_dim: int = 128) -> None:
        super().__init__()
        self.point_dim = int(point_dim)
        self.time_dim = int(time_dim)
        self.hidden_dim = int(hidden_dim)
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.net = nn.Sequential(
            nn.Linear(point_dim + time_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, point_dim),
        )

    def forward(self, xt: torch.Tensor, t: torch.Tensor | int) -> torch.Tensor:
        if isinstance(t, int):
            t = torch.full((xt.shape[0],), t, device=xt.device, dtype=torch.long)
        elif t.ndim == 0:
            t = torch.full((xt.shape[0],), int(t.item()), device=xt.device, dtype=torch.long)
        elif t.ndim != 1:
            raise ValueError(f"t must be int or rank-1 tensor, got shape {tuple(t.shape)}")
        time_emb = self.time_mlp(t)
        return self.net(torch.cat((xt, time_emb), dim=-1))


def mixture_metrics(points: torch.Tensor, centers: torch.Tensor) -> Dict[str, object]:
    if points.ndim != 2 or points.shape[-1] != 2:
        raise ValueError(f"expected [num_points, 2] points, got {tuple(points.shape)}")
    distances = torch.cdist(points.to(torch.float32), centers.to(torch.float32))
    nearest_dist, nearest_idx = distances.min(dim=1)
    counts = torch.bincount(nearest_idx, minlength=centers.shape[0]).to(torch.float32)
    probs = counts / counts.sum().clamp_min(1.0)
    mean = points.mean(dim=0)
    cov = torch.cov(points.t())
    return {
        "nearest_center_mean": float(nearest_dist.mean().item()),
        "nearest_center_std": float(nearest_dist.std(unbiased=False).item()),
        "nearest_center_p95": float(torch.quantile(nearest_dist, 0.95).item()),
        "cluster_probs": [float(v) for v in probs.tolist()],
        "point_mean": [float(v) for v in mean.tolist()],
        "point_cov_diag": [float(v) for v in torch.diag(cov).tolist()],
    }


def total_variation_distance(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((0.5 * (a - b).abs().sum()).item())


@torch.no_grad()
def sample_toy_ddpm(
    model: nn.Module,
    schedule: DiffusionSchedule,
    num_samples: int,
    device: str | torch.device | None = None,
    objective: str = "pred_v",
    num_steps_override: int | None = None,
) -> torch.Tensor:
    resolved_device = _resolve_device(device)
    model.eval()
    mask = torch.ones((int(num_samples), 2), dtype=torch.float32, device=resolved_device)
    xt = torch.randn_like(mask)

    if num_steps_override is None or int(num_steps_override) >= schedule.num_timesteps:
        steps = list(range(schedule.num_timesteps - 1, -1, -1))
    else:
        times = torch.linspace(schedule.num_timesteps - 1, 0, steps=int(num_steps_override), device=resolved_device)
        steps = times.round().long().tolist()

    for step in steps:
        t = torch.full((int(num_samples),), int(step), dtype=torch.long, device=resolved_device)
        model_output = model(xt=xt, t=t)
        eps_hat, _x0_hat = model_output_to_eps_and_x0(
            schedule=schedule,
            objective=objective,
            xt=xt,
            t=t,
            model_output=model_output,
            mask=mask,
        )
        xt = schedule.p_sample(x_t=xt, t=t, eps_hat=eps_hat, mask=mask)
    return xt.detach().cpu()


def run_toy_ddpm_experiment(
    *,
    num_samples: int = 4096,
    sample_points: int = 4096,
    std: float = 0.15,
    radius: float = 2.0,
    steps: int = 2000,
    batch_size: int = 256,
    timesteps: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    grad_clip: float = 1.0,
    ema_decay: float = 0.995,
    log_every: int = 200,
    objective: str = "pred_v",
    seed: int = 17,
    device: str | torch.device | None = None,
) -> Dict[str, object]:
    seed_everything(int(seed))
    resolved_device = _resolve_device(device)
    dataset = make_four_gaussian_dataset(num_samples=num_samples, std=std, seed=seed, radius=radius)
    points_cpu = dataset["points"]
    centers_cpu = dataset["centers"]
    points = points_cpu.to(resolved_device)

    model = ToyPointDenoiser().to(resolved_device)
    schedule = DiffusionSchedule(timesteps=timesteps).to(resolved_device)
    optimizer = AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    ema = ModelEma(model, decay=float(ema_decay))
    ema.to(resolved_device)

    history: List[Dict[str, float | int]] = []
    last_loss = 0.0
    last_x0_recon = 0.0

    for step_idx in range(1, int(steps) + 1):
        batch_indices = torch.randint(0, points.shape[0], (int(batch_size),), device=resolved_device)
        x0 = points[batch_indices]
        mask = torch.ones_like(x0)
        t = schedule.sample_graph_timesteps(batch_size=x0.shape[0], device=resolved_device)
        noise = torch.randn_like(x0)
        xt = schedule.q_sample(x_start=x0, t=t, noise=noise, mask=mask)
        target = predict_model_target(schedule=schedule, objective=objective, x0=x0, noise=noise, t=t)
        model_output = model(xt=xt, t=t)
        loss = masked_eps_mse_loss(model_output, target, mask)
        _eps_hat, x0_hat = model_output_to_eps_and_x0(
            schedule=schedule,
            objective=objective,
            xt=xt,
            t=t,
            model_output=model_output,
            mask=mask,
        )
        x0_recon = masked_x0_recon_loss(x0_hat=x0_hat, x0=x0, mask=mask)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        clip_grad_norm_(model.parameters(), max_norm=float(grad_clip))
        optimizer.step()
        ema.update(model)

        last_loss = float(loss.item())
        last_x0_recon = float(x0_recon.item())
        if step_idx == 1 or step_idx % int(log_every) == 0 or step_idx == int(steps):
            history.append(
                {
                    "step": int(step_idx),
                    "loss": last_loss,
                    "x0_recon": last_x0_recon,
                }
            )

    generated = sample_toy_ddpm(
        model=ema.ema_model,
        schedule=schedule,
        num_samples=sample_points,
        device=resolved_device,
        objective=objective,
    )
    train_metrics = mixture_metrics(points_cpu, centers_cpu)
    generated_metrics = mixture_metrics(generated, centers_cpu)
    train_cluster_probs = torch.tensor(train_metrics["cluster_probs"], dtype=torch.float32)
    generated_cluster_probs = torch.tensor(generated_metrics["cluster_probs"], dtype=torch.float32)
    cluster_tv = total_variation_distance(train_cluster_probs, generated_cluster_probs)

    verdict = {
        "passes_nearest_center_gate": generated_metrics["nearest_center_mean"] <= train_metrics["nearest_center_mean"] * 2.25,
        "passes_cluster_balance_gate": cluster_tv <= 0.15,
    }
    verdict["all_passed"] = bool(verdict["passes_nearest_center_gate"] and verdict["passes_cluster_balance_gate"])

    return {
        "seed": int(seed),
        "device": str(resolved_device),
        "objective": str(objective),
        "timesteps": int(timesteps),
        "num_samples": int(num_samples),
        "sample_points": int(sample_points),
        "std": float(std),
        "radius": float(radius),
        "steps": int(steps),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "ema_decay": float(ema_decay),
        "history": history,
        "final_loss": float(last_loss),
        "final_x0_recon": float(last_x0_recon),
        "train_metrics": train_metrics,
        "generated_metrics": generated_metrics,
        "cluster_tv_distance": float(cluster_tv),
        "verdict": verdict,
        "centers": centers_cpu,
        "train_points": points_cpu,
        "generated_points": generated,
    }


def serializable_toy_result(result: Mapping[str, object]) -> Dict[str, object]:
    payload = dict(result)
    payload.pop("centers", None)
    payload.pop("train_points", None)
    payload.pop("generated_points", None)
    return payload
