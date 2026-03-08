from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def extract(a: torch.Tensor, t: torch.Tensor, x_shape: torch.Size | tuple[int, ...]) -> torch.Tensor:
    if t.dtype != torch.long:
        t = t.long()
    out = a.gather(0, t)
    return out.reshape(t.shape[0], *((1,) * (len(x_shape) - 1)))


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    alpha_bar = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alpha_bar = alpha_bar / alpha_bar[0]
    betas = 1 - (alpha_bar[1:] / alpha_bar[:-1])
    return torch.clip(betas, 0, 0.999)


class DiffusionSchedule(nn.Module):
    def __init__(self, timesteps: int = 1000, s: float = 0.008) -> None:
        super().__init__()
        betas = cosine_beta_schedule(timesteps=timesteps, s=s)
        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)
        alpha_bar_prev = F.pad(alpha_bar[:-1], (1, 0), value=1.0)
        posterior_variance = betas * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar)

        self.num_timesteps = int(timesteps)
        self.register_buffer("betas", betas.to(torch.float32))
        self.register_buffer("alphas", alphas.to(torch.float32))
        self.register_buffer("alpha_bar", alpha_bar.to(torch.float32))
        self.register_buffer("alpha_bar_prev", alpha_bar_prev.to(torch.float32))
        self.register_buffer("sqrt_alpha_bar", torch.sqrt(alpha_bar).to(torch.float32))
        self.register_buffer(
            "sqrt_one_minus_alpha_bar",
            torch.sqrt(1.0 - alpha_bar).to(torch.float32),
        )
        self.register_buffer("sqrt_recip_alpha_bar", torch.sqrt(1.0 / alpha_bar).to(torch.float32))
        self.register_buffer(
            "sqrt_recipm1_alpha_bar",
            torch.sqrt(1.0 / alpha_bar - 1.0).to(torch.float32),
        )
        self.register_buffer("posterior_variance", posterior_variance.to(torch.float32))
        self.register_buffer(
            "posterior_log_variance_clipped",
            torch.log(posterior_variance.clamp(min=1e-20)).to(torch.float32),
        )
        self.register_buffer(
            "posterior_mean_coef1",
            (betas * torch.sqrt(alpha_bar_prev) / (1.0 - alpha_bar)).to(torch.float32),
        )
        self.register_buffer(
            "posterior_mean_coef2",
            (((1.0 - alpha_bar_prev) * torch.sqrt(alphas)) / (1.0 - alpha_bar)).to(torch.float32),
        )

    def sample_graph_timesteps(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.randint(0, self.num_timesteps, (batch_size,), device=device, dtype=torch.long)

    def q_sample(
        self,
        x_start: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if mask is None:
            mask = torch.ones_like(x_start)
        x_start = x_start * mask
        noise = noise * mask
        return (
            extract(self.sqrt_alpha_bar, t, x_start.shape) * x_start
            + extract(self.sqrt_one_minus_alpha_bar, t, x_start.shape) * noise
        ) * mask

    def predict_x0_from_eps(self, x_t: torch.Tensor, t: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        return (
            extract(self.sqrt_recip_alpha_bar, t, x_t.shape) * x_t
            - extract(self.sqrt_recipm1_alpha_bar, t, x_t.shape) * eps
        )

    def predict_v(self, x_start: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        return (
            extract(self.sqrt_alpha_bar, t, x_start.shape) * noise
            - extract(self.sqrt_one_minus_alpha_bar, t, x_start.shape) * x_start
        )

    def predict_x0_from_v(self, x_t: torch.Tensor, t: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return (
            extract(self.sqrt_alpha_bar, t, x_t.shape) * x_t
            - extract(self.sqrt_one_minus_alpha_bar, t, x_t.shape) * v
        )

    def predict_eps_from_v(self, x_t: torch.Tensor, t: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return (
            extract(self.sqrt_one_minus_alpha_bar, t, x_t.shape) * x_t
            + extract(self.sqrt_alpha_bar, t, x_t.shape) * v
        )

    def q_posterior(self, x_start: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = (
            extract(self.posterior_mean_coef1, t, x_t.shape) * x_start
            + extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        variance = extract(self.posterior_variance, t, x_t.shape)
        log_variance = extract(self.posterior_log_variance_clipped, t, x_t.shape)
        return mean, variance, log_variance

    def p_sample(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        eps_hat: torch.Tensor,
        mask: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x0_hat = self.predict_x0_from_eps(x_t, t, eps_hat) * mask
        mean, _variance, log_variance = self.q_posterior(x0_hat, x_t, t)
        if noise is None:
            noise = torch.randn_like(x_t)
        nonzero = (t > 0).to(x_t.dtype).view(-1, *((1,) * (x_t.ndim - 1)))
        sample = mean + nonzero * torch.exp(0.5 * log_variance) * noise
        return sample * mask
