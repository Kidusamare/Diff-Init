from __future__ import annotations

import torch

from phase3.toy_ddpm import default_gaussian_centers, make_four_gaussian_dataset, mixture_metrics, run_toy_ddpm_experiment


def test_make_four_gaussian_dataset_is_deterministic() -> None:
    first = make_four_gaussian_dataset(num_samples=32, std=0.1, seed=17, radius=2.5)
    second = make_four_gaussian_dataset(num_samples=32, std=0.1, seed=17, radius=2.5)
    assert torch.equal(first["assignments"], second["assignments"])
    assert torch.allclose(first["points"], second["points"])
    assert torch.allclose(first["centers"], default_gaussian_centers(radius=2.5))


def test_mixture_metrics_reports_cluster_histogram() -> None:
    centers = default_gaussian_centers(radius=1.0)
    points = centers.repeat_interleave(4, dim=0)
    metrics = mixture_metrics(points=points, centers=centers)
    assert metrics["nearest_center_mean"] == 0.0
    assert metrics["cluster_probs"] == [0.25, 0.25, 0.25, 0.25]


def test_toy_ddpm_experiment_smoke_cpu() -> None:
    result = run_toy_ddpm_experiment(
        num_samples=256,
        sample_points=128,
        std=0.2,
        steps=24,
        batch_size=64,
        timesteps=32,
        log_every=8,
        seed=11,
        device="cpu",
    )
    assert result["device"] == "cpu"
    assert len(result["history"]) >= 3
    assert torch.isfinite(torch.tensor(result["final_loss"]))
    assert torch.isfinite(torch.tensor(result["final_x0_recon"]))
    assert result["generated_points"].shape == (128, 2)
