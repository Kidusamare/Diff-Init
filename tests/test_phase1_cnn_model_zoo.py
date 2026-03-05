from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch


MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "phase1_cnn_model_zoo.py"
SPEC = importlib.util.spec_from_file_location("phase1_cnn_model_zoo", MODULE_PATH)
phase1 = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
sys.modules["phase1_cnn_model_zoo"] = phase1
SPEC.loader.exec_module(phase1)


def test_sample_architecture_constraints() -> None:
    arch = phase1.sample_cnn_architecture(123)
    assert arch.num_conv_blocks in (2, 3)
    assert len(arch.channels) == arch.num_conv_blocks
    assert len(arch.kernel_sizes) == arch.num_conv_blocks
    assert len(arch.pooling_pattern) == arch.num_conv_blocks
    assert set(arch.channels).issubset({16, 32, 48, 64})
    assert set(arch.kernel_sizes).issubset({3, 5})
    assert set(arch.pooling_pattern).issubset({0, 1})
    assert arch.head_hidden_dim in {64, 128, 256}


def test_architecture_hash_deterministic() -> None:
    a1 = phase1.sample_cnn_architecture(999)
    a2 = phase1.sample_cnn_architecture(999)
    assert a1 == a2
    assert phase1.architecture_hash(a1) == phase1.architecture_hash(a2)


def test_should_accept_or_rule() -> None:
    assert phase1.should_accept(phase1.RunMetrics(best_train_loss=0.009, best_val_acc=0.10, epochs_trained=1))
    assert phase1.should_accept(phase1.RunMetrics(best_train_loss=0.20, best_val_acc=0.981, epochs_trained=1))
    assert not phase1.should_accept(phase1.RunMetrics(best_train_loss=0.02, best_val_acc=0.97, epochs_trained=1))


def test_build_model_forward_shape() -> None:
    arch = phase1.sample_cnn_architecture(42)
    cfg = phase1.RunConfig(run_id="t0", seed=42, arch=arch)
    model = phase1.build_cnn(cfg).eval()
    with torch.no_grad():
        out = model(torch.randn(4, 1, 28, 28))
    assert out.shape == (4, 10)
