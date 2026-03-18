from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch


MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "phase2_graph_tensor_dataset.py"
SPEC = importlib.util.spec_from_file_location("phase2_graph_tensor_dataset", MODULE_PATH)
phase2 = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
sys.modules["phase2_graph_tensor_dataset"] = phase2
SPEC.loader.exec_module(phase2)

PHASE1_DIR = Path("artifacts/phase1_model_zoo/cnn_pilot_200")


def _accepted_records() -> list[dict[str, object]]:
    records = []
    with (PHASE1_DIR / "metadata.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            if rec.get("status") == "accepted":
                records.append(rec)
    return records


def _pick_record(num_blocks: int) -> dict[str, object]:
    for rec in _accepted_records():
        if int(rec["num_conv_blocks"]) == num_blocks:
            return rec
    raise AssertionError(f"no accepted record found with num_conv_blocks={num_blocks}")


def _state_for_record(rec: dict[str, object]) -> dict[str, torch.Tensor]:
    return torch.load(PHASE1_DIR / "weights" / f"{rec['run_id']}.pt", map_location="cpu", weights_only=True)


def _manifest_for_tests() -> dict[str, object]:
    rec2 = _pick_record(2)
    rec3 = _pick_record(3)
    manifest = phase2.build_manifest(records=[rec2, rec3], phase1_dir=PHASE1_DIR, rows=256, cols=13363)
    phase2.validate_manifest(manifest)
    return manifest


def test_manifest_invariants() -> None:
    manifest = _manifest_for_tests()
    assert manifest["schema_version"] == phase2.SCHEMA_VERSION
    assert manifest["rows"] == 256
    assert manifest["cols"] == 13363
    assert manifest["capacity"] == 256 * 13363
    assert manifest["logical_tensor_order"] == list(phase2.LOGICAL_TENSOR_ORDER)
    assert manifest["classifier_fixed_slots"] == ["fc1.weight", "fc1.bias"]


def test_encode_shapes_and_missing_conv2_behavior() -> None:
    manifest = _manifest_for_tests()
    rec2 = _pick_record(2)
    state = _state_for_record(rec2)

    sample = phase2.encode_to_three_layers(rec2, state, manifest, include_fp16=True)
    assert tuple(sample["layer1_fp32"].shape) == (256, 13363)
    assert tuple(sample["layer2"].shape) == (256, 256)
    assert tuple(sample["layer3"].shape) == (256, 13363)

    s_w = sample["tensor_slices"]["conv2.weight"]
    s_b = sample["tensor_slices"]["conv2.bias"]
    assert s_w["active"] is False
    assert s_b["active"] is False
    assert s_w["numel"] == 0
    assert s_b["numel"] == 0

    flat_mask = sample["layer3"].reshape(-1)
    assert flat_mask[s_w["start"] : s_w["end"]].sum().item() == 0
    assert flat_mask[s_b["start"] : s_b["end"]].sum().item() == 0

    row_owner = sample["row_owner"].tolist()
    assert set(row_owner).issubset({-1, 2, 4, 6})
    assert phase2.SLOT_TO_OWNER["conv1.weight"] in row_owner
    assert phase2.SLOT_TO_OWNER["conv2.weight"] in row_owner


def test_decode_roundtrip_fp32_exact() -> None:
    manifest = _manifest_for_tests()
    rec3 = _pick_record(3)
    state = _state_for_record(rec3)
    sample = phase2.encode_to_three_layers(rec3, state, manifest, include_fp16=True)

    decoded = phase2.decode_layer1_to_state_dict(sample, manifest, layer1_key="layer1_fp32")
    phase2.assert_state_dict_equal(state, decoded)


def test_decode_roundtrip_fp16_tolerance() -> None:
    manifest = _manifest_for_tests()
    rec3 = _pick_record(3)
    state = _state_for_record(rec3)
    sample = phase2.encode_to_three_layers(rec3, state, manifest, include_fp16=True)

    decoded = phase2.decode_layer1_to_state_dict(sample, manifest, layer1_key="layer1_fp16")
    max_diff = 0.0
    for key in state.keys():
        diff = float((decoded[key] - state[key]).abs().max().item())
        max_diff = max(max_diff, diff)

    assert max_diff <= 1e-2


def test_classifier_slots_are_terminal() -> None:
    manifest = _manifest_for_tests()
    offsets = manifest["logical_tensor_offsets"]
    last_two = [offsets["fc1.weight"], offsets["fc1.bias"]]
    starts = [v[0] for v in last_two]
    assert starts[0] < starts[1]
    assert offsets["fc1.bias"][1] == max(v[1] for v in offsets.values())


def test_layer2_symmetric_and_deterministic() -> None:
    manifest = _manifest_for_tests()
    rec3 = _pick_record(3)
    state = _state_for_record(rec3)

    s1 = phase2.encode_to_three_layers(rec3, state, manifest, include_fp16=False)
    s2 = phase2.encode_to_three_layers(rec3, state, manifest, include_fp16=False)
    l2_1 = s1["layer2"]
    l2_2 = s2["layer2"]

    assert torch.equal(l2_1, l2_2)
    assert torch.equal(l2_1, l2_1.T)
    diag = torch.diag(l2_1)
    assert int(diag.min().item()) == 1
    assert int(diag.max().item()) == 1


def test_masked_ddpm_noising_and_loss() -> None:
    layer1 = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
    layer3 = torch.tensor([[1, 0], [0, 1]], dtype=torch.uint8)
    eps = torch.ones_like(layer1)

    xt = phase2.masked_ddpm_noising(layer1, layer3, eps, alpha_bar_t=0.25)
    assert xt[0, 1].item() == 0.0
    assert xt[1, 0].item() == 0.0

    eps_hat = eps.clone()
    loss = phase2.masked_eps_mse_loss(eps_hat=eps_hat, eps=eps, layer3=layer3)
    assert float(loss.item()) == 0.0


def test_build_subset_outputs_index(tmp_path: Path) -> None:
    out_dir = tmp_path / "phase2_subset"
    manifest_path = out_dir / "schema_manifest.json"

    scan_args = argparse.Namespace(
        phase1_dir=str(PHASE1_DIR),
        output_dir=str(out_dir),
        manifest_path=str(manifest_path),
        limit=6,
        rows=256,
        cols=13363,
    )
    scan_summary = phase2.run_scan(scan_args)
    assert scan_summary["records_scanned"] == 6

    build_args = argparse.Namespace(
        phase1_dir=str(PHASE1_DIR),
        output_dir=str(out_dir),
        manifest_path=str(manifest_path),
        limit=2,
        include_fp16=True,
        overwrite=True,
    )
    build_summary = phase2.run_build(build_args)
    assert build_summary["samples_built"] == 2

    index_path = out_dir / "index.jsonl"
    assert index_path.exists()
    lines = index_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2


def test_smoke_path_roundtrip(tmp_path: Path) -> None:
    out_dir = tmp_path / "phase2_smoke"
    manifest_path = out_dir / "schema_manifest.json"

    scan_args = argparse.Namespace(
        phase1_dir=str(PHASE1_DIR),
        output_dir=str(out_dir),
        manifest_path=str(manifest_path),
        limit=10,
        rows=256,
        cols=13363,
    )
    phase2.run_scan(scan_args)

    run_id = str(_pick_record(3)["run_id"])
    smoke_args = argparse.Namespace(
        phase1_dir=str(PHASE1_DIR),
        output_dir=str(out_dir),
        manifest_path=str(manifest_path),
        run_id=run_id,
    )
    summary = phase2.run_smoke(smoke_args)
    assert summary["state_roundtrip_exact"] is True
    assert summary["forward_parity_exact"] is True
