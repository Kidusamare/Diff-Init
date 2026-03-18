from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch


MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "phase2_graph_tensor_dataset_v3.py"
SPEC = importlib.util.spec_from_file_location("phase2_graph_tensor_dataset_v3", MODULE_PATH)
phase2_v3 = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
sys.modules["phase2_graph_tensor_dataset_v3"] = phase2_v3
SPEC.loader.exec_module(phase2_v3)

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
    return phase2_v3.build_manifest(records=[rec2, rec3], phase1_dir=PHASE1_DIR, rows=256, cols=13363)


def test_manifest_v3_invariants() -> None:
    manifest = _manifest_for_tests()
    assert manifest["schema_version"] == phase2_v3.SCHEMA_VERSION
    assert manifest["graph_contract"]["row_nodes"] == 256
    assert manifest["graph_contract"]["slot_nodes"] == 10
    assert manifest["graph_contract"]["layer_nodes"] == 5
    assert manifest["layer_order"] == list(phase2_v3.LAYER_ORDER)
    assert manifest["layer_feature_names"] == list(phase2_v3.LAYER_FEATURE_NAMES)
    assert manifest["slot_layer_edge_type_map"] == phase2_v3.SLOT_LAYER_EDGE_TYPE_MAP
    assert manifest["layer_struct_edge_type_map"] == phase2_v3.LAYER_STRUCT_EDGE_TYPE_MAP


def test_tripartite_audit_and_membership_invariants() -> None:
    manifest = _manifest_for_tests()
    rec2 = _pick_record(2)
    state2 = _state_for_record(rec2)
    sample2 = phase2_v3.encode_to_rowslotlayer_tripartite(rec2, state2, manifest, include_fp16=False)
    audit2 = phase2_v3._compute_tripartite_audit(record=rec2, sample=sample2, manifest=manifest, original_state_dict=state2)

    assert audit2["hard_failures"] == []
    assert tuple(sample2["layer_features"].shape) == (5, len(phase2_v3.LAYER_FEATURE_NAMES))
    assert tuple(sample2["layer_mask"].shape) == (5,)
    assert int(torch.as_tensor(sample2["layer_mask"], dtype=torch.long).sum().item()) == 4
    assert tuple(sample2["slot_layer_edge_index"].shape) == (2, 8)
    assert tuple(sample2["layer_struct_edge_index"].shape) == (2, 3)

    rec3 = _pick_record(3)
    state3 = _state_for_record(rec3)
    sample3 = phase2_v3.encode_to_rowslotlayer_tripartite(rec3, state3, manifest, include_fp16=False)
    audit3 = phase2_v3._compute_tripartite_audit(record=rec3, sample=sample3, manifest=manifest, original_state_dict=state3)

    assert audit3["hard_failures"] == []
    assert int(torch.as_tensor(sample3["layer_mask"], dtype=torch.long).sum().item()) == 5
    assert tuple(sample3["slot_layer_edge_index"].shape) == (2, 10)
    assert tuple(sample3["layer_struct_edge_index"].shape) == (2, 4)


def test_v3_build_and_smoke_subset(tmp_path: Path) -> None:
    out_dir = tmp_path / "phase2_v3_subset"
    manifest_path = out_dir / "schema_manifest.json"

    scan_summary = phase2_v3.run_scan(
        argparse.Namespace(
            phase1_dir=str(PHASE1_DIR),
            output_dir=str(out_dir),
            manifest_path=str(manifest_path),
            limit=8,
            rows=256,
            cols=13363,
        )
    )
    assert scan_summary["schema_version"] == phase2_v3.SCHEMA_VERSION

    audit_summary = phase2_v3.run_overlap_audit(
        argparse.Namespace(
            phase1_dir=str(PHASE1_DIR),
            output_dir=str(out_dir),
            manifest_path=str(manifest_path),
            limit=8,
            progress_every=100,
        )
    )
    assert audit_summary["passed_hard_failures"] is True

    build_summary = phase2_v3.run_build(
        argparse.Namespace(
            phase1_dir=str(PHASE1_DIR),
            output_dir=str(out_dir),
            manifest_path=str(manifest_path),
            limit=4,
            include_fp16=True,
            overwrite=True,
            progress_every=100,
        )
    )
    assert build_summary["samples_built"] == 4
    assert (out_dir / "overlap_audit.json").exists()

    index_rows = [json.loads(line) for line in (out_dir / "index.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(index_rows) == 4
    sample = torch.load(Path(index_rows[0]["sample_path"]), map_location="cpu", weights_only=False)
    assert "layer2" not in sample
    assert tuple(sample["slot_features"].shape) == (10, len(phase2_v3.phase2_v2.SLOT_FEATURE_NAMES))
    assert tuple(sample["layer_features"].shape) == (5, len(phase2_v3.LAYER_FEATURE_NAMES))
    assert tuple(sample["row_features_static"].shape) == (256, len(phase2_v3.phase2_v2.ROW_FEATURE_NAMES))

    smoke_summary = phase2_v3.run_smoke(
        argparse.Namespace(
            phase1_dir=str(PHASE1_DIR),
            output_dir=str(out_dir),
            manifest_path=str(manifest_path),
            run_id=None,
        )
    )
    assert smoke_summary["state_roundtrip_exact"] is True
    assert smoke_summary["forward_parity_exact"] is True
