from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch


MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "phase2_graph_tensor_dataset_v2.py"
SPEC = importlib.util.spec_from_file_location("phase2_graph_tensor_dataset_v2", MODULE_PATH)
phase2_v2 = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
sys.modules["phase2_graph_tensor_dataset_v2"] = phase2_v2
SPEC.loader.exec_module(phase2_v2)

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
    manifest = phase2_v2.build_manifest(records=[rec2, rec3], phase1_dir=PHASE1_DIR, rows=256, cols=13363)
    phase2_v2.load_manifest  # smoke use to keep linter quiet on dynamic import
    return manifest


def test_manifest_v2_invariants() -> None:
    manifest = _manifest_for_tests()
    assert manifest["schema_version"] == phase2_v2.SCHEMA_VERSION
    assert manifest["graph_contract"]["row_nodes"] == 256
    assert manifest["graph_contract"]["slot_nodes"] == 10
    assert manifest["slot_feature_names"] == list(phase2_v2.SLOT_FEATURE_NAMES)
    assert manifest["row_feature_names"] == list(phase2_v2.ROW_FEATURE_NAMES)
    assert manifest["slot_struct_edge_type_map"] == phase2_v2.SLOT_STRUCT_EDGE_TYPE_MAP


def test_overlap_accounting_and_decode_exactness() -> None:
    manifest = _manifest_for_tests()
    rec3 = _pick_record(3)
    state = _state_for_record(rec3)
    sample = phase2_v2.encode_to_rowslot_hetero(rec3, state, manifest, include_fp16=False)
    details = phase2_v2._row_slot_overlap_details(sample=sample, manifest=manifest)
    audit = phase2_v2._compute_overlap_audit(sample=sample, manifest=manifest, original_state_dict=state)
    rows, cols = tuple(sample["layer3"].shape)
    row_active = torch.as_tensor(sample["layer3"], dtype=torch.long).sum(dim=1)
    padding_cells = cols - details["capacity_cells_per_row"]

    assert audit["hard_failures"] == []
    assert torch.equal(details["capacity_cells_per_row"] + padding_cells, torch.full((rows,), cols, dtype=torch.long))
    assert torch.equal(details["active_cells_per_row"], row_active)
    assert max(len(slots) for slots in details["row_overlap_slots"]) <= 4
    assert int(audit["warning_metrics"]["row_overlap_count_max"]) == 4

    for slot_id, slot_name in enumerate(phase2_v2.phase2_v1.LOGICAL_TENSOR_ORDER):
        slot_capacity = int(manifest["logical_tensor_capacities"][slot_name])
        slot_numel = int(sample["tensor_slices"][slot_name]["numel"])
        assert int(details["capacity_cells_per_slot"][slot_id].item()) == slot_capacity
        assert int(details["active_cells_per_slot"][slot_id].item()) == slot_numel


def test_v2_build_and_smoke_subset(tmp_path: Path) -> None:
    out_dir = tmp_path / "phase2_v2_subset"
    manifest_path = out_dir / "schema_manifest.json"

    scan_summary = phase2_v2.run_scan(
        argparse.Namespace(
            phase1_dir=str(PHASE1_DIR),
            output_dir=str(out_dir),
            manifest_path=str(manifest_path),
            limit=8,
            rows=256,
            cols=13363,
        )
    )
    assert scan_summary["schema_version"] == phase2_v2.SCHEMA_VERSION

    audit_summary = phase2_v2.run_overlap_audit(
        argparse.Namespace(
            phase1_dir=str(PHASE1_DIR),
            output_dir=str(out_dir),
            manifest_path=str(manifest_path),
            limit=8,
        )
    )
    assert audit_summary["passed_hard_failures"] is True

    build_summary = phase2_v2.run_build(
        argparse.Namespace(
            phase1_dir=str(PHASE1_DIR),
            output_dir=str(out_dir),
            manifest_path=str(manifest_path),
            limit=4,
            include_fp16=True,
            overwrite=True,
        )
    )
    assert build_summary["samples_built"] == 4
    assert (out_dir / "overlap_audit.json").exists()

    index_rows = [json.loads(line) for line in (out_dir / "index.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(index_rows) == 4
    sample = torch.load(Path(index_rows[0]["sample_path"]), map_location="cpu", weights_only=False)
    assert "layer2" not in sample
    assert tuple(sample["slot_features"].shape) == (10, len(phase2_v2.SLOT_FEATURE_NAMES))
    assert tuple(sample["row_features_static"].shape) == (256, len(phase2_v2.ROW_FEATURE_NAMES))

    smoke_summary = phase2_v2.run_smoke(
        argparse.Namespace(
            phase1_dir=str(PHASE1_DIR),
            output_dir=str(out_dir),
            manifest_path=str(manifest_path),
            run_id=None,
        )
    )
    assert smoke_summary["state_roundtrip_exact"] is True
    assert smoke_summary["forward_parity_exact"] is True
