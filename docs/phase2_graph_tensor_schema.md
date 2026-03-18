# Phase 2 Graph Tensor Schema (v1)

## Scope
This document defines the fixed-format conversion between Phase 1 CNN checkpoints and the Phase 2 three-layer tensor representation used by conditional DDPM.

- Schema version: `graph_tensor_v1`
- Fixed geometry: `rows=256`, `cols=13363`
- Capacity: `256 * 13363 = 3,420,928`

## Three-Layer Representation

### Layer 1
Packed parameters in row-major layout.

- Canonical field: `layer1_fp32` (`float32`, lossless decode target)
- Optional cache field: `layer1_fp16` (`float16`, training throughput)

### Layer 2
Row-level undirected adjacency matrix (`uint8`, shape `256x256`).

- Binary values (`0/1`)
- Symmetric by construction
- Diagonal set to `1`

### Layer 3
Element-wise active mask (`uint8`, shape `256x13363`).

- `1`: active parameter cell
- `0`: padding or inactive reserved cell

## Canonical Logical Order
Logical tensors are always ordered as:

1. `conv0.weight`
2. `conv0.bias`
3. `conv1.weight`
4. `conv1.bias`
5. `conv2.weight`
6. `conv2.bias`
7. `fc0.weight`
8. `fc0.bias`
9. `fc1.weight`
10. `fc1.bias`

Classifier invariance:
- `fc1.weight` and `fc1.bias` are fixed terminal logical slots in every sample.

## Flatten / Rebuild Rules

- Flatten: `tensor.detach().cpu().contiguous().view(-1)`
- Rebuild: contiguous packed slice then `.view(original_shape)`

## Packing Rules

1. Manifest stores fixed capacity per logical tensor slot (`logical_tensor_capacities`).
2. Slot offsets are fixed globally (`logical_tensor_offsets`), independent of architecture.
3. Active values fill from slot start; remaining slot area is zero.
4. For missing tensors (for example `conv2.*` in 2-block models):
- slot remains present in `tensor_slices`
- `active=false`, `numel=0`
- Layer 3 remains zero over that slot.
5. Any remaining global capacity after all logical slots is trailing global padding.

## Row Owner Rules
`row_owner` has shape `256` and dtype `int16`.

- Row owner id = logical slot id with maximum overlap for that row segment.
- Trailing rows beyond logical slot capacity use `-1`.
- Reserved inactive slots can still own rows (for stable debugging/adjacency lifting).

## Layer 2 Construction

1. Build owner-level graph over logical slots.
2. Add self-loops for every owner.
3. Add weight-bias edge within each present layer.
4. Add undirected edges across consecutive present layers (`conv0->conv1->conv2?->fc0->fc1`).
5. Lift owner graph to row graph:
- `layer2[i,j]=1` if owner adjacency is `1`
- padded owner (`-1`) rows connect only to themselves.

## Metadata Conditioning

- `metadata_cond` is a fixed-order vector derived from architecture + train hyperparameters.
- Manifest stores:
- `metadata_field_order`
- per-field normalization stats (`min`, `max`, `mean`, `std`)
- optimizer id mapping.

## Integrity and Versioning

- Manifest includes `schema_hash`.
- Every sample includes the same `schema_hash`.
- Every sample includes `source_state_sha256`.
- Any geometry or slot-capacity overflow requires new schema version (no silent resize).

## DDPM Masked Contract

Given `Layer1`, `Layer3`, and noise `eps`:

- `x0 = Layer1 * Layer3`
- `xt = sqrt(alpha_bar_t) * x0 + sqrt(1 - alpha_bar_t) * (eps * Layer3)`
- `loss = MSE((eps_hat - eps) * Layer3) / max(sum(Layer3), 1)`

Sampling guardrail:
- after each reverse step, enforce `x = x * Layer3`.

---

# Phase 2 Graph Tensor Schema (v2 Row-Slot Heterograph)

## Scope
This schema extends the fixed packing contract for `Phase 3 v4` while keeping the canonical `layer1_fp32` / `layer3` decode path unchanged.

- Schema version: `graph_tensor_v2_rowslot_hetero`
- Fixed row nodes: `256`
- Fixed slot nodes: `10`
- Output root: `artifacts/phase2_graph_tensors/cnn_v2`

## Unchanged Canonical Fields

- `layer1_fp32`
- optional `layer1_fp16`
- `layer3`
- `metadata_cond`
- `tensor_slices`
- exact decode/rebuild path back to `state_dict`

## Heterograph Payload

### Row nodes
- fixed `256`
- carry the diffused `layer1` values in Phase 3 v4

### Slot nodes
- fixed `10`
- one per canonical logical tensor slot

### Per-sample graph tensors
- `slot_mask`: `uint8[10]`
- `row_local_edge_index`: `int64[2, E_local]`
- `row_slot_edge_index`: `int64[2, E_bipartite]`
- `row_slot_edge_attr`: `float32[E_bipartite, 3]`
- `slot_struct_edge_index`: `int64[2, E_slot]`
- `slot_struct_edge_type`: `int16[E_slot]`
- `slot_features`: `float32[10, 9]`
- `row_features_static`: `float32[256, 3]`

### Row-slot edge attributes
Stored in this exact order:

1. `capacity_overlap_frac`
2. `active_overlap_frac`
3. `row_midpoint_pos_in_slot_norm`

### Slot structural edge types
- `weight_bias_pair`
- `forward_adjacent`

## Feature Tables

### Slot features
Stored in this exact order:

1. `slot_id`
2. `is_active`
3. `is_bias`
4. `layer_index`
5. `family_id`
6. `fan_in_log1p`
7. `fan_out_log1p`
8. `numel_frac_of_capacity`
9. `capacity_frac_of_global`

### Row features
Stored in this exact order:

1. `active_frac`
2. `padding_frac`
3. `row_index_norm`

## Overlap Audit

`overlap_audit.json` is written under the Phase 2 v2 output root and hard-fails on:

- row capacity accounting mismatch
- row active accounting mismatch
- slot capacity accounting mismatch
- slot active accounting mismatch
- decode roundtrip mismatch
- any row overlapping more than `4` logical slots

Important implementation note:

- The original `<=2 slots per row` assumption is false for the current fixed packing.
- Real audit runs on the classifier tail show a stable maximum overlap count of `4`, with the packed boundary row crossing slot ids `[6, 7, 8, 9]`.
- `row_overlap_count_max` is therefore tracked as an explicit warning/diagnostic metric in the audit payload.

---

# Phase 2 Graph Tensor Schema (v3 Row-Slot-Layer Tripartite)

## Scope
This schema is the planned follow-up to the `v2` row-slot heterograph for `Phase 3 v5`.

It keeps the same packed parameter contract as `v1` and `v2`, but adds an explicit architectural layer tier above logical slots.

- Schema version: `graph_tensor_v3_rowslotlayer_tripartite`
- Fixed row nodes: `256`
- Fixed slot nodes: `10`
- Fixed layer nodes: `5`
- Output root: `artifacts/phase2_graph_tensors/cnn_v3`

## Unchanged Canonical Fields

- `layer1_fp32`
- optional `layer1_fp16`
- `layer3`
- `metadata_cond`
- `tensor_slices`
- exact decode/rebuild path back to `state_dict`

## Tripartite Graph Payload

### Row nodes

- fixed `256`
- remain the only nodes that will carry diffused `layer1` values in `Phase 3 v5`

### Slot nodes

- fixed `10`
- one per canonical logical tensor slot

### Layer nodes

- fixed `5`
- one per architectural layer role in this exact order:
  1. `conv0`
  2. `conv1`
  3. `conv2`
  4. `fc0`
  5. `fc1`

### Per-sample graph tensors

- `slot_mask`: `uint8[10]`
- `layer_mask`: `uint8[5]`
- `row_local_edge_index`: `int64[2, E_local]`
- `row_slot_edge_index`: `int64[2, E_row_slot]`
- `row_slot_edge_attr`: `float32[E_row_slot, 3]`
- `slot_layer_edge_index`: `int64[2, E_slot_layer]`
- `slot_layer_edge_type`: `int16[E_slot_layer]`
- `layer_struct_edge_index`: `int64[2, E_layer]`
- `layer_struct_edge_type`: `int16[E_layer]`
- `slot_features`: `float32[10, F_slot]`
- `layer_features`: `float32[5, F_layer]`
- `row_features_static`: `float32[256, F_row_static]`

## Edge Semantics

### Row-slot edges

Stored exactly as in `v2`.

`row_slot_edge_attr` order:

1. `capacity_overlap_frac`
2. `active_overlap_frac`
3. `row_midpoint_pos_in_slot_norm`

### Slot-layer edges

Each logical slot attaches to exactly one architectural layer role.

Suggested edge types:

- `weight_member`
- `bias_member`

### Layer structural edges

Initial required edge types:

- `forward_adjacent`

Optional future extension, if needed later:

- `skip_semantic`
- `classifier_path`

The first `v3` schema should keep this minimal and only encode the actual forward order.

## Feature Tables

### Slot features

Carry forward the `v2` slot features in the same order:

1. `slot_id`
2. `is_active`
3. `is_bias`
4. `layer_index`
5. `family_id`
6. `fan_in_log1p`
7. `fan_out_log1p`
8. `numel_frac_of_capacity`
9. `capacity_frac_of_global`

### Layer features

Stored in this exact order:

1. `layer_id`
2. `is_active`
3. `family_id`
4. `depth_index_norm`
5. `in_width_log1p`
6. `out_width_log1p`
7. `kernel_size_norm`
8. `has_pool_after`
9. `is_classifier_output`

Feature intent:

- `family_id` distinguishes convolutional versus fully connected roles
- `depth_index_norm` captures position in the forward stack
- `in_width_log1p` and `out_width_log1p` describe layer scale
- `kernel_size_norm` is `0` for non-convolutional layers
- `has_pool_after` marks the conv blocks followed by pooling
- `is_classifier_output` distinguishes `fc1` from `fc0`

### Row features

Carry forward the `v2` row features in the same order:

1. `active_frac`
2. `padding_frac`
3. `row_index_norm`

## Audit Requirements

`Phase 2 v3` must preserve all `v2` overlap-accounting and decode invariants.

Additional required checks:

- every active slot connects to exactly one active layer node
- no inactive slot connects to an active layer node
- layer forward edges respect the canonical architectural order
- `slot_layer_edge_type` matches the weight-versus-bias role encoded in `slot_features`

## Design Intent

This schema exists because the `v2` row-slot heterograph was a partial pass:

- it improved stability
- it improved downstream quality over `v3`
- but it still did not beat Kaiming on steps-to-threshold

The purpose of the extra layer tier is to give the denoiser explicit architectural role information without jumping immediately to the heavier chunk-level schema.
