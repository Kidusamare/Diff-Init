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
