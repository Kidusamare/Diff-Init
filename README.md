# Graph-Based Diffusion for Neural Network Initialization

This repository now reflects the post-Phase-1 and post-Phase-2 state of the project, plus the locked implementation plan for Phase 3.

## Status (as of 2026-03-05)

- Phase 1 is implemented and executed at scale on CNN-only MNIST models.
- Phase 2 is implemented and fully built for all accepted Phase 1 models.
- Phase 3 has a revised, decision-locked implementation plan in `docs/phase3_gnn_implementation-plan.md` and is not coded yet.

## Objective

Learn a graph-conditioned diffusion model that generates neural network initializations which converge faster than standard random initializers (for example Kaiming) on MNIST CNN architectures.

## What Changed Since the Original Proposal

- The project scope is locked to CNNs for this phase (no MLP generation pipeline in current artifacts).
- The Phase 1 optimizer and acceptance rule are fixed (`SGD + momentum`, OR acceptance rule).
- Phase 2 uses a fixed tensor schema (`256x13363`) rather than a variable-size `torch.fx` operation graph representation.
- DDPM training target/conditioning contract is now concrete:
  - Generate `layer1_fp32` (masked parameter tensor).
  - Condition on `metadata_cond`, `layer2`, and `layer3`.

## Environment

Use conda env `diff-init`.

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate diff-init
```

Latest recorded execution environment from project artifacts:

- Python: `3.10.19`
- PyTorch: `2.5.1+cu121`
- CUDA: `12.1`
- GPU: `NVIDIA RTX A5000`

## Phase 1 (Implemented): CNN Model Zoo

Implementation:

- `scripts/phase1_cnn_model_zoo.py`
- `notebooks/ModelZoo.ipynb`
- `notebooks/Phase1_CNN_Dataset_Visualization.ipynb`

Locked configuration:

- Architecture family: CNN only
- Conv blocks: `2-3`
- Channels: `{16, 32, 48, 64}`
- Kernel sizes: `{3, 5}`
- Optional pooling per block
- Head hidden dim: `{64, 128, 256}`
- Optimizer: SGD (`lr=0.03`, `momentum=0.9`)
- Acceptance rule: `train_loss < 0.01 OR val_acc > 0.98`

Current artifact state (`artifacts/phase1_model_zoo/cnn_pilot_200/summary.json`):

- `accepted_total = 3004`
- `target_accepted = 3000`
- `metadata.jsonl` rows: `3068` (`3004` accepted, `64` rejected)

Outputs:

- `artifacts/phase1_model_zoo/cnn_pilot_200/weights/{run_id}.pt`
- `artifacts/phase1_model_zoo/cnn_pilot_200/metadata.jsonl`
- `artifacts/phase1_model_zoo/cnn_pilot_200/summary.json`

Run commands:

```bash
# smoke
python scripts/phase1_cnn_model_zoo.py --mode smoke

# pilot-style run
python scripts/phase1_cnn_model_zoo.py --mode pilot --target-accepted 200 --max-attempts 5000

# full-scale run matching current artifact scale
python scripts/phase1_cnn_model_zoo.py \
  --mode pilot \
  --output-dir artifacts/phase1_model_zoo/cnn_pilot_200 \
  --target-accepted 3000 \
  --max-attempts 100000
```

Useful controls:

- `--gpu-ids 0,1`
- `--dataset-subset 12000`

## Phase 2 (Implemented): Graph Tensor Dataset for DDPM

Implementation:

- `scripts/phase2_graph_tensor_dataset.py`
- `docs/phase2_graph_tensor_schema.md`
- `tests/test_phase2_graph_tensor_dataset.py`

Fixed schema (`graph_tensor_v1`):

- Geometry: `rows=256`, `cols=13363`, capacity `3,420,928`
- Layer 1:
  - `layer1_fp32` canonical packed parameters (decode target)
  - optional `layer1_fp16` cache (for throughput)
- Layer 2: `256x256` undirected binary adjacency (`uint8`)
- Layer 3: `256x13363` element-wise active mask (`uint8`)
- Additional sample fields: `row_owner`, `metadata_cond`, `tensor_slices`, `schema_hash`, `source_state_sha256`
- Canonical tensor order:
  - `conv0.weight, conv0.bias, conv1.weight, conv1.bias, conv2.weight, conv2.bias, fc0.weight, fc0.bias, fc1.weight, fc1.bias`
- Classifier invariance:
  - `fc1.weight` and `fc1.bias` are fixed terminal slots

Current artifact state (`artifacts/phase2_graph_tensors/cnn_v1`):

- Manifest hash: `976baab752da7465e61586fe88270cea3991f2b3f4ee1046d28e1e13d1990809`
- `records_targeted = 3004`, `samples_built = 3004`
- `index.jsonl` rows: `3004`
- Dataset size on disk: `68G`
- Smoke parity (2026-03-04T18:55:30+00:00):
  - `state_roundtrip_exact = true`
  - `forward_parity_exact = true`
  - `fp16_roundtrip_allclose = true`

Run commands:

```bash
# 1) scan
python scripts/phase2_graph_tensor_dataset.py \
  --mode scan \
  --phase1-dir artifacts/phase1_model_zoo/cnn_pilot_200 \
  --output-dir artifacts/phase2_graph_tensors/cnn_v1

# 2) build
python scripts/phase2_graph_tensor_dataset.py \
  --mode build \
  --phase1-dir artifacts/phase1_model_zoo/cnn_pilot_200 \
  --output-dir artifacts/phase2_graph_tensors/cnn_v1

# 3) smoke
python scripts/phase2_graph_tensor_dataset.py \
  --mode smoke \
  --phase1-dir artifacts/phase1_model_zoo/cnn_pilot_200 \
  --output-dir artifacts/phase2_graph_tensors/cnn_v1

# 4) decode-check
python scripts/phase2_graph_tensor_dataset.py \
  --mode decode-check \
  --sample-path artifacts/phase2_graph_tensors/cnn_v1/smoke/sample_run_000000.pt \
  --phase1-dir artifacts/phase1_model_zoo/cnn_pilot_200 \
  --output-dir artifacts/phase2_graph_tensors/cnn_v1
```

DDPM contract (v1):

- Conditioning: `metadata_cond`, `layer2`, `layer3`
- Generation target: `layer1_fp32` (mask-aware)
- Reference utilities in `scripts/phase2_graph_tensor_dataset.py`:
  - `masked_ddpm_noising(...)`
  - `masked_eps_mse_loss(...)`

## Phase 3 (Planned, Not Implemented Yet): Graph Diffusion Denoiser

Source of truth:

- `docs/phase3_gnn_implementation-plan.md`

Locked planning decisions:

- Data and features:
  - Train from `layer1_fp32` only (not `layer1_fp16`)
  - Global normalization first (`norm_stats.json`), with per-owner diagnostic
  - Explicit `node_mask`, `active_frac`, and `row_owner_id` embedding features
  - Convert `layer2` to sparse `edge_index` and cache it
- Diffusion schedule:
  - Cosine beta schedule (Nichol & Dhariwal style), `T=1000`
- Model:
  - Input projection uses `[xt | owner_emb | active_frac | t_emb | cond_proj]`
  - `TransformerConv` backbone (`K=4`, `heads=4`, hidden dim `256`)
  - FiLM-style conditioning after each message-passing block
  - Shared decoder MLP `256 -> 1024 -> 13363`, then element mask
- Training:
  - Masked epsilon MSE objective
  - AdamW (`lr=1e-4`, `weight_decay=1e-4`)
  - Warmup + cosine LR schedule
  - EMA model (`decay=0.9999`) for sampling/eval
  - Gradient clipping `1.0`
  - DDP on 8 GPUs, start with `batch_per_gpu=1` and gradient accumulation
- Evaluation:
  - 10% stratified validation split by `num_conv_blocks`
  - Periodic zero-shot MNIST accuracy checks
  - Memorization check via nearest-neighbor cosine similarity
  - Convergence-speed comparison vs Kaiming (steps-to-threshold)

Plan-review check (2026-03-05):

- A 20-sample audit of current Phase 2 tensors measured `layer2` density at `~0.943` (min `0.941`, max `0.947`), so adjacency sparsification is required before Phase 3 model training.

Required pre-coding gates (from plan):

1. Audit `layer2` density on random samples.
2. Build stable `owner_vocab` from `row_owner`.
3. Compute global normalization stats and verify normalized batch mean/std.
4. Run per-owner normalization diagnostic.
5. Confirm `metadata_cond` shape/dtype before sizing conditioning modules.

## Phase 4 (Future): Generation & Initialization
*Objective: Use the trained model to initialize a brand new network.*

### 4.1 The Initialization Process
1.  **Define New Architecture:** Instantiate a standard PyTorch model (e.g., a generic 3-layer MLP).
2.  **Build Graph:** Convert it to the graph representation (nodes + edges).
3.  **Initialize Noise:** Fill the weights in the graph nodes with pure Gaussian noise $x_T \sim \mathcal{N}(0, I)$.
4.  **Reverse Diffusion (Denoising):**
    *   Iterate from $T \to 0$.
    *   At each step, use the GNN to predict the noise and subtract it (following the DDPM sampler).
5.  **Load Weights:** Extract the final "clean" weights from the graph nodes and `load_state_dict` into the PyTorch model.

---

## Phase 5 (Future): Evaluation & Experiments
*Objective: Prove that this initialization is better than random/Xavier.*

### Experiment 1: Convergence Speed (In-Distribution)
*   **Setup:** Take an architecture seen during training (e.g., 3-layer MLP).
*   **Methods:**
    1.  Kaiming Initialization (Baseline).
    2.  Graph Diffusion Initialization (Ours).
*   **Protocol:** Train both models on MNIST for 5 epochs.
*   **Metric:** Plot Training Loss vs. Batch Index.
*   **Success Criteria:** Our method should start with higher accuracy (potentially >80% at epoch 0) and reach convergence faster.

### Experiment 2: Generalization (Out-of-Distribution)
*   **Setup:** Define an architecture **NOT** seen in the training set (e.g., a weird depth or width).
*   **Hypothesis:** Because the GNN learned "local rules" (e.g., "how edges form"), it should generate decent weights even for a new topology.
*   **Metric:** Accuracy at Initialization (before any training).

### Experiment 3: "Few-Shot" Optimization
*   **Setup:** Can the model optimize a network without gradients?
*   **Method:** Run the reverse diffusion process conditioned on a "High Accuracy" class token (if implemented) or simply rely on the prior. Check the accuracy of the generated weights without *any* SGD training.

---

## Technical Notes & Potential Pitfalls

1.  **Normalization:** Neural network weights can have very small variances (e.g., $10^{-2}$). You **must** normalize the weights (scale them to unit variance) before feeding them into the diffusion model, and denormalize them after generation.
2.  **Permutation Symmetry:** By using a GNN, we theoretically solve the permutation problem because the GNN is permutation equivariant. However, ensure the node features do not contain absolute positional indices (e.g., "I am Node #5"). Relative features only.
3.  **Memory:** If the graph is too big, the GNN will OOM (Out Of Memory). Stick to MNIST-sized models for this initial research.
