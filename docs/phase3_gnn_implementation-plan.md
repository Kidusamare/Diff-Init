# Phase 3 Implementation Plan: Graph Diffusion Denoiser (Revised)

---

## 0. Restate the Problem Precisely

You have 3004 samples. Each sample is a graph where:
- **Nodes** = 256 parameter slots (rows of `layer1_fp32`)
- **Node features** = the 13363-dim parameter vector for that slot (noisy during training) + `row_owner_id` embedding + `active_frac` signal
- **Edges** = `layer2` (256×256 binary adjacency, sparse by construction via architecture DAG adjacency)
- **Active nodes** = `layer3` (256×13363 mask) + `node_mask` (256-dim binary, node-level)
- **Conditioning** = `metadata_cond` via FiLM-style modulation

The DDPM learns to denoise node-level parameter vectors, conditioned on graph topology and metadata. At inference, you start from pure Gaussian noise on all 256 active nodes and run reverse diffusion to get a full initialized weight tensor.

---

## 1. Data Pipeline

### 1.1 What to load per sample
From each `.pt` file load:
- `layer1_fp32` → shape `[256, 13363]` — this is `x0`, the clean target
- `layer2` → shape `[256, 256]` uint8 — adjacency matrix, convert to edge index
- `layer3` → shape `[256, 13363]` uint8 — element-wise active mask, cast to float32
- `row_owner` → per-node categorical label identifying which logical tensor each row belongs to (e.g. `conv0.weight`, `conv0.bias`, `fc0.weight`, etc.)
- `metadata_cond` → graph-level conditioning vector

Do **not** load `layer1_fp16` during training. Use fp32 throughout for numerical stability. fp16 exists for throughput caching but introduces quantization error into training targets.

### 1.2 Normalization — critical

Weight values in `layer1_fp32` will have very small variance (~0.01–0.05). Raw diffusion on these values will fail because the noise schedule is calibrated to unit-variance data.

**Decision: Global normalization first, with per-owner diagnostic.**

Step 1 — compute global statistics before any training:
- Collect all active entries across all 3004 samples using `layer3` as the mask
- Compute global `μ` and `σ` over these entries
- Store as dataset-level constants in a `norm_stats.json` manifest

Step 2 — run a per-owner diagnostic immediately after:
- For each unique `row_owner_id`, compute `μ_owner` and `σ_owner` over active entries belonging to that owner across the full dataset
- Log these to a table and inspect before training
- If any owner group has a `σ` more than 5× the global `σ`, switch to per-owner normalization for that group

Why global first: per-sample normalization destroys relative scale information between layer slots. Global normalization preserves it. Per-owner normalization is more correct but adds complexity — only introduce it if the diagnostic shows it's necessary.

Normalization formula:
```
x0_norm = (layer1_fp32 - μ) / σ
```
Denormalization after generation:
```
x_generated = x0_norm * σ + μ
```

**Sanity check before training starts:** print mean and std of a batch of `x0_norm` — should be ~0 and ~1. If not, normalization is broken and do not proceed.

### 1.3 Edge index construction — sparse by design

**Decision: `layer2` must be sparse by construction. Audit density before using it.**

Before building the dataset, load 20 random samples and compute edge density:
```python
density = layer2.float().mean().item()  # fraction of 256*256 that are 1s
```
If density > 0.20, the graph is too dense — attention sees everything and topology is useless.

**Required sparsity rules for `layer2`:**
- Self-loops on every node (always)
- Edges between rows whose `row_owner` ids are adjacent in the architecture DAG (e.g. `conv0` → `conv1` → `fc0`), not "same owner connects to same owner"
- Optionally: connect contiguous rows within the same owner (row `i` to row `i+1`) to preserve local packing structure

Why: if same-owner rows all connect to each other, a 3-block CNN with 64 channels per block produces a near-complete graph among those rows. The GNN then has no topological signal to exploit and you pay the compute cost for nothing.

Convert `layer2` to COO edge index once at dataset construction time, not in the training loop:
```python
edge_index = layer2.nonzero(as_tuple=False).t().contiguous()  # [2, E]
```

**Decision: Precompute and cache edge_index to disk.**
Why: Converting 3004 dense `[256,256]` matrices at every run is wasteful. Do it once, save as `{run_id}_edge_index.pt` alongside the sample files.

### 1.4 Node-level mask

**Decision: Derive and store `node_mask` explicitly.**
```python
node_mask = (layer3.sum(dim=1) > 0).float()  # [256]
```
This is 1 for active parameter slots, 0 for fully padded rows. Store it in the `Data` object.

Why: `layer3` is element-wise. During graph operations (attention masking, pooling, loss reduction) you need to know which nodes are entirely inactive. Computing this on the fly every forward pass is wasteful and error-prone.

### 1.5 Active fraction signal per node

**Decision: Compute `active_frac` per node as a scalar input signal.**
```python
active_frac = layer3.mean(dim=1)  # [256], values in [0, 1]
```
This tells the model "this row is 30% filled" vs "this row is fully active." Concatenate it into the input projection.

Why: after masking `xt` with `layer3`, the model sees zeros for inactive entries but has no explicit signal about *why* they are zero. `active_frac` gives it that signal cheaply without passing the full 13363-dim mask through the network.

### 1.6 Row owner embedding

**Decision: Embed `row_owner_id` as a categorical feature per node.**

Map each logical owner (e.g. `conv0.weight`, `conv0.bias`, `conv1.weight`, ..., `padded`) to an integer ID. Embed into 32 dims via a learned `nn.Embedding`. Concatenate into the input projection.

Why: without this, nodes that belong to different logical tensors but happen to have similar parameter values are indistinguishable to the model. The GNN cannot learn "conv weights behave differently from bias terms" if all nodes look the same structurally. This is the single most important addition from the critique — it makes the graph structure meaningful.

Build a fixed `owner_vocab` mapping at dataset construction time and save it to `norm_stats.json` so it is consistent across train/val/inference.

### 1.7 PyTorch Geometric Data container

```python
Data(
    x=x0_norm,              # [256, 13363] float32 — noisy params (set during training)
    edge_index=edge_idx,    # [2, E] long
    mask=layer3,            # [256, 13363] float32 — element mask
    node_mask=node_mask,    # [256] float32 — node-level active flag
    active_frac=active_frac,# [256] float32 — fraction of active entries per node
    owner_ids=owner_ids,    # [256] long — row owner category
    cond=metadata_cond,     # [cond_dim] float32
)
```

Use `torch_geometric.loader.DataLoader` which batches graphs via disjoint union. Do not use standard PyTorch DataLoader for graph data.

---

## 2. Diffusion Schedule

### 2.1 Beta schedule

**Decision: Cosine schedule (Nichol & Dhariwal 2021), not linear.**

Why: linear schedules destroy signal too aggressively at small `t` when per-node dimensionality is high (13363 dims). Cosine schedules add noise more gradually at early timesteps, giving the model more learning signal in the near-clean regime — which is exactly where initialization quality is determined.

```python
def cosine_beta_schedule(T, s=0.008):
    steps = torch.arange(T + 1) / T
    f = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
    alpha_bar = f / f[0]
    betas = 1 - alpha_bar[1:] / alpha_bar[:-1]
    return betas.clamp(max=0.999)
```

Precompute and store `betas`, `alphas`, `alpha_bar` as buffers at schedule construction time. Do not recompute inside the training loop.

### 2.2 T value

Use `T=1000`. Standard, well-tested. Do not experiment with this until you have a working baseline.

---

## 3. Model Architecture

Three components in sequence: input projection → GNN backbone → HyperNetwork decoder.

### 3.1 Input projection

Each node's input is assembled as:
```
[xt_v (13363) | owner_emb (32) | active_frac (1) | t_emb (128) | cond_proj (128)]
→ Linear(13363 + 32 + 1 + 128 + 128, 256)
→ LayerNorm(256)
→ SiLU
```
Output: `h_v^(0)` of shape `[256]` per node.

**`row_owner_id` embedding:**
- `nn.Embedding(num_owners, 32)` where `num_owners` = size of `owner_vocab`
- Lookup by `owner_ids` per node, produces `[256, 32]` for the batch node dimension

**`active_frac` signal:**
- Scalar per node, appended directly. No projection needed — it is already meaningful as a normalized float.

**`metadata_cond` projection:**
- Small MLP: `Linear(cond_dim, 256) → SiLU → Linear(256, 128)`
- Broadcast to all 256 nodes before concatenation (graph-level → node-level)
- Why MLP not single linear: `metadata_cond` likely contains mixed categorical/continuous features from arch config. A nonlinear projection handles this better.

**Timestep embedding:**
- Sinusoidal embedding of `t` into 128 dims, identical to standard DDPM
- Broadcast to all nodes (same `t` for all nodes in a sample, as expected)

**Decision: Apply LayerNorm after the input projection linear.**
Why: the input is a concatenation of tensors with very different scales (13363-dim normalized weights, a scalar fraction, 128-dim sinusoidal embedding). LayerNorm stabilizes this before message passing.

### 3.2 GNN backbone

**Decision: Use `TransformerConv` from `torch_geometric.nn`, K=4 layers, heads=4, hidden_dim=256.**

Why `TransformerConv` not a class called "GraphTransformer": PyG does not have a single stable class named `GraphTransformer`. `TransformerConv` is the well-maintained, documented layer that implements message passing with multi-head attention over `edge_index`. Anchor on behavior, not class names:
- Message passing with multi-head attention
- `edge_index` support
- Per-node hidden vectors as output

Why K=4 layers: with 2-3 conv blocks and typical CNN depths, 4 rounds of message passing is sufficient for any node to receive information from any other node in the graph. More layers risk oversmoothing — node representations converge to similar vectors.

Why heads=4: standard balance of expressivity and memory at hidden_dim=256.

**FiLM-style conditioning between layers:**

**Decision: Apply FiLM modulation using `metadata_cond` after each `TransformerConv` layer, not just at input.**

Why: simply concatenating `cond` at the input projection is weak — the conditioning signal can wash out after multiple rounds of message passing. FiLM generates per-node scale and shift from `cond` and applies them to the hidden state:
```python
gamma, beta = cond_film_mlp(cond_proj).chunk(2, dim=-1)  # each [cond_proj_dim]
h = gamma * h + beta
```
Apply after each `TransformerConv` + LayerNorm block.

Why FiLM works: it lets the conditioning signal actively modulate the magnitude and direction of representations at every layer, not just bias the input. If you find the model ignoring `metadata_cond`, this is the fix.

**Full backbone block (per layer k):**
```
h^(k+1) = TransformerConv(h^(k), edge_index)   # message passing
h^(k+1) = LayerNorm(h^(k+1) + h^(k))           # residual + norm
h^(k+1) = FiLM(h^(k+1), cond)                  # conditioning modulation
h^(k+1) = SiLU(h^(k+1))                        # activation
```

**Decision: Use LayerNorm not BatchNorm.**
Why: BatchNorm computes statistics across the batch dimension. For graph data batched via disjoint union, batch statistics are computed across nodes from different graphs with different active counts — this is semantically wrong. LayerNorm normalizes per-node, which is correct.

**Decision: Apply `node_mask` to zero out padded nodes after each layer.**
```python
h = h * node_mask.unsqueeze(-1)
```
Why: fully padded nodes should not contribute to message passing. Without this, padded nodes send garbage messages to their neighbors.

### 3.3 HyperNetwork decoder

After K rounds of message passing, each node has `h_v` of dim 256. Map back to 13363-dim noise prediction.

**Decision: Shared direct projection MLP, output size 13363, then apply element mask.**

```
h_v [256] → Linear(256, 1024) → SiLU → Linear(1024, 13363) → eps_hat_v [13363]
eps_hat_v = eps_hat_v * mask_v   # zero out inactive elements
```

**Decision: Share decoder weights across all nodes.**
Why: one MLP decodes all 256 nodes. This is the HyperNetwork principle — one generator conditioned on the node's learned representation. Per-node decoders would multiply parameters by 256 and overfit catastrophically on 3004 samples.

Why 1024 intermediate: sufficient capacity to map from 256-dim compressed representation back to 13363-dim space without being so wide that it overfits.

Why not chunking: max slot size is fixed at 13363 by the schema. Chunking adds coordinate embedding complexity with no benefit when output size is already fixed.

Why SiLU: smoother gradients than ReLU, standard in modern diffusion models.

---

## 4. Training Loop

### 4.1 Loss

Primary loss — masked MSE on epsilon:
```python
loss = ((eps_hat - eps) ** 2 * mask).sum() / mask.sum()
```

Why divide by `mask.sum()`: divides by total active entries in the batch, not by `B * 256 * 13363`. This keeps loss magnitude stable regardless of how many active entries are in the batch. Inactive entries are zeroed by the mask and contribute nothing.

Debug metric — x0 reconstruction MSE (do not optimize, only log):
```python
x0_hat = (xt - sqrt(1 - alpha_bar[t]) * eps_hat) / sqrt(alpha_bar[t])
x0_recon_loss = ((x0_hat - x0) ** 2 * mask).sum() / mask.sum()
```
Log this every epoch. If it is not decreasing alongside epsilon loss, something is broken in the forward process or normalization. This is a debugging instrument, not a training objective.

### 4.2 Optimizer

**AdamW, lr=1e-4, weight_decay=1e-4.**

Why AdamW: standard Adam applies weight decay incorrectly by decaying the adaptive learning rate rather than the weights. AdamW fixes this. At your model size and dataset size, proper regularization matters.

Why lr=1e-4: conservative starting point for diffusion. Increase to 3e-4 if loss does not move in the first 5 epochs.

### 4.3 LR schedule

**Cosine annealing with linear warmup: 1000 steps warmup, then cosine decay to 1e-6.**

Why warmup: `TransformerConv` attention weights are randomly initialized. Jumping to full lr immediately causes unstable attention patterns and potentially divergent loss in early training.

### 4.4 EMA

**Decision: Maintain EMA of model weights during training. Use EMA weights exclusively for sampling and evaluation.**

Why EMA: diffusion model samples are significantly more stable when taken from the EMA model vs the live model. The live model oscillates around a good solution; EMA smooths this into a more consistent generative distribution. This is an industry-standard trick with high ROI for minimal implementation cost.

Use `decay=0.9999`. Update after every optimizer step:
```python
for ema_param, param in zip(ema_model.parameters(), model.parameters()):
    ema_param.data = decay * ema_param.data + (1 - decay) * param.data
```
Never backprop through the EMA model. Only use it for `sample.py` and `eval.py`.

### 4.5 Gradient clipping

Clip to norm 1.0. Standard for diffusion models. Prevents exploding gradients during early training when the model is far from convergence.

### 4.6 Multi-GPU strategy

**Decision: PyTorch DDP across all 8 A5000s.**

Why DDP over DataParallel: DataParallel has a single-process bottleneck on the host GPU and uneven VRAM usage. DDP spawns one process per GPU and synchronizes via all-reduce — scales linearly.

**Decision: Start at `batch_per_gpu=1` with `gradient_accumulation_steps=4`, giving effective batch=32.**

Why not batch_per_gpu=4 as originally planned: the memory estimate of 13MB per sample only accounts for the input tensor. Activation memory from `TransformerConv` attention, the decoder's 256→1024→13363 projection for all 256 nodes, gradients, and AdamW optimizer state (2× parameter count) will push VRAM substantially higher. Profile on one GPU first:
```bash
CUDA_VISIBLE_DEVICES=0 python train.py --batch_per_gpu 1 --profile
```
Scale `batch_per_gpu` up (2, then 4) only after confirming VRAM headroom.

### 4.7 Checkpointing and logging

- Save full checkpoint (model, EMA model, optimizer, scheduler, epoch) every 10 epochs
- Log every epoch: train loss, val loss, x0 reconstruction loss, gradient norm
- Log to both stdout and a `training_log.jsonl` file for easy plotting later

### 4.8 Number of epochs

Start with 100 epochs. Watch val loss — if still decreasing at epoch 100, extend to 200. Do not set a fixed budget before seeing the curve.

---

## 5. Evaluation

### 5.1 Validation set

**Decision: Hold out 10% of samples (300 models) stratified by `num_conv_blocks`.**

Why stratified: ensures val set covers all architecture types. A random split might accidentally over-represent 2-block CNNs in train and under-represent them in val, making val loss misleading.

Compute val loss every epoch using the EMA model. If val loss diverges from train loss after ~epoch 30, you are overfitting — increase weight decay or reduce decoder hidden size first before touching the GNN.

### 5.2 Zero-shot MNIST accuracy

Every 25 epochs, using the EMA model:
1. Run full reverse diffusion for 5 held-out architectures
2. Load generated weights into a fresh PyTorch CNN via `load_state_dict`
3. Evaluate MNIST accuracy with no SGD training

Success thresholds:
- >10% (random baseline): model outputs non-garbage
- >20%: model is learning something about weight distributions
- >50%: strong signal
- >80%: exceptional — near-final weight quality

### 5.3 Memorization check — non-negotiable

**Decision: Run nearest-neighbor cosine similarity check alongside every zero-shot eval.**

For each of the 5 generated samples, compute cosine similarity to every training sample in normalized flattened weight space. Report the max similarity (nearest neighbor distance).

```python
gen_flat = generated_weights.flatten()
nn_sim = max(F.cosine_similarity(gen_flat, train_sample.flatten(), dim=0)
             for train_sample in train_set)
```

If `nn_sim > 0.95` consistently, the model is memorizing training examples, not learning a generative distribution. Zero-shot accuracy in that case is meaningless.

Why this matters: you trained on final converged weights. A model that memorizes will still produce high zero-shot accuracy. You need to distinguish "generated a good weight distribution" from "retrieved a training example."

### 5.4 Steps-to-threshold comparison

For architectures where zero-shot accuracy is promising, run the actual hypothesis test:
- Initialize with generated weights (ours) vs Kaiming (baseline)
- Train both on MNIST for 5 epochs
- Plot training loss vs batch index for both

This is the primary result that ties back to the stated hypothesis. Run it for at least 3 seeds per architecture.

---

## 6. Reverse Diffusion Sampler

For inference (generating weights for a new architecture):

1. Build graph for target architecture: nodes, `edge_index`, `layer3`, `node_mask`, `active_frac`, `owner_ids`, `metadata_cond`
2. Initialize `xT ~ N(0, I)`, shape `[256, 13363]`
3. Zero out inactive entries: `xT = xT * layer3`
4. For `t = T down to 1` using **EMA model**:
   - Predict `eps_hat = ema_model(xt, t, edge_index, mask, node_mask, cond)`
   - Compute `x_{t-1}` using DDPM posterior:
     ```
     x_{t-1} = (1/sqrt(alpha_t)) * (xt - (beta_t/sqrt(1-alpha_bar_t)) * eps_hat)
              + sqrt(beta_t) * z,   where z ~ N(0,I) if t > 1 else 0
     ```
   - Re-apply element mask: `x_{t-1} = x_{t-1} * layer3`
   - Re-apply node mask: `x_{t-1} = x_{t-1} * node_mask.unsqueeze(-1)`
5. Denormalize: `x0 = x0_norm * σ + μ`
6. Reconstruct `state_dict` using `tensor_slices` from the sample metadata
7. `model.load_state_dict(reconstructed_weights)`

**Decision: Re-apply both masks at every denoising step.**
Why: without this, inactive entries accumulate small noise increments across 1000 steps and produce non-zero garbage that corrupts `load_state_dict`. Both the element mask and node mask must be applied consistently.

**Decision: Use precomputed `alpha`, `alpha_bar`, `beta` buffers, not recomputed at inference.**
Why: floating point consistency. Recomputing the schedule at inference time on a different device or with different precision can introduce subtle numerical differences that shift the denoising trajectory.

---

## 7. Failure Mode Diagnostics

**Normalization broken:** generated weights have wrong scale (near-zero or exploding). Fix: verify `x0_norm` has mean ~0 and std ~1 across a batch before training starts.

**Loss not decreasing:** lr too high or input projection collapsing. Fix: log gradient norm every 100 steps. If norm is exploding, reduce lr. If norm is near-zero, check for dead SiLU activations in the projection.

**Graph structure has no effect:** model ignores `edge_index` and produces same output regardless of topology. Fix: log `TransformerConv` attention weight entropy — if it is uniform across all neighbors for all nodes, the attention is not specializing. Verify `row_owner_id` embeddings are being updated during training (check gradient flow through `nn.Embedding`).

**Samples collapse to mean:** model outputs nearly identical weights for all generated samples. Fix: this usually means the model learned the mean of the training distribution and ignores the noise input. Check that `xT` is actually random at inference (verify `torch.randn` is seeded differently per sample). Also check that `T` is large enough to fully destroy signal — print `alpha_bar[T]`, should be ~0.

**CUDA OOM:** reduce `batch_per_gpu` to 1 first. If still OOM, reduce decoder hidden from 1024 to 512. Do not touch `hidden_dim=256` or `K=4` until you have confirmed the pipeline runs end-to-end.

**Memorization:** `nn_sim > 0.95` in the memorization check. Fix: increase weight decay to 1e-3, add dropout (0.1) after each `TransformerConv` layer, reduce number of training epochs.

**Zero-shot accuracy stuck at 10%:** diffusion is not producing usable weights. First check: print `state_dict` statistics of a generated model (mean, std per layer) and compare to a converged model from your zoo. If scales are wrong, normalization or denormalization is broken.

---

## 8. File Structure

```
phase3/
  dataset.py     # GraphTensorDataset: loading, normalization, edge_index,
                 # node_mask, active_frac, owner_ids, norm_stats.json
  schedule.py    # cosine_beta_schedule, alpha_bar precomputation
  model.py       # InputProjection (with owner embedding + active_frac),
                 # TransformerConvBackbone (with FiLM), HyperNetworkDecoder
  train.py       # DDP training loop, EMA, checkpointing, logging,
                 # gradient accumulation, x0 debug metric
  sample.py      # reverse diffusion sampler, mask re-application,
                 # denormalization, state_dict reconstruction
  eval.py        # zero-shot MNIST accuracy, memorization check,
                 # steps-to-threshold vs Kaiming
  utils.py       # owner_vocab builder, per-owner normalization diagnostic,
                 # layer2 density audit
```

---

## 9. Pre-coding Checklist

Before writing any model code, run these in order:

1. **Audit `layer2` density** across 20 samples — if >0.20, fix sparsity before proceeding
2. **Build `owner_vocab`** from `row_owner` across all 3004 samples — confirm stable mapping
3. **Compute global normalization stats** — verify `x0_norm` mean ~0, std ~1
4. **Run per-owner normalization diagnostic** — log `μ_owner`, `σ_owner` per group
5. **Confirm `metadata_cond` shape and dtype** — needed to size the cond projection MLP

Only after all five pass should you open `model.py`.