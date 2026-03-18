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

---

## 10. Implementation Notes After Baseline Run

These notes record what actually happened once the baseline plan above was implemented and exercised on the full dataset.

### 10.1 What completed

- Full prep build completed on all `3004` Phase 2 samples, producing `2703` train and `301` validation samples under `artifacts/phase3_graph_diffusion/cnn_v1_fullprep/prep`.
- The sparse graph construction path worked as intended and reduced sampled graph density from roughly `0.943` in dense Phase 2 `layer2` to roughly `0.0193` in the Phase 3 sparse `edge_index`.
- Single-GPU train smoke, sample smoke, 2-GPU DDP smoke, and 8-GPU DDP smoke all completed successfully.
- A full 8-GPU training run completed for `100` epochs and wrote checkpoints every `10` epochs under `artifacts/phase3_graph_diffusion/cnn_v1_fulltrain_p2p_off/train/checkpoints/`.
- Eval code was implemented and run on the finished `epoch_100.pt` checkpoint.

### 10.2 Runtime constraint discovered on this machine

Multi-rank full-prep training beyond 2 GPUs required:

```bash
NCCL_P2P_DISABLE=1
```

Without that setting, the initial 8-GPU launch failed before epoch 1 during DDP/NCCL startup with parameter verification inconsistency and watchdog timeout behavior. With `NCCL_P2P_DISABLE=1`, both 4-GPU and 8-GPU smokes passed and the 100-epoch 8-GPU run completed normally.

### 10.3 Training outcome

The full 100-epoch run improved diffusion validation loss materially:

- early corrected 8-GPU run: `val_loss ~= 1.019`
- late full run: best recent `val_loss ~= 1.00043` at epoch `99`
- final epoch `100`: `train_loss = 3.95798`, `val_loss = 1.00077`, `global_step = 8500`

This is enough to say the implemented diffusion/GNN pipeline is numerically functioning and is trainable at full scale.

However, `x0` reconstruction remained highly erratic throughout training, which was an early warning that lower diffusion loss was not translating into useful reconstructed weights.

### 10.4 Evaluation outcome

Fast-sampler eval (`32` reverse steps) on the finished `epoch_100` checkpoint remained poor:

- zero-shot generated validation accuracy on 5 held-out models stayed near random: roughly `0.0758` to `0.1203`
- the corresponding held-out source models stayed near `0.9827` to `0.9877`
- nearest-train cosine similarity stayed very low: roughly `0.0018` to `0.0100`

Interpretation:

- the model is not simply memorizing training weights
- the current setup is still not generating useful initializations

### 10.5 Downstream failure mode

The most important failure signal is not diffusion loss. It is downstream optimization behavior.

On held-out `run_000021`, generated initialization from `epoch_100` still diverged under SGD at step `2` with `NaN` loss for all three tested seeds, while Kaiming stayed stable and crossed the Phase 1 acceptance threshold at step `844` for all three seeds.

This means the current baseline should be treated as:

- infrastructure success
- training success at the numerical level
- generation failure at the initialization-quality level

### 10.6 Practical conclusion

Do not spend more epochs on the current baseline as the default next move. The full 100-epoch run already showed that better diffusion validation loss alone does not solve the actual initialization problem.

The next work should change the setup, not just the training duration.

---

## 11. Next Step Plan: Setup V2

The next iteration should focus on fixing scale restoration, node identity, and training target alignment before changing backbone depth or graph topology again.

### 11.1 First diagnostic before retraining

Before changing training code, run a tiny evaluation against the finished `epoch_100` checkpoint using the full `1000` DDPM reverse steps on `1-2` held-out samples.

Why:

- current eval used the fast `32`-step sampler
- we should explicitly rule out "the checkpoint is acceptable but the fast sampler is too lossy"
- if the full-step sampler is still near-random and still diverges downstream, the problem is clearly the learned setup, not just the shortened sampling path

### 11.2 Change normalization granularity

Move from global normalization to per-slot normalization.

Why:

- current `row_owner` groups are only the coarse raw IDs `{2, 4, 6}`
- that grouping is too coarse to preserve scale differences across conv weights, biases, head weights, and classifier parameters
- the observed downstream divergence is consistent with broken or overly coarse scale restoration

Required change:

- compute normalization stats at logical-slot granularity during prep
- keep the old global stats only as a diagnostic
- use per-slot denormalization during sampling and eval

### 11.3 Upgrade node identity features

Add richer slot-aware node features instead of relying mainly on the coarse owner embedding.

Recommended additions:

- logical slot id
- weight-vs-bias flag
- row index within tensor
- rows-in-tensor or normalized row position
- tensor shape features such as fan-in and fan-out

Why:

- the current model has weak information about what each row actually represents
- a graph node corresponding to a conv kernel row and a graph node corresponding to a bias row should not be distinguished only by coarse owner grouping and active fraction

### 11.4 Change the diffusion training target

Do not keep pure epsilon prediction as the only training signal in the next setup.

Preferred options:

1. switch to `v`-prediction
2. keep epsilon prediction but add an auxiliary masked `x0` reconstruction loss

Why:

- diffusion loss improved substantially in the baseline
- useful generated `layer1` quality did not improve enough to matter
- this suggests the optimized objective is not aligned tightly enough with the thing we actually care about: stable, correctly scaled recovered weights

### 11.5 Add generation-time safety and diagnostics

Before downstream SGD, compare generated per-layer or per-slot statistics to real zoo statistics.

Required checks:

- per-slot mean
- per-slot std
- inactive-entry max absolute value
- optional per-slot rescaling experiment for debugging only

Why:

- generated models currently blow up by SGD step `2`
- we should catch pathological scale or offset issues before handing them to downstream training

### 11.6 What not to change first

Do not make these the first response:

- do not increase epochs again on the current setup
- do not enlarge the backbone first
- do not revisit sparse graph topology first

Reason:

- the baseline already trained long enough to show that lower diffusion validation loss is not the limiting factor
- the failure mode looks more like normalization/objective/identity mismatch than raw model capacity

### 11.7 Recommended experiment order

Run Setup V2 in this order:

1. full-step sampler diagnostic on baseline `epoch_100`
2. implement per-slot normalization
3. implement richer slot identity features
4. switch to `v`-prediction or epsilon plus auxiliary masked `x0` loss
5. retrain once on the full prep split
6. rerun zero-shot, memorization, and generated-vs-Kaiming eval

### 11.8 Current stance on graph representation

The current sparse graph is acceptable for the next iteration and should not be the first thing changed.

Why:

- it already fixed the main density problem from the original dense `layer2`
- the dominant observed failure is not "the model cannot propagate information across the graph"
- the stronger evidence points to scale restoration, weak node identity, and target mismatch

If Setup V2 still fails after those fixes, then revisit the graph representation in a later revision.

---

## 12. Implementation Notes After Setup V2

These notes record what happened after the `Setup V2` plan above was actually implemented and evaluated.

### 12.1 What changed in code

`Setup V2` landed the following concrete changes in the Phase 3 stack:

- prep now writes per-slot normalization statistics in `slot_stats.json`
- dataset and sampler paths use per-slot normalization / denormalization
- row-level slot features were added on top of the baseline graph inputs:
  - logical slot identity
  - bias-vs-weight signal
  - row position within slot
  - rows-per-slot signal
  - `fan_in` / `fan_out` features
- training now supports `pred_v` in addition to epsilon prediction
- eval now logs per-slot generated statistics
- the sampler was corrected to run under `torch.no_grad()` for long reverse-diffusion loops

### 12.2 Runtime outcome

`Setup V2` ran end-to-end:

- full prep rebuild completed for all `3004` samples under `artifacts/phase3_graph_diffusion/cnn_v2/prep`
- single-process smoke checks passed
- a full 8-GPU `100` epoch run completed under `artifacts/phase3_graph_diffusion/cnn_v2_fulltrain`

Final training state:

- final epoch `100`: `train_loss = 6.0098`, `val_loss = 1.7449`, `train_x0 = 0.8939`, `val_x0 = 1.0645`
- best observed validation loss in the run was at epoch `82`: `val_loss = 1.5642`
- best observed validation `x0` reconstruction was at epoch `74`: `val_x0 = 0.8951`

Because `Setup V2` used `pred_v`, these raw loss values are not directly comparable to the earlier `pred_noise` baseline. They are useful as internal training telemetry only.

### 12.3 Important diagnostic finding before judging V2

The baseline `cnn_v1` checkpoint was re-evaluated with the full `1000` reverse steps.

Result:

- it still failed badly
- generated per-slot scales were catastrophically wrong
- zero-shot accuracy stayed near random

Conclusion:

- the earlier `32`-step sampler was not the main reason `cnn_v1` failed
- the learned model / objective / normalization setup really was the problem

### 12.4 V2 zero-shot evaluation result

Quick `32`-step evaluation was run on `cnn_v2` late checkpoints.

Results:

- `epoch_080` mean generated zero-shot validation accuracy across 5 held-out models: `0.1033`
- `epoch_100` mean generated zero-shot validation accuracy across 5 held-out models: `0.1031`
- held-out source models remained near `0.9845`
- nearest-train cosine similarity remained low, so `v2` still was not memorizing

Interpretation:

- `Setup V2` did not solve zero-shot usefulness
- generated models remain near-random when evaluated without SGD

### 12.5 V2 downstream comparison result

`Setup V2` did materially improve the downstream failure mode.

On held-out `run_000021` with `epoch_080`:

- generated initialization no longer diverged
- all 3 tested seeds trained stably
- generated best val accuracy reached roughly `0.9848` to `0.9858`
- Kaiming still performed slightly better, reaching roughly `0.9858` to `0.9878`
- Kaiming matched or beat the steps-to-threshold result in every tested seed

Interpretation:

- `Setup V2` fixed the catastrophic instability from `cnn_v1`
- but it still did not produce an initializer that beats Kaiming

### 12.6 Practical conclusion

`Setup V2` should be treated as a meaningful improvement, but not a success against the project hypothesis.

What `Setup V2` fixed:

- generated weights are now numerically sane
- slot scales are no longer catastrophically wrong
- downstream SGD no longer explodes immediately

What `Setup V2` did not fix:

- zero-shot quality is still near random
- generated initialization still does not outperform Kaiming

That means the next iteration should focus on making the training objective care more about the small, high-leverage slots that matter for initialization quality.

---

## 13. Next Step Plan: Setup V3

The recommended `Setup V3` keeps the `Setup V2` graph, normalization, and conditioning machinery, and changes the objective so the model stops being dominated by the largest tensors.

### 13.1 Core hypothesis

The current training loss is still dominated by the biggest slots, especially `fc0.weight`.

Why this matters:

- large slots contribute the most active elements
- small but important tensors such as `fc1.weight`, `fc1.bias`, and other bias terms contribute far fewer elements
- a plain masked MSE over all active entries can look numerically fine while still under-training the slots that matter most for useful initialization

`Setup V2` evidence supports this:

- generated models are stable
- overall scales are reasonable
- but zero-shot is still weak and Kaiming still wins

That is exactly what you would expect if the model learned "generic safe weights" for the bulk tensors without learning the small decisive tensors well enough.

### 13.2 V3 training objective change

Replace the current global active-entry loss with a slot-balanced loss.

Required change:

- compute masked loss separately for each logical slot
- average over active slots instead of averaging over all active entries at once

Conceptually:

```python
loss_v = mean_over_active_slots( mse_slot(v_hat, v_target) )
```

Why:

- this prevents `fc0.weight` from dominating the entire objective
- it forces the model to spend comparable learning capacity on small slots

### 13.3 Add auxiliary x0 loss for V3

Keep `pred_v`, but now turn on an auxiliary slot-balanced `x0` reconstruction loss.

Recommended starting form:

```python
loss = loss_v + lambda_x0 * loss_x0
```

with `lambda_x0` in the range `0.1` to `0.25`.

Why:

- `Setup V2` already proved that `pred_v` is stable
- the next problem is not stability, it is usefulness
- an auxiliary `x0` term should make the model care more directly about reconstructing usable weights

### 13.4 Upweight the classifier/head slots

Do not treat all slots equally inside the slot-balanced objective.

Recommended first weighting:

- modest extra weight on `fc1.weight`
- modest extra weight on `fc1.bias`
- optional smaller boost on all bias slots

Why:

- these tensors are small
- they are easy to underfit
- they are disproportionately important for actual downstream behavior

This should be a targeted weighting change, not a huge heuristic schedule.

### 13.5 Keep these V2 pieces unchanged for V3

Do not change these at the start of `Setup V3`:

- keep per-slot normalization
- keep the current sparse graph
- keep the current model width/depth
- keep the current row-slot feature set
- keep `pred_v` as the primary target

Reason:

- `Setup V2` already fixed the catastrophic scale and divergence problem
- changing everything at once would destroy the signal from that progress

### 13.6 V3 evaluation protocol

Evaluate `Setup V3` in two stages:

1. quick `32`-step screen across late checkpoints to find the best checkpoint
2. full-step evaluation on the best checkpoint

Required metrics:

- zero-shot held-out accuracy
- nearest-train cosine similarity
- per-slot generated-vs-source std / mean deltas
- generated-vs-Kaiming downstream comparison

Success criterion for `Setup V3`:

- generated initialization must remain stable
- and it must at least beat or clearly match Kaiming on the downstream comparison, not merely avoid divergence

### 13.7 If V3 still fails

If `Setup V3` still produces stable-but-not-better initializations, then the next revision should finally revisit the representation itself.

The first representation-level follow-up after `Setup V3` would be:

- replace single dominant-slot row identity with a multi-slot row-mixture feature representation

But that should be deferred until after the slot-balanced objective test, because `Setup V2` already showed that objective alignment is still a more immediate issue than graph connectivity.

---

## 14. Implementation Notes After Setup V3

These notes record what happened after `Setup V3` was actually implemented and run.

### 14.1 What changed in code

`Setup V3` kept the `Setup V2` data path and model inputs, but changed the training objective:

- training now supports slot-balanced loss reduction instead of only global active-entry averaging
- the primary `pred_v` target remained unchanged
- an auxiliary slot-balanced `x0` reconstruction term was enabled
- the first tested defaults were:
  - `loss_reduction = slot_balanced`
  - `x0_loss_weight = 0.1`
  - modest extra slot weights on:
    - all bias slots
    - `fc1.weight`
    - `fc1.bias`

This was implemented specifically to test whether the remaining gap was caused by under-training small but high-leverage tensors.

### 14.2 Training outcome

The first full `Setup V3` run completed its planned `100` epochs under:

- `artifacts/phase3_graph_diffusion/cnn_v3_fulltrain`

The final epoch was:

- epoch `100`
- `global_step = 8500`
- `train_loss = 6.2301`
- `val_loss = 1.8018`
- `train_x0 = 0.8720`
- `val_x0 = 1.0235`

Among the saved checkpoints, the best validation-loss checkpoint was:

- `epoch_020.pt`
- `val_loss = 1.6411`
- `val_x0 = 0.8621`

As with `Setup V2`, these raw losses are only useful as internal training telemetry because the objective is `pred_v` plus auxiliary `x0`, not the original baseline objective.

### 14.3 Quick zero-shot evaluation result

Quick `32`-step evaluation was run on `epoch_020.pt` over 5 held-out validation models.

Results:

- mean generated zero-shot validation accuracy: `0.0991`
- mean held-out source validation accuracy: `0.9845`
- max nearest-train cosine similarity: `0.0124`
- inactive entries remained exactly zero
- generated weight scale remained sane

Interpretation:

- `Setup V3` preserved the numerical stability gained in `Setup V2`
- `Setup V3` still did not solve zero-shot usefulness
- `Setup V3` still was not memorizing training examples

### 14.4 Downstream comparison result

The decisive result came from the generated-vs-Kaiming comparison on held-out `run_000021`.

Generated initialization remained stable for all three tested seeds, but the downstream result regressed relative to `Setup V2`.

Generated best validation accuracy:

- seed `2026`: `0.9722`
- seed `2027`: `0.9752`
- seed `2028`: `0.9730`

Kaiming best validation accuracy:

- seed `2026`: `0.9858`
- seed `2027`: `0.9873`
- seed `2028`: `0.9878`

In addition:

- generated initialization never crossed the Phase 1 acceptance threshold within the 5-epoch compare budget
- Kaiming still crossed that threshold at step `844` for all three seeds

Interpretation:

- `Setup V3` did not improve usefulness
- the slot-balanced objective by itself was not the missing ingredient
- on this first test, it actually underperformed the best observed `Setup V2` downstream behavior

### 14.5 Practical conclusion after V3

The main conclusion from `Setup V3` is that objective reweighting is no longer the highest-value next lever.

What `Setup V3` confirmed:

- the pipeline can stay numerically stable under a more targeted objective
- head-slot weighting alone does not unlock useful initializations
- the remaining bottleneck is probably not "the model is ignoring small slots because of the reduction formula"

That shifts the next branch away from another loss-only change and toward the graph / representation itself.

---

## 15. Current Bottleneck Theory

The current evidence suggests that the bottleneck is now representational, not just objective-level.

### 15.1 Core theory

The model can now generate weights with plausible scale and masking behavior, but it still does not understand parameter role well enough to generate functionally useful initializations.

In other words:

- it has learned "safe-looking weight statistics"
- it has not learned the higher-order structure that makes those weights a good SGD starting point

### 15.2 Why the current graph is likely too lossy

The current row graph is still a compressed view of the parameter space:

- each diffusion node is a large packed row from the fixed `256 x 13363` representation
- rows are assigned one dominant logical slot id, even though some rows overlap multiple logical tensors because of the fixed packing
- row-to-row edges are mostly:
  - local chain edges
  - self-loops
  - anchor links within owner segments
  - anchor links across neighboring segments

This appears sufficient for:

- recovering rough per-slot scale
- preserving masks
- avoiding catastrophic divergence

But it appears insufficient for:

- representing exact tensor role
- representing cross-tensor dependencies that matter for optimization
- learning the difference between "statistically plausible" and "functionally useful"

### 15.3 Evidence supporting the bottleneck theory

The observed pattern across `v1`, `v2`, and `v3` is consistent:

- `v1` failed catastrophically because scale restoration and conditioning were too weak
- `v2` fixed scale and downstream stability
- `v3` changed the loss and still did not beat Kaiming
- nearest-train cosine similarity stayed low throughout, so this is not mainly a memorization issue

That combination strongly suggests:

- the remaining failure is not primarily in DDPM math
- not primarily in normalization
- not primarily in sampler length
- not primarily in loss weighting

The unresolved problem is that the current graph likely does not expose enough structure for the denoiser to infer what a row *means* in the network.

### 15.4 Working hypothesis for the next representation revision

The next representation revision should make tensor role explicit instead of encoding it only indirectly through row packing and a single dominant slot label.

The recommended next branch is a graph upgrade that keeps row nodes as the diffused objects, but adds a more informative conditioning structure around them.

The current best candidate is:

- keep row nodes as the objects that carry noisy / denoised `layer1`
- add logical slot nodes for tensors like:
  - `conv0.weight`
  - `conv0.bias`
  - `fc0.weight`
  - `fc1.bias`
- connect rows to slots with overlap-aware edges
- connect slots to each other with architecture-aware edges
- replace single-slot row identity with a multi-slot row-mixture representation

### 15.5 Concrete Graph V4 direction

The next graph revision should start from this shape:

1. **Row nodes**
   - remain the only nodes that carry diffused `layer1` values

2. **Slot nodes**
   - one conditioning node per logical tensor slot

3. **Row-to-slot edges**
   - weighted by overlap fraction between the packed row and the slot slice
   - optionally include row position within slot as an edge feature

4. **Slot-to-slot edges**
   - connect weight/bias pairs
   - connect adjacent layers in architecture order
   - encode classifier path relationships explicitly

5. **Light row-to-row edges**
   - keep local chain edges inside slot segments
   - do not rely on row-to-row edges as the main source of semantics

6. **Row-mixture features**
   - top-k overlapping slot ids per row
   - overlap fractions
   - normalized row position within each overlapping slot

### 15.6 Practical implication

The next high-value experiment is not:

- more epochs on `Setup V3`
- another small loss-weight tweak
- a wider/deeper backbone on the current graph

The next high-value experiment is:

- redesign the graph representation so the denoiser gets a more faithful description of tensor role and cross-slot structure

That is the current best explanation for why the model can generate stable weights without generating useful initializations.

### 15.7 Phase 2 v2 / Phase 3 v4 implementation status

This row-slot heterograph branch is now implemented in-repo.

Implemented artifacts and code paths:

- `scripts/phase2_graph_tensor_dataset_v2.py`
- `phase3/prepare.py` dual-path support for homogeneous vs `rowslot_hetero`
- `phase3/dataset.py` returning `HeteroData` for `Phase 2 v2` prep
- `phase3/model.py` `RowSlotHeteroDiffusionDenoiser` with a `HeteroConv` hybrid backbone
- `phase3/train.py`, `phase3/sample.py`, and `phase3/eval.py` dispatching on `model_kind`
- focused tests in `tests/test_phase2_graph_tensor_dataset_v2.py` and `tests/test_phase3_v4.py`

Verified smoke chain:

- Phase 2 v2 `scan` on 50 records
- Phase 2 v2 `overlap-audit` on 50 records
- Phase 2 v2 `build --limit 8`
- Phase 2 v2 `smoke`
- Phase 3 v4 `prepare audit/build/smoke`
- Phase 3 v4 one-batch train smoke
- Phase 3 v4 4-step sample smoke

Important implementation note:

- The original hard gate `no row overlaps more than 2 slots` does not hold for the current fixed packing.
- Real overlap audits show a stable maximum of `4` because the classifier tail packs slot ids `[6, 7, 8, 9]` into one boundary row.
- The audit still hard-fails on exact accounting and decode mismatches, but the overlap-count hard failure is now `>4`, with `row_overlap_count_max` tracked explicitly as a warning metric.

### 15.8 Phase 3 v4 stage-gate outcome

The full `Phase 3 v4` run is now complete:

- full prep finished on all `3004` `Phase 2 v2` samples
- full `100`-epoch `8`-GPU training completed
- quick `32`-step screens were run on checkpoints:
  - `020`
  - `040`
  - `060`
  - `080`
  - `100`
- the best quick checkpoint was `epoch_080.pt`
- the held-out downstream compare and a confirmatory full-step single-sample diagnostic were both run on `epoch_080.pt`

Observed result:

- `v4` remained numerically stable
- `v4` preserved exact masking (`inactive_abs_max = 0.0`)
- `v4` remained non-memorizing by nearest-train cosine checks
- `v4` improved slightly over archived `v2` and clearly over `v3` on mean held-out generated best validation accuracy
- `v4` still did not beat Kaiming on the actual downstream threshold metric

Held-out generated-vs-Kaiming compare summary on `run_000021`:

- `v4` generated best validation accuracy:
  - seed `2026`: `0.9883`
  - seed `2027`: `0.9847`
  - seed `2028`: `0.9850`
- Kaiming best validation accuracy:
  - seed `2026`: `0.9858`
  - seed `2027`: `0.9873`
  - seed `2028`: `0.9878`
- `v4` generated steps-to-accept:
  - `1266`
  - `1266`
  - `1266`
- Kaiming steps-to-accept:
  - `844`
  - `844`
  - `844`

Interpretation:

- this is a partial pass, not a full pass
- the row-slot heterograph helped
- but it did not solve the core usefulness problem strongly enough
- the next branch should not be another local loss tweak on the same graph

### 15.9 Recommended next branch: Phase 2 v3 / Phase 3 v5

Because `v4` was a partial pass, the next branch should follow the previously ranked schema `#2` rather than continue tuning the same row-slot heterograph.

The new branch should be:

- `Phase 2 v3`: row-slot-layer tripartite graph schema
- `Phase 3 v5`: heterograph diffusion model that consumes that schema

This branch should preserve what already works:

- fixed `256 x 13363` packing
- exact `layer1_fp32` / `layer3` decode path
- per-slot normalization
- `pred_v`
- existing sampler masking rules
- current held-out compare protocol

And it should change the representation only:

- add explicit layer nodes above slot nodes
- add slot-to-layer membership edges
- add layer-to-layer structural edges
- keep rows as the only diffused nodes

### 15.10 Why schema #2 is the next move

The row-slot graph taught the model more than the old row-only graph, but not enough.

The missing information is likely architectural role at a level above individual slots:

- whether a slot belongs to `conv0`, `conv1`, `conv2`, `fc0`, or `fc1`
- whether a layer is followed by pooling
- where the layer sits in depth order
- whether the layer is a hidden classifier layer or the output head

Slot nodes alone still force the model to reconstruct too much role information indirectly.

Layer nodes should let the denoiser reason about:

- parameter identity
- architectural position
- upstream / downstream relationships

without exploding to a full chunk-level graph.

### 15.11 Proposed graph shape for v5

Use a `HeteroData` graph with three node types:

1. `row`
   - still the only node type carrying noisy and denoised `layer1`
2. `slot`
   - one node per logical tensor slot
3. `layer`
   - one node per architectural layer role

Recommended fixed layer-node order:

1. `conv0`
2. `conv1`
3. `conv2`
4. `fc0`
5. `fc1`

Recommended edge types:

- `('row', 'local', 'row')`
- `('row', 'overlaps', 'slot')`
- `('slot', 'contains', 'row')`
- `('slot', 'belongs_to', 'layer')`
- `('layer', 'has_slot', 'slot')`
- `('layer', 'forward', 'layer')`

Deliberate simplification for the first `v5` run:

- remove direct `slot -> slot` structural edges
- let weight/bias pairing and layer adjacency be mediated through layer nodes

### 15.12 Phase 2 v3 schema requirements

`Phase 2 v3` should write a new canonical artifact root:

- `artifacts/phase2_graph_tensors/cnn_v3`

New required graph payload:

- `layer_mask`
- `layer_features`
- `slot_layer_edge_index`
- `slot_layer_edge_type`
- `layer_struct_edge_index`
- `layer_struct_edge_type`

Carry forward unchanged from `Phase 2 v2`:

- `slot_mask`
- `row_local_edge_index`
- `row_slot_edge_index`
- `row_slot_edge_attr`
- `slot_features`
- `row_features_static`
- `layer1_fp32`
- `layer3`
- `metadata_cond`
- `tensor_slices`

### 15.13 Phase 3 v5 model direction

The first `v5` run should stay conservative.

Backbone recommendation:

- keep `HeteroConv`
- keep hidden size `256`
- keep `4` blocks
- keep row decoder shape `256 -> 1024 -> 13363`

Suggested relation ops:

- `('row', 'local', 'row')`: `TransformerConv`
- `('slot', 'contains', 'row')`: `TransformerConv`
- `('row', 'overlaps', 'slot')`: `SAGEConv`
- `('slot', 'belongs_to', 'layer')`: `SAGEConv`
- `('layer', 'has_slot', 'slot')`: `SAGEConv`
- `('layer', 'forward', 'layer')`: `SAGEConv`

Keep these training choices unchanged for the first `v5` run:

- `objective = pred_v`
- `loss_reduction = entry_mean`
- `x0_loss_weight = 0.0`
- no extra head-slot weighting

The first `v5` run should isolate the graph change, just as `v4` was meant to do.

### 15.14 Phase 3 v5 decision gate

Use the same stage-gate philosophy as `v4`, but compare against the archived `v4` result first.

Immediate failure:

- any schema-accounting or decode mismatch
- any non-finite generation
- any inactive-mask violation
- any downstream divergence

Representation success:

- `v5` must beat `v4` on the held-out downstream compare
- and it should improve steps-to-accept relative to `v4`

Partial pass:

- `v5` beats `v4` but still trails Kaiming
- if that happens, schema `#2` was worthwhile, but the next branch may need either:
  - a richer layer feature set
  - or the heavier schema `#3`

Failure:

- if `v5` does not beat `v4`, stop local graph tuning on this branch and move to schema `#3` instead of recycling more loss tweaks
