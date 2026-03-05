# Research Proposal: Graph-Based Diffusion for Neural Network Initialization

## 1. Project Overview & Objective
**Goal:** Develop a generative method to initialize neural network weights that results in faster convergence than standard heuristic methods (Xavier/Kaiming).
**Core Hypothesis:** A Diffusion Model (DDPM) trained on the computational graphs of converged neural networks can learn the topological distribution of optimal parameters. Unlike random initialization, this method transfers "knowledge" from thousands of previous training runs to a new, untrained network.
**Key Innovation:** Representing the neural network as a **Graph** (using Graph HyperNetworks) rather than a vector or image, allowing the method to generalize across different architectures (e.g., varying depth, width, or layer types).

---

## Phase 1: Data Generation (The "Model Zoo")
*Objective: Create a dataset of high-quality, converged neural networks to serve as the training data for the Diffusion model.*

### 1.1 Define Architecture Space
We need a diverse set of architectures to force the model to learn general rules rather than memorizing a specific weight matrix.
*   **Target Task:** MNIST Classification (keep input/output dimensions fixed: $28 \times 28 \to 10$).
*   **Variations:**
    *   **MLPs:** Vary depth (2–5 layers) and width (32–256 units).
    *   **CNNs:** Vary kernel size (3x3, 5x5), channels (16–64), and pooling layers.
*   **Total Dataset Size:** Aim for **2,000–5,000** trained models.

### 1.2 Training Protocol
Write a script to train these networks automatically.
*   **Optimizer:** Adam or SGD with Momentum.
*   **Convergence Criteria:** Train until training loss $< 0.01$ or validation accuracy $> 98\%$.
*   **Storage:** Save the final `state_dict` (weights) and the architecture configuration (hyperparameters).
*   **Quality Control:** Discard runs that failed to converge or have low accuracy. We only want to model "success."

**Output:** A directory containing thousands of `.pt` files (converged weights) and a metadata JSON file describing the architecture of each.

---

## Phase 2: Graph Representation (The "Input")
*Objective: Convert PyTorch models into a graph format compatible with GNNs.*

### 2.1 The Graph Construction (`torch.fx`)
Use `torch.fx` to trace the computation graph of the models.
*   **Nodes:** Represent layers/operations (e.g., `nn.Linear`, `nn.Conv2d`, `F.relu`).
*   **Edges:** Represent the flow of tensors (data dependencies).

### 2.2 Node Features
Each node in the graph needs a feature vector to describe what it is.
*   **Op Embedding:** Learnable embedding for operation type (e.g., ID 0=`Linear`, ID 1=`Conv2d`, ID 2=`ReLU`).
*   **Meta-features:** Concatenate normalized scalar values: `[input_channels, output_channels, kernel_size, stride]`.
*   **The Target (The Weights):** The node must also store the **actual weight tensor**. Since shapes vary (e.g., `[64, 32]` vs `[128, 64]`), do **not** flatten them into a single vector yet. Keep them associated with the node.

---

## Phase 3: The Diffusion Architecture (Graph HyperNetwork)
*Objective: Build the "Denoising Model" that takes a noisy graph and predicts the noise.*

### 3.1 Architecture Design
The model $D_\theta(G_t, t)$ takes a graph $G$ with noisy weights at timestep $t$ and outputs the predicted noise.

**Component A: The Graph Encoder (GNN Backbone)**
*   **Input:** Node features + Sinusoidal time embedding ($t$).
*   **Layer Type:** Use a standard GNN layer (e.g., GIN, GAT, or GraphTransformer).
*   **Mechanism:** Perform $K$ rounds of message passing so nodes "know" about their neighbors (e.g., a Linear layer knows it is preceded by a Conv layer).
*   **Output:** A hidden vector $h_v$ (e.g., dim=128) for every node $v$.

**Component B: The Parameter Decoder (HyperNetwork)**
We cannot output a fixed-size vector because weights vary in size.
*   **Design:** A small MLP that takes $h_v$ and predicts the noise for that specific node's weights.
*   **Handling Variable Output Sizes:**
    *   *Option 1 (Chunking):* If a layer needs 10,000 parameters, query the MLP multiple times with a coordinate embedding.
    *   *Option 2 (Direct Projection - Simpler):* Since MNIST models are small, just define the MLP to output the *maximum* possible parameter size (e.g., max layer size = 256x256). Mask out the unused outputs.

### 3.2 The Diffusion Training Loop
1.  **Sample:** Pick a random converged network $x_0$ from the dataset.
2.  **Corrupt:** Sample timestep $t$. Add Gaussian noise $\epsilon$ to the weights: $x_t = \sqrt{\bar{\alpha}_t} x_0 + \sqrt{1-\bar{\alpha}_t} \epsilon$.
3.  **Predict:** Feed the graph structure and corrupted weights $x_t$ into the GNN.
4.  **Loss:** Calculate MSE between predicted noise $\hat{\epsilon}$ and added noise $\epsilon$.
    *   *Note:* Only calculate loss on nodes that actually have weights (ignore ReLU/Pool nodes).

---

## Phase 4: Generation & Initialization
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

## Phase 5: Evaluation & Experiments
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

---

## Implemented Phase 1 (CNN-Only Pilot)

The Phase 1 data generation pipeline is implemented in:

- `scripts/phase1_cnn_model_zoo.py`
- `notebooks/ModelZoo.ipynb`

### Locked configuration

- Architecture family: CNN only
- Search space:
  - Conv blocks: 2-3
  - Channels: {16, 32, 48, 64}
  - Kernel sizes: {3, 5}
  - Optional pooling per block
  - Head hidden dim: {64, 128, 256}
- Optimizer: SGD (`lr=0.03`, `momentum=0.9`)
- Acceptance rule: `train_loss < 0.01 OR val_acc > 0.98`
- Pilot target: 200 accepted models

### Outputs

- `artifacts/phase1_model_zoo/cnn_pilot_200/weights/{run_id}.pt`
- `artifacts/phase1_model_zoo/cnn_pilot_200/metadata.jsonl`
- `artifacts/phase1_model_zoo/cnn_pilot_200/summary.json`

### Run commands

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate diff-init
```

Smoke test (required first):

```bash
python scripts/phase1_cnn_model_zoo.py --mode smoke
```

Pilot run:

```bash
python scripts/phase1_cnn_model_zoo.py --mode pilot --target-accepted 200 --max-attempts 5000
```

Optional debugging controls:

- `--gpu-ids 0,1` to pin specific GPUs
- `--dataset-subset 12000` for fast dry-runs

---

## Implemented Phase 2 (Graph Tensor Dataset for DDPM)

Phase 2 conversion is implemented in:

- `scripts/phase2_graph_tensor_dataset.py`
- `docs/phase2_graph_tensor_schema.md`

### Fixed schema (v1)

- `schema_version`: `graph_tensor_v1`
- Geometry: `rows=256`, `cols=13363`
- Layer 1:
  - `layer1_fp32` canonical packed parameters (lossless decode)
  - optional `layer1_fp16` cache for training throughput
- Layer 2: `256x256` undirected binary adjacency (`uint8`)
- Layer 3: `256x13363` element-wise active mask (`uint8`)
- Canonical logical tensor order:
  - `conv0.w, conv0.b, conv1.w, conv1.b, conv2.w, conv2.b, fc0.w, fc0.b, fc1.w, fc1.b`
- Classifier invariance:
  - `fc1.weight` and `fc1.bias` are fixed terminal slots across architectures

### Run commands

Activate environment:

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate diff-init
```

1) Scan and emit schema manifest:

```bash
python scripts/phase2_graph_tensor_dataset.py \
  --mode scan \
  --phase1-dir artifacts/phase1_model_zoo/cnn_pilot_200 \
  --output-dir artifacts/phase2_graph_tensors/cnn_v1
```

2) Build all accepted samples:

```bash
python scripts/phase2_graph_tensor_dataset.py \
  --mode build \
  --phase1-dir artifacts/phase1_model_zoo/cnn_pilot_200 \
  --output-dir artifacts/phase2_graph_tensors/cnn_v1
```

3) Smoke roundtrip (encode/decode + forward parity):

```bash
python scripts/phase2_graph_tensor_dataset.py \
  --mode smoke \
  --phase1-dir artifacts/phase1_model_zoo/cnn_pilot_200 \
  --output-dir artifacts/phase2_graph_tensors/cnn_v1
```

4) Decode-check a saved sample:

```bash
python scripts/phase2_graph_tensor_dataset.py \
  --mode decode-check \
  --sample-path artifacts/phase2_graph_tensors/cnn_v1/smoke/sample_run_000000.pt \
  --phase1-dir artifacts/phase1_model_zoo/cnn_pilot_200 \
  --output-dir artifacts/phase2_graph_tensors/cnn_v1
```

### DDPM conditioning/target contract (v1)

- Conditioning input: `metadata_cond`, `layer2`, `layer3`
- Target to generate: `layer1`
- Masked noising and masked MSE are defined in `scripts/phase2_graph_tensor_dataset.py` via:
  - `masked_ddpm_noising(...)`
  - `masked_eps_mse_loss(...)`
