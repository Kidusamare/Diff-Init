[PLANS]
- 2026-02-26T00:01Z [USER] Install MCPs and skills needed for the graph-diffusion initialization research workflow.
- 2026-02-26T00:01Z [ASSUMPTION] UNCONFIRMED: Add an arXiv MCP server after upgrading runtime/tooling (Python >=3.11 and/or Node-based MCP route).
- 2026-03-04T07:58Z [USER] Execute Phase 2 conversion on all accepted Phase 1 models and provide heartbeat-style live progress updates during the run.
- 2026-03-05T17:27Z [USER] Requested review of the Phase 3 implementation plan and README synchronization with all decisions/outcomes from Phase 1 through Phase 3 planning.
- 2026-03-05T17:32Z [USER] Requested restoring the previously removed long-range roadmap text for Phase 4, Phase 5, and technical notes in `README.md`.

[DECISIONS]
- 2026-02-26T00:01Z [CODE] Installed curated Codex skills: `doc`, `jupyter-notebook`, `pdf`, `spreadsheet`.
- 2026-02-26T00:01Z [CODE] Registered Codex MCP servers: `git-local` and `web-fetch`.
- 2026-02-26T00:04Z [CODE] Use separate env `diff-init-mcp` (Python 3.11) for MCP runtime to avoid perturbing training env `diff-init`.
- 2026-02-26T00:26Z [USER] Locked Phase 1 to CNN-only generation (no MLPs), constrained architecture space, SGD+momentum optimizer, and OR acceptance rule.
- 2026-03-04T07:58Z [USER] Locked Phase 2 schema policy: fixed `256x13363` geometry, canonical slot order with terminal classifier slots, undirected Layer2 adjacency, element-wise Layer3 mask, and dual-copy Layer1 (`fp32` canonical + optional `fp16` cache).

[PROGRESS]
- 2026-02-25T23:57Z [CODE] Verified Codex MCP support is available via `codex mcp` commands.
- 2026-02-25T23:58Z [CODE] Verified `diff-init` conda env exists; active shell remained on `base` during setup commands.
- 2026-02-26T00:00Z [CODE] Installed MCP Python packages in `diff-init`: `mcp-server-git`, `mcp-server-fetch`.
- 2026-02-26T00:04Z [CODE] Installed `arxiv-mcp-server==0.3.2` in `diff-init-mcp` and registered Codex MCP server `arxiv`.
- 2026-02-26T00:26Z [CODE] Implemented `scripts/phase1_cnn_model_zoo.py` with required functions, multi-GPU worker execution, single-writer `metadata.jsonl`, resumable state loading, and CLI modes `pilot`/`smoke`.
- 2026-02-26T00:26Z [CODE] Rebuilt `notebooks/ModelZoo.ipynb` as notebook-first execution surface that imports the script module and exposes smoke/pilot run cells.
- 2026-02-26T00:26Z [CODE] Added `tests/test_phase1_cnn_model_zoo.py` covering architecture constraints, deterministic hash, OR acceptance rule, and forward-shape sanity.
- 2026-02-26T01:06Z [CODE] Added `notebooks/Phase1_CNN_Dataset_Visualization.ipynb` to load `metadata.jsonl` as a dataset index and explain the 200 accepted CNN models with summary tables and visualization cells.
- 2026-03-04T07:58Z [CODE] Added Phase 2 converter `scripts/phase2_graph_tensor_dataset.py` with CLI modes `scan/build/smoke/decode-check`, exact fp32 encode/decode path, optional fp16 cache, Layer2/Layer3 construction, schema hashing, and DDPM mask/noise helper functions.
- 2026-03-04T07:58Z [CODE] Added `tests/test_phase2_graph_tensor_dataset.py` for schema invariants, fp32 exact roundtrip, fp16 tolerance check, Layer2 symmetry, mask-gated DDPM utilities, and subset build/smoke flows.
- 2026-03-04T07:58Z [CODE] Added schema documentation `docs/phase2_graph_tensor_schema.md` and updated `README.md` with Phase 2 commands and DDPM conditioning contract.
- 2026-03-04T07:58Z [CODE] Ran full Phase 2 `build` across all accepted records into `artifacts/phase2_graph_tensors/cnn_v1` with live heartbeat monitoring.
- 2026-03-04T18:56Z [CODE] Audited all `artifacts/**/*.pt` files (`6013` total) in `diff-init` env to verify key schema and Layer1 tensor geometry consistency across Phase 1 and Phase 2 outputs.
- 2026-03-04T18:56Z [CODE] Re-ran Phase 2 `smoke` mode against `artifacts/phase1_model_zoo/cnn_pilot_200` -> `artifacts/phase2_graph_tensors/cnn_v1` and collected fresh roundtrip/forward parity evidence.
- 2026-03-05T17:27Z [CODE] Reviewed `docs/phase3_gnn_implementation-plan.md` against current Phase 2 code/schema/artifacts to identify README drift and separate implemented state vs planned state.
- 2026-03-05T17:27Z [CODE] Updated `README.md` to reflect locked Phase 1/2 decisions and artifact outcomes (`3004` accepted models, `3004` Phase 2 samples, schema hash, smoke parity) plus Phase 3 planned decisions and pre-coding gates.
- 2026-03-05T17:28Z [CODE] Ran a 20-sample `layer2` density audit in `diff-init` env as part of Phase 3 plan review and added the measured density note to `README.md`.
- 2026-03-05T17:32Z [CODE] Re-added user-provided roadmap sections to `README.md` for Phase 4 generation/initialization, Phase 5 evaluation experiments, and technical notes/pitfalls.

[DISCOVERIES]
- 2026-02-26T00:00Z [EXP] `arxiv-mcp-server==0.3.2` incompatible with `diff-init` Python 3.10; only `0.1.0` available.
- 2026-02-26T00:00Z [EXP] Available `arxiv-mcp-server==0.1.0` does not expose an MCP server binary in this environment (non-registerable via `codex mcp add`).
- 2026-02-25T23:58Z [EXP] Node/NPM are not installed in this environment, blocking npm-based MCP server setup path.
- 2026-02-26T00:04Z [EXP] Environment check: `diff-init` Python 3.10.19, PyTorch 2.5.1+cu121, CUDA 12.1, GPU `NVIDIA RTX A5000`; `diff-init-mcp` Python 3.11.14.
- 2026-02-26T00:26Z [EXP] MNIST mirror fallback occasionally leaves partial raw files; added retry path that deletes corrupted `MNIST/raw` once and re-downloads.
- 2026-02-26T00:26Z [EXP] Daemonized worker processes fail with `AssertionError` when DataLoader spawns subprocesses; resolved by using non-daemon worker/writer processes.
- 2026-02-26T01:06Z [EXP] `diff-init` env lacks `pandas`/`matplotlib`; visualization notebook implemented with dependency-light JSONL parsing plus ASCII plots, and optional matplotlib branch if installed later.
- 2026-03-04T07:58Z [EXP] Full-schema scan confirmed `3004` accepted models, `max_total_params=3,420,682`, and slot capacity exactly matching fixed schema (`256x13363` capacity `3,420,928`).
- 2026-03-04T07:58Z [EXP] Build runtime environment lacks `pytest` binary in `diff-init`; validation performed via script modes (`scan/smoke/decode-check`) and `py_compile`.
- 2026-03-04T07:58Z [EXP] Phase 2 full dataset footprint at dual-copy setting is `~68G` under `artifacts/phase2_graph_tensors/cnn_v1`.
- 2026-03-04T18:56Z [EXP] All Phase 2 sample `.pt` files (`3008` including full/sanity/smoke) share the same keyset and store Layer1 as 2D tensors: `layer1_fp32` shape `(256, 13363)` + `layer1_fp16` shape `(256, 13363)`; no `layer1` flattened vector field present.
- 2026-03-04T18:56Z [EXP] `artifacts/phase1_model_zoo/cnn_pilot_200/metadata.jsonl` has `3068` records (`3004` accepted, `64` rejected), all with `arch_family=\"cnn\"`; per-record fields include architecture descriptors (`channels/kernel_sizes/pooling_pattern/head_hidden_dim`) and metrics (`best_train_loss`, `best_val_acc`).
- 2026-03-04T18:56Z [EXP] Current compute inventory check reports local visibility of `8x NVIDIA RTX A5000` (CUDA available via PyTorch 2.5.1+cu121) plus `128` logical CPU threads.
- 2026-03-05T17:28Z [EXP] Phase 3 pre-coding density audit on 20 random Phase 2 samples found `layer2` density is very high (`mean=0.9426`, `min=0.9412`, `max=0.9468`), confirming sparsification is required before GNN training.

[OUTCOMES]
- 2026-02-26T00:01Z [CODE] Skills installed and ready after Codex restart.
- 2026-02-26T00:01Z [CODE] Working MCP servers configured for repository operations and web fetching.
- 2026-02-26T00:04Z [OUTCOME] Active MCP set now: `git-local`, `web-fetch`, `arxiv`.
- 2026-02-26T00:06Z [CODE] Verified MCP/skill usability: `codex mcp list` shows all three servers enabled; successful calls to `arxiv` search and `web-fetch` fetch; all four curated skill `SKILL.md` files are readable.
- 2026-02-26T00:26Z [EXP] Smoke validation passed on GPU (`cuda:0`): short train run completed, weights saved/reloaded, forward output shape verified, acceptance-rule unit checks passed.
- 2026-02-26T00:26Z [EXP] Multi-GPU sanity run (`gpu_ids=0,1`, short epoch cap) completed with valid rejected records in `metadata.jsonl` and generated `summary.json` in `artifacts/phase1_model_zoo/cnn_pilot_sanity_v2`.
- 2026-02-26T01:06Z [EXP] Notebook execution check passed end-to-end against final pilot outputs (`203` records, `200` accepted), including acceptance-rule audit with no violations.
- 2026-03-04T07:58Z [EXP] Phase 2 full conversion completed: `3004/3004` samples built with index parity (`3004` lines) and build summary at `artifacts/phase2_graph_tensors/cnn_v1/build_summary.json`.
- 2026-03-04T07:58Z [EXP] Post-build decode-check passed on full dataset output (`run_000000`), including successful source state match and valid forward output shape `[2,10]`.
- 2026-03-04T18:56Z [EXP] Fresh Phase 2 smoke run passed (`state_roundtrip_exact=true`, `forward_parity_exact=true`, `fp16_roundtrip_allclose=true`) at `2026-03-04T18:55:30+00:00`.
- 2026-03-05T17:27Z [CODE] README now matches project reality from completed Phase 1 through Phase 3 planning; outdated proposal assumptions (MLP scope and variable graph framing) were replaced by current CNN-only and fixed-schema/DDPM-plan documentation.
- 2026-03-05T17:28Z [CODE] README now also captures the reviewed Phase 3 density-gate evidence (`layer2` dense at ~0.943 on sampled data), explicitly marking sparsification as a required precursor to model implementation.
- 2026-03-05T17:32Z [CODE] README now includes both the updated current-state documentation and restored future-roadmap narrative for Phases 4-5 and technical risks.
