# Research AGENTS Guidance (~/.codex/AGENTS.md)

Global working agreements for the **Graph-Based Diffusion for Neural Network Initialization** project.

## Accuracy, recency, and sourcing (REQUIRED)

When a research question depends on correctness or version details:

1. **Establish the environment**  
   - Record Python version, CUDA version, PyTorch version, and hardware (GPU model).
   - Timestamp each experiment with ISO format (`date -Is`).

2. **Prefer primary, authoritative sources**  
   - PyTorch official docs (matching cluster CUDA version).  
   - Diffusion model papers (DDPM, DDIM, Graph Diffusion).  
   - GNN papers and implementations (GIN, GAT, GraphTransformer).  

3. **Use the most recent stable research references**  
   - Verify versions and release dates of methods/libraries used.  
   - Record version numbers in experiment logs.

### External research / docs usage
- When pulling from external papers or code:
  - Quote equations exactly.
  - Paraphrase implementations when needed.
  - Note year and version of cited works.

---

## Default autonomy and safety

- Experiments must run **inside the conda env `diff-init`**.  
- Never modify system packages on the cluster.  
- Scripts must be reproducible with fixed seeds and recorded configs.  
- Avoid destructive operations on saved weights or dataset artifacts.

### Editing code / notebooks
- Make the smallest safe change.  
- Preserve coding style and conventions for the project.  
- After major edits:
  - Run sanity checks (import, GPU availability, basic forward pass).

### Reading research documents (papers, models, PDFs)
- Read fully before summarizing or implementing.  
- Re-check accuracy before finalizing any code derived from papers.  
- Avoid inventing missing details — if unknown, mark explicitly: `UNCONFIRMED`.

---

## Container-first / environment policy

- All dependencies must be installed **inside the conda environment**.  
- No global writes to system-level Python or apt.  
- Maintain an `environment.yml` when dependencies stabilize.  
- Future expansions may use containers, but local conda env is default for now.

---

## Secrets and sensitive data
- Do not store API keys, SSH keys, or cluster credentials in notebooks.  
- Mask sensitive values in logs.  
- Never commit credentials to the repo.

---

## Baseline workflow

Before starting any task:

1. Define:
   - Goal + success criteria  
   - Constraints (time, GPU memory, dataset size)  
   - Required files/notebooks/scripts  
   - Whether recency/version accuracy matters  

2. If ambiguity exists, clarify before proceeding.

3. Ensure:
   - CUDA is visible  
   - PyTorch version is correct  
   - `diff-init` environment is active  

---

## CONTINUITY.md (REQUIRED)

Maintain a single continuity file for this workspace: `.agent/CONTINUITY.md`.

- This file is the **canonical state of the research project**.  
- Always read it at the start of each work session.  
- Never rely on chat history unless reflected in this file.

### Required sections

`.agent/CONTINUITY.md` must be structured into:

- `[PLANS]`: Research plans, future experiments, upcoming phases  
- `[DECISIONS]`: Architecture choices, dataset rules, design selections  
- `[PROGRESS]`: Notes on what changed, partial results, training observations  
- `[DISCOVERIES]`: Findings from experiments, unexpected behavior, performance notes  
- `[OUTCOMES]`: Completed tasks, final results, experiment summaries

### Entry format

Each entry must include:

- ISO timestamp (`2026-02-25T14:22Z`)  
- Provenance tag:
  - `[USER]` (research intent or direction)  
  - `[EXP]` (experiment result)  
  - `[CODE]` (implementation detail)  
  - `[ASSUMPTION]` (something not fully verified)  

If uncertain, use `UNCONFIRMED` and correct later — **never silently rewrite history**.

### Anti-drift / anti-bloat rules

- Facts only.  
- No logs, transcripts, or raw stack traces.  
- Compress older entries into `[MILESTONE]` summaries when sections get long.  

Example milestone format:

```
[MILESTONE: 2026-02-25T03:41Z]
- Model Zoo reached 300 trained CNNs (EXP)
- Early diffusion training stable at lr=1e-4 (EXP)
- Decision: Use GIN backbone for GNN encoder (DECISION)
```

---

## Definition of Done

A research task is complete when:

- Code runs end-to-end without errors.  
- GPU compatibility confirmed (CUDA available + model forward pass).  
- Experiment results logged (metrics, plots, seeds, configs).  
- CONTINUITY.md updated with:
  - New decisions  
  - Progress notes  
  - Discoveries  
  - Outcomes  

- Documentation updated where relevant.  
- Open questions or follow-ups listed clearly.

---

Precede all research-assistant responses with “Woof!” unless an override file exists closer to CWD.
