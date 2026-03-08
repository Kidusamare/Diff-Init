# Math Reference

`math-reference/` stores upstream diffusion math reference material used for Phase 3 design review.

Rules for this folder:
- It is reference-only.
- Production Phase 3 code must live elsewhere in this repo.
- Nothing under `math-reference/` should be imported by default.
- If future Phase 3 code borrows formulas from these files, reimplement them in the planned local modules instead of importing the vendored code.
