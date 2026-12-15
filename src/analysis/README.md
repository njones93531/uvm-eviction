# `src/analysis/` — Python offline tooling

The offline half of auto-HELM (see `../README.md`, "C core + Python analysis").
This code runs **outside** the target application: it consumes the metrics CSVs
produced by the logging pipeline, decides a placement, and **writes a config
file that the C core (`../core/`) reads**. It has no reason to be C and stays
Python so it can reuse the existing tooling.

Nothing has been repurposed here yet. Planned (`TODO.md`):

- **Step 2 — pretrained mode.** Repurpose the HELM classifier in
  `tools/fault_plotsv4/main.py` (streaming classification → metric thresholds →
  knapsack → `Final Strategy` policy string) into a module here that emits the
  config schema instead of a bare string. Retire the copy in `fault_plotsv4`
  once moved (don't leave two).
- **Step 3 — descent mode.** The descent search over the configuration space.

The **config file is the contract** with the C core: whatever this tooling
writes, `helm/config.*` in `core/` must read. Build the schema once (Step 1) and
have both halves use it.
