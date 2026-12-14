# TODO.md

Shared, incremental task list for the **auto-HELM** program. Read `AGENT.md`
first. This file is how agents hand work to each other — treat it as the
project's working memory.

## How to use this file

- **Take one unblocked task at a time.** Finish it cleanly; leave the tree
  working. Don't try to land a whole step in one pass.
- **All new code goes under `src/`** (`AGENT.md` §2.1). Repurpose existing code
  into `src/` rather than extending it in place.
- **Before building anything, do the reuse-or-replace check** (`AGENT.md` §2.2)
  and record the result in the task's handoff note.
- **When you finish or pause a task**, update it:
  - check the box `- [x]` (or `- [~]` for partial);
  - add a dated **Handoff** bullet: what's done, what's next, what's blocked and
    why, plus the paths/commands the next agent needs;
  - file any new sub-tasks you discovered.
- **Mark hardware-dependent steps** `[needs-hw]` (real GPU + custom driver +
  root/SLURM). Implement them anyway; leave run instructions.
- Status legend: `- [ ]` todo · `- [~]` in progress / partial · `- [x]` done ·
  `[needs-hw]` · `[research]` (produces a result, not just code).

---

## Step 0 — Foundations: scaffold `src/`, de-hardcode & consolidate

Stand up the library home and reduce the accreted tech debt that blocks reuse.
Do the consolidation opportunistically alongside other work; don't fork new
`*v5` copies.

- [ ] Create the `src/` directory with an initial module layout and a short
  README describing where library code, config format, and tests live.
- [ ] Make configuration a single source of truth in `src/`; replace the
  hardcoded `ROOT="/uvm-eviction"` (in `benchmarks/scriptsv4/config.py`) with
  repo-relative / env resolution as logic moves into `src/`.
- [ ] Parameterize the run path: remove the hardcoded edited-filename and exe
  names (`spmm_csr*`) and the `voltron`-specific venv path from
  `auto_run.sbatch`; derive the file to edit and the exe from the benchmark dir.
- [ ] Inventory the versioned tool families (`fault_plots*`, `syslogger*`,
  `scripts*`). Document which is current (`fault_plotsv4`, `sysloggerv2`,
  `scriptsv4`) and mark the rest deprecated; plan which logic to repurpose into
  `src/` rather than making a new version.
  - Handoff: _(fill in the mapping old->current as you learn it)_
- [ ] As logic moves into `src/`, split pure functions (classifier, metric math,
  policy-string parsing) out of the hardware/SLURM glue so they're importable and
  testable without a GPU.

## Step 1 — HELM as a library (the drop-in core)

- [ ] Define the **configuration file schema** in `src/` (per-allocation and
  per-kernel placement; which mode produced it; machine/driver it's valid for).
  One schema, documented. Reuse the existing flag alphabet (`m/h/d/a`).
- [ ] Allocation wrappers that consult the config at allocation time and fall
  back to a discovery mode when it's absent. Reuse `accpol.h` /
  `setAllocationPolicy` semantics rather than reinventing the placement
  mechanisms.
- [ ] Config read/write + validation (pure, testable).
- [ ] Solve (or scope) **automatic placement of the `// PLACE ALLOCATION POLICY`
  marker** — currently manual. Document the hard cases (`<<<>>>` launches,
  cuSparse, calls hidden in functions).

## Step 2 — Pretrained mode

- [ ] Repurpose the existing classifier in `tools/fault_plotsv4/main.py` into
  `src/` as the pretrained decision path behind the library interface (don't
  leave a second copy behind).
- [ ] [research] Evaluate how well the offline model transfers across machines;
  quantify the machine-specificity HELM's tree suffers from.

## Step 3 — Descent mode [research]

- [ ] Define the configuration search space and a descent procedure that tests a
  minimal subset of configurations at runtime and saves the result.
- [ ] [research] Test the "most of the subspace is discardable" assumption;
  measure runs needed to reach near-optimal vs. a full sweep (~1 day baseline).
- [ ] [needs-hw] Wire descent into the run orchestration for a few benchmarks;
  record runs-to-optimal per app.

## Step 4 — Multi-kernel placement [research] (PRIMARY research question)

- [ ] [research] Holistic vs. per-kernel: for multi-kernel workloads, which wins
  and which is easier to solve for?
- [ ] [research] Construct adversarial workloads where *every* static all-kernel
  placement is poor (isolates the per-kernel-necessary cases). CG (conjugate
  gradient, `benchmarks/strategied/cg`) is a natural multi-phase starting point.
- [ ] [research] Characterize per-kernel sensitivity to data movement across the
  current benchmark set.

## Step 5 — Agentic mode [research]

- [ ] Design the agent's decision loop layered on pretrained + descent (what it
  observes, what actions/placements it can take, how it scores outcomes).
- [ ] Prototype the agent against the microbenchmarks; compare its
  runs-to-optimal and final placement quality against descent and the HELM tree.
- [ ] [research] Analyze where agentic decisions beat fixed descent (esp.
  multi-kernel / multi-phase apps).

## Step 6 — Benchmarks & evaluation

- [ ] [research] Decide whether a dedicated **multi-kernel benchmark suite** is
  needed; if so, design how it's built (possible workshop paper). Likely
  microbenchmarks.
- [ ] Add 2–3 larger AI-focused multi-kernel/multi-phase apps (candidates: RL,
  KV-cache workloads, GNNs, mixture-of-experts). Reuse `benchmarks/default` +
  `strategied` conventions and the `run` wrapper pattern.
- [ ] [research] Generalization study across existing suites; identify which
  large apps are genuinely multi-kernel/multi-phase.

---

## Handoff log (most recent first)

- **2026-12-14** — Created `AGENT.md` and this `TODO.md` on `auto-helm`.
  `auto-helm` currently points at the same commit as `master` (no divergence
  yet). `src/` does not exist yet — Step 0 creates it. Current prior tooling to
  repurpose: `benchmarks/scriptsv4/` (pipeline), `tools/fault_plotsv4/main.py`
  (classifier -> `Final Strategy`), `tools/sysloggerv2` +
  `tools/sys2csv/log2csv.sh`. Policy alphabet `m/h/d/a` is defined in
  `apply_strat.sh` and `strategied/common/accpol.h`. Next suggested step: Step 0
  (scaffold `src/`, de-hardcode `config.py` / `auto_run.sbatch`).
