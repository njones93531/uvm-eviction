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

- [x] Create the `src/` directory with an initial module layout and a short
  README describing where library code, config format, and tests live.
  _(2026-12-15: done. **Architecture decided with the user: C core + Python
  analysis.** `src/core/` is the C drop-in library apps link against (built on
  `accpol.h` semantics); `src/analysis/` is Python offline tooling (classifier,
  descent) that emits a config the C core reads. The config file is the contract
  between the halves. See `src/README.md`. First module landed:
  `src/core/include/helm/policy.h` + `src/core/src/policy.c` (flag alphabet +
  policy-string validation, pure C, no CUDA) with `src/core/tests/test_policy.c`
  (40 checks). Build/test GPU-free: `make -C src/core test`.)_
- [ ] Make configuration a single source of truth in `src/`; replace the
  hardcoded `ROOT="/uvm-eviction"` (in `benchmarks/scriptsv4/config.py`) with
  repo-relative / env resolution as logic moves into `src/`.
- [ ] Parameterize the run path: remove the hardcoded edited-filename and exe
  names (`spmm_csr*`) and the `voltron`-specific venv path from
  `auto_run.sbatch`; derive the file to edit and the exe from the benchmark dir.
- [~] Inventory the versioned tool families (`fault_plots*`, `syslogger*`,
  `scripts*`). Document which is current (`fault_plotsv4`, `sysloggerv2`,
  `scriptsv4`) and mark the rest deprecated; plan which logic to repurpose into
  `src/` rather than making a new version.
  - Handoff (2026-12-15): present on disk —
    `tools/fault_plots`, `fault_plotsv2`, `fault_plotsv3`, **`fault_plotsv4`
    (current)**; `tools/syslogger`, **`sysloggerv2` (current)**;
    `benchmarks/scripts`, `scriptsv3`, **`scriptsv4` (current)**. The v1..v3
    copies are superseded; treat them as read-only reference. Repurpose targets
    (mind the C/Python split): `fault_plotsv4/main.py` → `src/analysis/`
    (Python, Step 2); `accpol.h` → `src/core/` CUDA placement wrappers
    (C, Step 1); `scriptsv4/{auto_logs.py,auto_run.sbatch,apply_strat.sh,
    config.py}` → run/glue + config (Steps 0–1). Not yet done: formally marking
    the old dirs deprecated (e.g. a DEPRECATED note in each) — left for a later
    step so this commit stays small.
- [~] As logic moves into `src/`, split pure functions (classifier, metric math,
  policy-string parsing) out of the hardware/SLURM glue so they're importable and
  testable without a GPU.
  - Handoff (2026-12-15): **policy-string validation done** → C core at
    `src/core/include/helm/policy.h` + `src/core/src/policy.c` (pure C, no CUDA;
    40 checks in `src/core/tests/test_policy.c`, run `make -C src/core test`).
    Still to pull in: the classifier + metric math from `fault_plotsv4/main.py`
    → `src/analysis/` (Python, Step 2), and the metric CSV parsing in
    `tools/fault_plotsv4/parse_metrics_relative.py`.

## Step 1 — HELM as a library (the drop-in core)

- [ ] Define the **configuration file schema** in `src/` (per-allocation and
  per-kernel placement; which mode produced it; machine/driver it's valid for).
  One schema, documented. Reuse the existing flag alphabet (`m/h/d/a`).
  - Note (2026-12-15): the alphabet is bigger than `AGENT.md` §3 states. The
    runtime `benchmarks/strategied/common/accpol.h` also implements **`s`**
    (split host/device) and **`x`** (split, no prefetch); both need a runtime
    split fraction (`-r <perc>`). `apply_strat.sh` injects only `m/d/a/h`.
    The C core `src/core/include/helm/policy.h` already captures this
    (`helm_policy_flag_is_valid` with `allow_split`, `helm_policy_flag_is_split`)
    — the config schema (also C, in `src/core/`) should build on `policy.h`
    rather than re-listing flags. Decide whether the schema stores a `perc` for
    `s`/`x`.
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

- **2026-12-15** — **Step 0 started: scaffolded `src/`** and landed the first
  pure module. New: `src/README.md`, package `src/helm/` (`policy.py`), tests
  `src/tests/test_policy.py` (12 passing, GPU-free; run `python
  src/tests/test_policy.py` or `python -m pytest src/tests`). Did the
  reuse-or-replace read-through of `scriptsv4/{config.py,apply_strat.sh,
  auto_run.sbatch}`, `fault_plotsv4/main.py`, `strategied/common/accpol.h`.
  Findings recorded above: (1) full flag alphabet is `m/h/d/a/s/x`, not just
  `m/h/d/a`; (2) versioned-family inventory + repurpose map; (3) hardcoding
  confirmed. **Next unblocked Step 0 items** (not done this session, kept the
  commit small): de-hardcode `config.py` — replace `ROOT="/uvm-eviction"` with
  repo-relative/env resolution, and note `SCRIPTSDIR` still points at
  `scriptsv3` (stale, likely a bug); and de-hardcode `auto_run.sbatch` — derive
  the file-to-edit and exe from the benchmark dir instead of pinning
  `./spmm_csr` / `spmm_csr_explicit.c`, and drop the `voltron`-specific
  `~/venvs/uvm` path. Both are `[needs-hw]` to fully verify but can be written
  and reviewed without hardware.
  - Follow-up (2026-12-15, same session): **language corrected to C.** Initial
    scaffold was Python; the user clarified the drop-in library must be C.
    Re-did `src/` as **C core (`src/core/`) + Python analysis (`src/analysis/`)**
    — see the Step 0 scaffold entry above and `src/README.md`. The throwaway
    Python `policy.py`/tests were removed; `policy.h`/`policy.c` replace them.

- **2026-12-14** — Created `AGENT.md` and this `TODO.md` on `auto-helm`.
  `auto-helm` currently points at the same commit as `master` (no divergence
  yet). `src/` does not exist yet — Step 0 creates it. Current prior tooling to
  repurpose: `benchmarks/scriptsv4/` (pipeline), `tools/fault_plotsv4/main.py`
  (classifier -> `Final Strategy`), `tools/sysloggerv2` +
  `tools/sys2csv/log2csv.sh`. Policy alphabet `m/h/d/a` is defined in
  `apply_strat.sh` and `strategied/common/accpol.h`. Next suggested step: Step 0
  (scaffold `src/`, de-hardcode `config.py` / `auto_run.sbatch`).
