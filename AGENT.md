# AGENT.md

Guidance for AI agents (and humans) doing software engineering in the
**uvm-eviction / HELM** research project. Read this before writing code.
Then read `TODO.md` and pick up the next unblocked task.

---

## 1. What this project is

GPU applications using NVIDIA **Unified Virtual Memory (UVM)** can oversubscribe
device memory, but performance then depends heavily on *where each allocation
lives* and *how it is advised*. **HELM** (Jones et al., SC'25) characterizes UVM
access patterns and selects a placement that recovers much of the lost
performance.

The research program on the `auto-helm` branch turns HELM from a
machine-specific, manually-operated decision tree into a **drop-in library** for
UVM data placement. The library represents placement as a **configuration** and,
when no configuration exists, fills it in one of several modes:

- **Pretrained mode** — an offline model trained on a benchmark set picks a
  configuration for a new application in a single run.
- **Descent mode** — run a small, carefully chosen subset of configurations at
  runtime, descend toward optimal performance, and save the result for reuse.
  (A full sweep can take ~a day; the goal is the *minimum* number of
  configurations needed to reach near-optimal placement.)
- **Agentic mode** — an agent drives placement decisions. This is one of the
  core deliverables of the program, evaluated alongside the other modes.

### Research questions (in priority order)

1. **Multi-kernel placement (primary):** for workloads with many kernels, is
   *holistic* (one placement for the whole app) or *per-kernel* placement
   better, and which is easier to solve for? Can we construct workloads where
   every static all-kernel placement is poor, isolating the cases that demand
   per-kernel configuration?
2. **Descent:** can descent reach optimal placement in few enough runs to be
   practical? Does the "most of the configuration subspace is discardable"
   assumption hold?
3. **Generalization:** how does descent generalize across existing benchmark
   suites, and which large (AI-focused) applications are genuinely multi-kernel
   or multi-phase?
4. **Benchmark suite:** do these workloads need a dedicated multi-kernel suite,
   and if so how should it be built? (Possible workshop paper.)

Keep the *research* question #1 central: the engineering (library + descent)
exists to make the research tractable, but descent and agentic decision-making
are expected to yield research results of their own.

---

## 2. The three mandates (read these every time)

### 2.1 All new code lives in `src/`

We are building a library. Write all new code under **`src/`** at the repo root.
That directory is the home for the library, its configuration format, the
discovery modes, and their tests.

**Language — a C core plus Python analysis.** `src/core/` is the **C** drop-in
library applications link against: it applies placement at allocation time (the
`accpol.h` mechanisms) and reads the placement config. `src/analysis/` is
**Python** offline tooling (the HELM classifier, the descent search) that
consumes metrics and *emits a config the C core reads* — it never runs inside
the target app. The **config file is the contract** between the two halves.
Keep the pure C logic (policy, config parsing) buildable and testable without
CUDA; the CUDA-backed placement wrappers stay behind their own build target.

Everything **outside** `src/` — the existing scripts, tools, and benchmark glue
(`benchmarks/scriptsv4/`, `tools/fault_plotsv4/`, `tools/sysloggerv2/`, etc.) —
is prior work you may **read, rewrite, or repurpose into `src/`**. Pull the
logic you need into `src/` and adapt it there; don't grow new functionality in
the old locations.

### 2.2 Reuse, repurpose, or replace before you build

**Before writing anything new, check whether existing code already does it.**
This repo has years of accreted tooling and several near-duplicate "versions" of
the same tool (`fault_plots`, `fault_plotsv2/v3/v4`; `syslogger`, `sysloggerv2`;
`scripts`, `scriptsv3`, `scriptsv4`). Do **not** reflexively add another version.

For every engineering task:

1. Search the repo for something that already does this (`grep`, read
   `tools/`, `benchmarks/scriptsv4/`, `benchmarks/strategied/common/`).
2. If it exists and works → **reuse/repurpose** it: bring the logic into `src/`
   as a shared function or module rather than copy-pasting it in place.
3. If it exists but is wrong/stale → **replace or rewrite** it inside `src/`, and
   retire or redirect what it superseded, rather than forking a parallel copy.
4. Only if nothing fits → build new, under `src/`, in a place future tasks can
   reuse, and note it in `TODO.md` so later agents find it.

When you retire or supersede old code, say so explicitly in `TODO.md`.

### 2.3 Make gradual, handed-off progress through `TODO.md`

- `TODO.md` is the shared task list that breaks the goals above into concrete
  steps. **Work through it incrementally.** Take one coherent, reviewable step,
  finish it cleanly, and leave the tree in a working state.
- **Hand off to future agents.** Before ending a session: check off what you
  completed, add any new sub-tasks you discovered, and write a short "handoff"
  note under the task (what's done, what's next, what's blocked and why,
  relevant paths/commands). Assume the next agent starts cold — leave it
  everything it needs.
- Do not attempt to land the entire program in one pass. Small steps that
  compound beat large steps that break.

---

## 3. Core concepts you must know

### Placement policy = a per-allocation flag string

A placement is a string with **one character per managed allocation**, in
allocation order. Flags (see `benchmarks/scriptsv4/apply_strat.sh` and
`benchmarks/strategied/common/accpol.h`):

| flag | meaning | mechanism |
|------|---------|-----------|
| `m`  | migrate (default UVM) | do nothing; let UVM page-migrate on demand |
| `h`  | pin to host | `cudaMemAdvise` preferred location = CPU, `AccessedBy` = device |
| `d`  | pin to device | `cudaMalloc` + `cudaMemcpy`, free the managed ptr |
| `a`  | pin to device (async) | `cudaMemAdvise` preferred = device + `cudaMemPrefetchAsync` |

Example: `hhd` places allocations 1 and 2 on the host and allocation 3 on the
device. The number of static configurations is roughly `|flags|^(#allocations)`
per kernel — this combinatorial space is what descent must prune.

The research target is a **configuration file** that captures this per-allocation
(and, for the multi-kernel work, per-kernel) placement, that the library reads at
allocation time and writes when it has to discover a configuration. Define that
config format once in `src/`, with one explicit documented schema rather than
ad-hoc strings scattered across scripts.

### Two kinds of benchmark directories

- `benchmarks/default/<app>/` — unmodified apps; used to collect access/fault
  patterns under the logging driver.
- `benchmarks/strategied/<app>/` — the same apps modified to accept a runtime
  policy string (`-p hhd`, plus `-aoi`/`-r` memory-pressure flags via
  `accpol.h`). Each has a `run` wrapper (standardized invocation, often wrapped
  in `numactl`) and a `Makefile`.

### End-to-end automation (current state, outside `src/`)

`benchmarks/scriptsv4/` is where the existing auto-HELM pipeline lives. Treat it
as prior work to repurpose into `src/`:

- `auto_run.sbatch <normal|managed> <benchmark_dir> <args...>` — the orchestrator
  (SLURM batch job).
- `auto_logs.py` — (re)loads the logging UVM driver, runs the app under the
  syslogger, collects logs. Driven by `config.py`.
- `auto_conv.sh` — best-effort conversion of an *explicit* CUDA app
  (`cudaMalloc`/`cudaMemcpy`) into a *managed* (`cudaMallocManaged`) one.
- `apply_strat.sh <file> <policy>` — injects `setAllocationPolicy(...)` calls for
  a policy string at the `// PLACE ALLOCATION POLICY` marker.
- `config.py` — central knobs: `ROOT`, `VRAM_SIZE`, `KERNEL_VERSION`,
  `KERNEL_VARIANT`, `KERNEL_ARGS`, `PSIZES`, `BENCHMARKS`.

The HELM decision itself lives in `tools/fault_plotsv4/main.py`: it reads the
per-app relative-metrics CSV, classifies the app (e.g. streaming), and prints
`Final Strategy: <policy>`. `auto_run.sbatch` greps that line and feeds it to
`apply_strat.sh`.

### Data flow

`default app` → (logging driver) → syslog → `tools/syslogger` captures to file →
`tools/sys2csv/log2csv.sh` → metrics CSV → `fault_plotsv4/main.py` →
`Final Strategy` → `apply_strat.sh` → rebuilt `strategied` app → run. The
runtime placement mechanisms themselves live in
`benchmarks/strategied/common/accpol.h` (authoritative); `apply_strat.sh` only
injects calls to them.

---

## 4. Repository map

```
src/              the auto-HELM library
  core/           C drop-in library: placement (accpol.h mechanisms) + config read/write + tests
  analysis/       Python offline tooling: classifier, descent -> writes config
benchmarks/
  default/        unmodified apps (pattern collection)
  strategied/     policy-configurable apps (+ run wrapper, accpol.h)
    common/       shared accpol.h, UVMBench, plotting
    auto_test/    sandbox for the explicit->policied conversion (conv.sh, test.cu)
  scriptsv4/      existing auto-HELM pipeline (auto_*, apply_strat, config.py)
  scripts*/       older experiment-driver generations
tools/
  syslogger[v2]/  capture kernel log to file (faster than dmesg)
  sys2csv/        log2csv.sh: syslog -> CSV
  fault_plotsv4/  main.py: HELM classifier -> Final Strategy
  fault_plots*/   older plotting/analysis generations
  eviction_calc/, sweep_plots/, zero_copy_plots/, fault_gen/
drivers/
  x86_64-<ver>/   custom UVM drivers per NVIDIA driver version
                  (vanilla = reference; faults-new = logging variant)
scripts/          top-level experiment orchestration (.sh)
dev_apps/         development/microbenchmark apps (stream, linear, random, cublas)
demo/, docker/    demos and container build
```

---

## 5. Environment & operational constraints

- **Hardware/driver bound.** Experiments need a real NVIDIA GPU and a matching
  custom UVM driver. `config.py` pins `KERNEL_VERSION = x86_64-555.42.02`,
  `KERNEL_VARIANT = faults-new`. There is also an H100 kernel; note its
  `.o_binary` files are too large for git and must be fetched separately.
- **Root required.** Loading/unloading the driver (`rmmod`/`insmod`/`modprobe
  nvidia-uvm`) needs root. `auto_logs.py` does this via `sudo`.
- **SLURM.** Runs are submitted with `sbatch` (e.g. `auto_run.sbatch`, pinned to
  node `voltron`). `module load cuda/12.5` / `module load mpi`.
- **Python env.** A venv at `~/venvs/uvm` (pandas, matplotlib, numpy, psutil,
  `sh`); see `requirements.txt`.
- **A cloud session usually has no GPU and no root over the host driver.** You
  can and should do all *non-hardware* work there — reading code, building the
  library in `src/`, writing unit-testable pure functions, config/descent logic,
  improving the pipeline, docs — but **do not claim a hardware run succeeded
  unless it actually ran on real hardware.** If a step needs the GPU/driver/SLURM,
  implement it, leave clear run instructions in `TODO.md`, and mark it as
  needing a hardware run.

### Known sharp edges (don't trip on these; fixing them is in `TODO.md`)

- **Hardcoded paths/names.** `config.py` hardcodes `ROOT = "/uvm-eviction"`;
  `auto_run.sbatch` hardcodes the edited filename and exe (`./spmm_csr`,
  `spmm_csr_explicit.c`) and a `voltron` venv path. Several scripts are, per
  their own comments, "horribly hardcoded." Prefer parameterizing over copying.
- **The `// PLACE ALLOCATION POLICY` marker must be inserted manually** into an
  app before `apply_strat.sh` can place calls — automatic placement is unsolved
  (kernel launches may be `<<<>>>`, cuSparse calls, or hidden in functions).
- **`auto_conv.sh` is best-effort** and makes assumptions; if `make` fails after
  conversion, manual fixes are expected.

---

## 6. Engineering conventions

- **Library code under `src/`.** Keep a clean module layout; pure logic
  (classifier, descent search, config parsing, metric math) importable and
  testable *without* a GPU, separated from hardware/root/SLURM glue.
- **Determinism & reproducibility first.** Record the exact policy string, app
  args, problem size (`PSIZES` = % of `VRAM_SIZE`), driver version/variant, and
  machine for every result. A result you can't reproduce isn't a result.
- **One config schema.** As the library's config file lands, make it the single
  source of truth for placement; migrate callers to read it rather than growing
  new flag-string conventions.
- **Don't fork a new versioned copy** (`*v5`) to make a change — repurpose into
  `src/` instead (see §2.1–2.2).
- **Leave TODOs as structured entries in `TODO.md`,** not scattered `# TODO`
  comments the next agent won't find (existing ones are fine to migrate as you
  touch them).
- **Small, working commits** with messages that say *what changed and why*, and
  note any consolidation/retirement of superseded code.

---

## 7. Git / branch workflow

- Research/engineering for this program lives on **`auto-helm`**.
- Follow this session's branch rules for where to commit and push; create the
  development branch if needed and do not push elsewhere without explicit
  permission.
- **Do not open a pull request unless the user explicitly asks.**
- Don't commit generated artifacts (logs, CSVs, plots, build output, large
  `.o_binary` driver blobs) — respect `.gitignore`; add to it when you find a new
  artifact type.

---

## 8. Definition of done for a task

A `TODO.md` task is done when:

1. The reuse-or-replace check (§2.2) was actually performed and noted, and new
   code landed under `src/`.
2. The change is committed on the correct branch, tree left in a working state.
3. Pure logic has at least a smoke/unit check that runs without hardware; any
   hardware-dependent part has clear, copy-pasteable run instructions.
4. `TODO.md` is updated: box checked, handoff note written, new sub-tasks filed.
5. For a *research* step: the question it answers, the data/config behind the
   answer, and the next experiment are recorded (in `TODO.md` or a linked note).
