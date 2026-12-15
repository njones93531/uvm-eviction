# `src/` — the auto-HELM library

This is the home for the **auto-HELM** library: the drop-in UVM data-placement
core described in `AGENT.md`. All new code for the research program lives here
(`AGENT.md` §2.1). Logic in the older trees (`benchmarks/scriptsv4/`,
`tools/fault_plotsv4/`, `tools/sysloggerv2/`, …) is prior work to **repurpose
into `src/`**, not to extend in place.

## Architecture: C core + Python analysis

The program splits along the GPU boundary:

- **`core/` — the C library** (the drop-in piece). This is what CUDA apps link
  against. It consults the placement config at allocation time and applies the
  placement using the `accpol.h` mechanisms (`cudaMemAdvise` / `cudaMalloc` /
  `cudaMemPrefetchAsync`). The *pure* parts — the flag alphabet, policy-string
  validation, and (later) the config-file schema read/write — build and test
  **without CUDA or a GPU**; the CUDA-backed placement wrappers are kept in a
  separate build target so the pure core stays hardware-free.

- **`analysis/` — the Python offline tooling** (see `analysis/README.md`). The
  HELM classifier and the descent search run offline, consume the metrics CSVs,
  and **emit a config file that the C core reads**. These do not run inside the
  target application and have no reason to be C; they repurpose the existing
  Python in `tools/fault_plotsv4/main.py` (Step 2) and the descent work
  (Step 3).

The **config file is the contract between the two halves**: Python writes it,
the C core reads it. Defining that one schema is Step 1 (`TODO.md`).

## Layout

```
src/
  README.md               this file
  core/                   the C drop-in library
    Makefile              make / make test / make clean (GPU-free)
    include/helm/
      policy.h            placement-policy flag alphabet + validation (C API)
    src/
      policy.c            implementation (pure C, no CUDA)
    tests/
      test_policy.c       GPU-free unit tests
    build/                (ignored) compiled objects, libhelm.a, test binaries
  analysis/               Python offline tooling (classifier/descent); Steps 2–3
    README.md
```

Expected to land as the program proceeds (`TODO.md`):

- `core/include/helm/config.h` + `core/src/config.c` — the one config-file
  schema (per-allocation / per-kernel placement, mode that produced it,
  machine/driver it is valid for). Pure read/write/validate. **Step 1.**
- `core/src/placement.cu` (or a CUDA-guarded `.c`) — the allocation wrappers
  that apply a policy at runtime, repurposed from
  `benchmarks/strategied/common/accpol.h`. CUDA-backed; separate build target.
  **Step 1.**
- `analysis/` — the repurposed classifier and descent search. **Steps 2–3.**

## Design rules (from `AGENT.md`)

- **Pure logic separated from hardware glue.** The flag/policy/config/metric
  logic must build and test without a GPU, root, or SLURM. In C that means the
  non-CUDA sources compile with a plain `cc`; CUDA sources live behind their own
  target.
- **One config schema.** Once the config lands it is the single source of truth
  for placement; migrate callers to read it instead of growing new flag-string
  conventions.
- **Reuse before building** (`AGENT.md` §2.2): check the older trees first,
  bring the logic in here, and retire what it supersedes (noted in `TODO.md`).

## The placement-policy flag alphabet

A placement is one character per managed allocation, in allocation order. The
authoritative set of mechanisms is `benchmarks/strategied/common/accpol.h`
(the runtime path). `core/include/helm/policy.h` mirrors it:

| flag | meaning | mechanism |
|------|---------|-----------|
| `m`  | migrate (default UVM) | do nothing; demand-migrate |
| `h`  | pin to host | `cudaMemAdvise` preferred = CPU, `AccessedBy` = device |
| `d`  | pin to device | `cudaMalloc` + `cudaMemcpy`, free the managed ptr |
| `a`  | pin to device (async) | `cudaMemAdvise` preferred = device + `cudaMemPrefetchAsync` |
| `s`  | split host/device | preferred = device, first `perc` to host, prefetch the rest |
| `x`  | split, no prefetch | like `s` without the prefetch |

> **Note:** `AGENT.md` §3 lists only `m/h/d/a`. The runtime (`accpol.h`) also
> implements `s` and `x` (both need the `-r <perc>` memory-pressure fraction),
> while `apply_strat.sh` currently injects only `m/d/a/h`. `policy.h` treats
> `m/h/d/a` as core flags and `s/x` as split flags (`allow_split`); see its
> header comment.

## Building and testing the core (no GPU needed)

```bash
make -C src/core test     # build libhelm.a + run the GPU-free unit tests
make -C src/core          # just build the static library
make -C src/core clean
```
