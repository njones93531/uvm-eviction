# `src/` — the auto-HELM library

This is the home for the **auto-HELM** library: the drop-in UVM data-placement
core described in `AGENT.md`. All new code for the research program lives here
(`AGENT.md` §2.1). Logic in the older trees (`benchmarks/scriptsv4/`,
`tools/fault_plotsv4/`, `tools/sysloggerv2/`, …) is prior work to **repurpose
into `src/`**, not to extend in place.

## Layout

```
src/
  README.md            this file
  helm/                the library package (pure logic + glue, kept separate)
    __init__.py
    policy.py          placement-policy flag alphabet + policy-string parsing
                       (pure, GPU-free, testable)
  tests/               GPU-free unit/smoke tests
    __init__.py
    test_policy.py
```

As more of the program lands, expected modules (see `TODO.md`):

- `helm/config.py` — the one config-file schema (per-allocation / per-kernel
  placement, mode that produced it, machine/driver it is valid for). Step 1.
- `helm/classify.py` — the pretrained decision path, repurposed from
  `tools/fault_plotsv4/main.py`. Step 2.
- `helm/descent.py` — descent search over the configuration space. Step 3.
- hardware/SLURM glue (driver reload, syslogger capture, run orchestration)
  kept **separate** from the pure logic above so the pure parts import and test
  without a GPU (`AGENT.md` §6).

## Design rules (from `AGENT.md`)

- **Pure logic separated from hardware glue.** Classifier, descent search,
  config parsing and metric math must be importable and testable without a GPU,
  root, or SLURM.
- **One config schema.** Once `helm/config.py` lands it is the single source of
  truth for placement; migrate callers to read it instead of growing new
  flag-string conventions.
- **Reuse before building** (`AGENT.md` §2.2): check the older trees first,
  bring the logic in here, and retire what it supersedes (noted in `TODO.md`).

## The placement-policy flag alphabet

A placement is one character per managed allocation, in allocation order. The
authoritative set of mechanisms is `benchmarks/strategied/common/accpol.h`
(the runtime path). `helm/policy.py` mirrors it:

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
> while `apply_strat.sh` currently injects only `m/d/a/h`. `helm/policy.py`
> treats `m/h/d/a` as the **core** flags and `s/x` as **split** flags that
> require a split fraction; see the module docstring.

## Running the tests (no GPU needed)

```bash
python -m pytest src/tests            # if pytest is installed
python src/tests/test_policy.py       # stdlib-only fallback
```
