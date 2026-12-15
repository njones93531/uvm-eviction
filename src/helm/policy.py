"""Placement-policy flag alphabet and policy-string parsing.

A **placement policy** is a string with one character per managed allocation,
in allocation order (``AGENT.md`` §3). Example: ``"hhd"`` places allocations 0
and 1 on the host and allocation 2 on the device.

This module is the single Python definition of the flag alphabet and the only
place that parses/validates policy strings. It is **pure** — no CUDA, no GPU,
no filesystem — so it imports and tests without hardware. It mirrors the
authoritative runtime implementation in
``benchmarks/strategied/common/accpol.h``.

Flag alphabet
-------------
Core flags (one allocation, no extra parameter):

====  ======================  =================================================
flag  meaning                 mechanism (see ``accpol.h``)
====  ======================  =================================================
``m`` migrate (default UVM)   do nothing; let UVM demand-migrate
``h`` pin to host             ``cudaMemAdvise`` preferred=CPU, AccessedBy=device
``d`` pin to device           ``cudaMalloc`` + ``cudaMemcpy``, free managed ptr
``a`` pin to device (async)   advise preferred=device + ``cudaMemPrefetchAsync``
====  ======================  =================================================

Split flags (need a split fraction, supplied at runtime via ``-r <perc>``):

====  ============================  ===========================================
flag  meaning                       mechanism
====  ============================  ===========================================
``s`` split host/device            preferred=device, first ``perc`` to host,
                                    prefetch the remainder to device
``x`` split host/device, no fetch  like ``s`` without the prefetch
====  ============================  ===========================================

.. note::
   ``AGENT.md`` §3 documents only ``m/h/d/a``. The runtime (``accpol.h``) also
   implements ``s`` and ``x``; the code-rewriting helper
   ``benchmarks/scriptsv4/apply_strat.sh`` currently injects only ``m/d/a/h``.
   Keep this module in step with ``accpol.h`` (the runtime is authoritative);
   use :data:`CORE_FLAGS` when you need only the always-safe single-allocation
   flags.
"""

from __future__ import annotations

from typing import List, Mapping, Optional

__all__ = [
    "CORE_FLAGS",
    "SPLIT_FLAGS",
    "FLAGS",
    "PolicyError",
    "parse_policy",
    "validate_policy",
    "describe_flag",
]


# flag -> human-readable description. Order matters: it is the canonical flag
# ordering used by anything that enumerates the alphabet.
_CORE: "Mapping[str, str]" = {
    "m": "migrate (default UVM demand paging)",
    "h": "pin to host (preferred=CPU, accessed-by device)",
    "d": "pin to device (cudaMalloc + copy, free managed ptr)",
    "a": "pin to device, async (advise preferred=device + prefetch)",
}

_SPLIT: "Mapping[str, str]" = {
    "s": "split host/device (first `perc` host, prefetch rest to device)",
    "x": "split host/device, no prefetch",
}

#: The always-safe single-allocation flags, as a frozenset.
CORE_FLAGS = frozenset(_CORE)

#: The split flags, which require a runtime split fraction (`-r <perc>`).
SPLIT_FLAGS = frozenset(_SPLIT)

#: Every supported flag -> description. ``m/h/d/a`` first, then ``s/x``.
FLAGS = {**_CORE, **_SPLIT}


class PolicyError(ValueError):
    """Raised when a policy string is malformed or uses an unknown flag."""


def describe_flag(flag: str) -> str:
    """Return the human-readable description of a single policy flag.

    Raises :class:`PolicyError` if ``flag`` is not a supported flag.
    """
    try:
        return FLAGS[flag]
    except (KeyError, TypeError):
        raise PolicyError(_unknown_flag_message(flag)) from None


def parse_policy(policy: str, *, allow_split: bool = True) -> List[str]:
    """Parse a policy string into a list of per-allocation flags.

    ``parse_policy("hhd") == ["h", "h", "d"]``.

    Parameters
    ----------
    policy:
        One character per managed allocation, in allocation order.
    allow_split:
        If ``False``, the split flags ``s``/``x`` are rejected (use when the
        consumer, e.g. ``apply_strat.sh``, implements only the core flags).

    Raises
    ------
    PolicyError
        If ``policy`` is not a string, is empty, or contains an unsupported
        flag. The empty string is rejected because a policy always describes at
        least one allocation; callers that want "no allocations" should not
        call this.
    """
    if not isinstance(policy, str):
        raise PolicyError(f"policy must be a string, got {type(policy).__name__}")
    if policy == "":
        raise PolicyError("policy string is empty (expected one flag per allocation)")

    allowed = CORE_FLAGS if not allow_split else (CORE_FLAGS | SPLIT_FLAGS)
    flags: List[str] = []
    for i, ch in enumerate(policy):
        if ch not in allowed:
            raise PolicyError(
                f"allocation {i}: {_unknown_flag_message(ch, allowed)}"
            )
        flags.append(ch)
    return flags


def validate_policy(
    policy: str,
    n_allocs: Optional[int] = None,
    *,
    allow_split: bool = True,
) -> List[str]:
    """Validate a policy string, optionally against a known allocation count.

    Returns the parsed per-allocation flag list (same as :func:`parse_policy`)
    so callers can validate and consume in one step.

    Parameters
    ----------
    policy:
        The policy string.
    n_allocs:
        If given, the policy must have exactly this many flags — one per
        managed allocation. ``None`` skips the length check.
    allow_split:
        Passed through to :func:`parse_policy`.

    Raises
    ------
    PolicyError
        On any malformed flag, or on a length mismatch when ``n_allocs`` is
        given.
    """
    flags = parse_policy(policy, allow_split=allow_split)
    if n_allocs is not None:
        if n_allocs < 0:
            raise PolicyError(f"n_allocs must be non-negative, got {n_allocs}")
        if len(flags) != n_allocs:
            raise PolicyError(
                f"policy {policy!r} has {len(flags)} flag(s) but the app has "
                f"{n_allocs} managed allocation(s)"
            )
    return flags


def _unknown_flag_message(flag, allowed=None) -> str:
    allowed = FLAGS.keys() if allowed is None else allowed
    supported = ", ".join(repr(f) for f in FLAGS if f in allowed)
    return f"unknown policy flag {flag!r} (supported: {supported})"
