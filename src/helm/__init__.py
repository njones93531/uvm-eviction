"""auto-HELM: a drop-in library for UVM data placement.

See ``src/README.md`` and ``AGENT.md`` for the research context. This package
holds the library core. Pure, GPU-free logic (policy parsing, config schema,
classifier, descent search, metric math) is kept importable and testable
without a GPU, root, or SLURM; hardware/driver/SLURM glue is kept separate.

Currently implemented:

- :mod:`helm.policy` — the placement-policy flag alphabet and policy-string
  parsing/validation.
"""

from . import policy
from .policy import (
    CORE_FLAGS,
    SPLIT_FLAGS,
    FLAGS,
    PolicyError,
    parse_policy,
    validate_policy,
    describe_flag,
)

__all__ = [
    "policy",
    "CORE_FLAGS",
    "SPLIT_FLAGS",
    "FLAGS",
    "PolicyError",
    "parse_policy",
    "validate_policy",
    "describe_flag",
]
