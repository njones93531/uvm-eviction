"""GPU-free unit tests for :mod:`helm.policy`.

Runs two ways:

- ``python -m pytest src/tests``            (if pytest is installed)
- ``python src/tests/test_policy.py``       (stdlib-only fallback)
"""

import os
import sys

# Make ``import helm`` work when run as a plain script from anywhere.
_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import helm
from helm import policy
from helm.policy import (
    CORE_FLAGS,
    SPLIT_FLAGS,
    FLAGS,
    PolicyError,
    parse_policy,
    validate_policy,
    describe_flag,
)


def test_alphabet_matches_expected():
    assert CORE_FLAGS == {"m", "h", "d", "a"}
    assert SPLIT_FLAGS == {"s", "x"}
    assert set(FLAGS) == {"m", "h", "d", "a", "s", "x"}
    # Every flag has a non-empty description.
    assert all(FLAGS[f] for f in FLAGS)


def test_core_first_in_flags_ordering():
    assert list(FLAGS)[:4] == ["m", "h", "d", "a"]


def test_parse_basic():
    assert parse_policy("hhd") == ["h", "h", "d"]
    assert parse_policy("m") == ["m"]
    assert parse_policy("sxma") == ["s", "x", "m", "a"]


def test_parse_rejects_empty():
    _assert_raises(PolicyError, parse_policy, "")


def test_parse_rejects_non_string():
    _assert_raises(PolicyError, parse_policy, None)
    _assert_raises(PolicyError, parse_policy, ["h", "d"])


def test_parse_rejects_unknown_flag():
    _assert_raises(PolicyError, parse_policy, "hzd")
    # Error should point at the offending allocation index.
    try:
        parse_policy("hzd")
    except PolicyError as e:
        assert "allocation 1" in str(e)


def test_allow_split_false_rejects_split_flags():
    # Core flags still fine.
    assert parse_policy("hd", allow_split=False) == ["h", "d"]
    _assert_raises(PolicyError, parse_policy, "hs", allow_split=False)


def test_validate_length_check():
    assert validate_policy("hhd", 3) == ["h", "h", "d"]
    _assert_raises(PolicyError, validate_policy, "hhd", 2)
    _assert_raises(PolicyError, validate_policy, "hhd", 4)


def test_validate_no_length_check():
    assert validate_policy("hhd") == ["h", "h", "d"]


def test_validate_rejects_negative_n():
    _assert_raises(PolicyError, validate_policy, "h", -1)


def test_describe_flag():
    assert "migrate" in describe_flag("m")
    assert "host" in describe_flag("h")
    _assert_raises(PolicyError, describe_flag, "z")


def test_package_reexports():
    # The package surface should expose the same callables.
    assert helm.parse_policy is parse_policy
    assert helm.FLAGS is FLAGS
    assert helm.policy is policy


# --------------------------------------------------------------------------
# Minimal stdlib test runner so this file works without pytest installed.
# --------------------------------------------------------------------------
def _assert_raises(exc, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc:
        return
    raise AssertionError(
        f"expected {exc.__name__} from {fn.__name__}({args!r}, {kwargs!r})"
    )


def _main():
    tests = sorted(
        (name, obj)
        for name, obj in globals().items()
        if name.startswith("test_") and callable(obj)
    )
    failures = 0
    for name, fn in tests:
        try:
            fn()
            print(f"ok   {name}")
        except Exception as e:  # noqa: BLE001 - test harness wants all failures
            failures += 1
            print(f"FAIL {name}: {e.__class__.__name__}: {e}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_main())
