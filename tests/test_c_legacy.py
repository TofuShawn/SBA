# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""The documented legacy-DLL fallback.

`cengine._load()` supports a rollout-only DLL (`src/sba_rollout.dll`) as a
degraded path. Binding the pattern kernel unconditionally made that path die
on the first `_bind` with an AttributeError that `except OSError` could not
catch, so every later call raised instead of falling back to Python.
"""

import os

import pytest

from engines import cengine as ce


class _RolloutOnlyLib:
    """The legacy surface: sba_rollout and nothing else."""

    def __init__(self):
        self.sba_rollout = lambda *args: 1

    def __getattr__(self, name):
        raise AttributeError("undefined symbol: %s" % name)


class _EmptyLib:
    """A DLL that exports none of the symbols we need."""

    def __getattr__(self, name):
        raise AttributeError("undefined symbol: %s" % name)


def _point_at_legacy(monkeypatch, factory):
    monkeypatch.setattr(ce, "_ENGINE_LIB", os.path.join(ce._ROOT, "src", "no_such.dll"))
    monkeypatch.setattr(ce, "_LEGACY_LIB", os.path.abspath(__file__))
    # patch cengine's own loader reference, not `ctypes.CDLL` — that is the
    # shared module object, so a global patch also feeds the fake library to
    # az.rustbridge and poisons it for the rest of the session
    monkeypatch.setattr(ce, "_cdll", lambda _path: factory())
    monkeypatch.setattr(ce, "_lib", None)
    monkeypatch.setattr(ce, "_has_engine", False)


def test_legacy_rollout_only_dll_is_usable(monkeypatch):
    """A rollout-only DLL must load (plain kernel only), not raise."""
    _point_at_legacy(monkeypatch, _RolloutOnlyLib)
    assert ce._load() is not None
    assert ce.available(engine=False) is True
    # the full engine is what engine=True asks for
    assert ce.available(engine=True) is False


def test_legacy_dll_pattern_request_degrades_to_plain_rollout(monkeypatch):
    """Asking the legacy DLL for the pattern policy must fall back to the
    plain kernel rather than touching a symbol it does not export."""
    from az.rustbridge import RustUltimateGame

    _point_at_legacy(monkeypatch, _RolloutOnlyLib)
    result = ce.rollout_state(RustUltimateGame(), rng_seed=1, pattern=True)
    assert result is not None


def test_unusable_dll_leaves_no_half_bound_library(monkeypatch, caplog):
    """A DLL missing even sba_rollout must reset the module to "no engine"
    so the Python engines take over."""
    _point_at_legacy(monkeypatch, _EmptyLib)
    with caplog.at_level("WARNING"):
        assert ce._load() is None
    assert ce.available(engine=True) is False
    assert ce.available(engine=False) is False
    assert "falling back to Python" in caplog.text


@pytest.mark.parametrize("engine", [False, True])
def test_available_is_false_when_nothing_is_loadable(monkeypatch, engine):
    monkeypatch.setattr(ce, "_ENGINE_LIB", os.path.join(ce._ROOT, "src", "no_such.dll"))
    monkeypatch.setattr(ce, "_LEGACY_LIB", os.path.join(ce._ROOT, "src", "no_such2.dll"))
    monkeypatch.setattr(ce, "_lib", None)
    monkeypatch.setattr(ce, "_has_engine", False)
    assert ce.available(engine=engine) is False
