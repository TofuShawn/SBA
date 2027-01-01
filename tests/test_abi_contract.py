# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""ABI contract guards for the hand-written mirrors (D97).

Two mirrors are still maintained by hand:
- `sba-engine/src/capi.rs`'s `#[repr(C)]` structs vs `sba_ultt.h`'s
  typedefs (the C search kernels are linked into the sba_engine cdylib);
- `rustbridge.py`'s ctypes structs vs `sba-game`'s `lib.rs` exports.

sba_flat_mcts once lost a single c_int32 in a mirror: the whole Flat MCTS
backend crashed at runtime while the full suite stayed green, because
nothing compared the two sides. These tests rebuild both layouts from the
authoritative declarations and compare field order, widths, offsets and
sizeof; they also check every header export is declared on the Rust side.
No ABI changes and no rebuild are needed to run them.
"""

import ctypes
import re
from pathlib import Path

import pytest

from az import rustbridge

ROOT = Path(__file__).resolve().parents[1]
HEADER = (ROOT / "src" / "engines" / "sba_ultt.h").read_text(encoding="utf-8")
RUST = (ROOT / "crates" / "sba-game" / "src" / "lib.rs").read_text(encoding="utf-8")
CAPI = (ROOT / "crates" / "sba-engine" / "src" / "capi.rs").read_text(encoding="utf-8")

C_TYPES = {
    "double": ctypes.c_double,
    "float": ctypes.c_float,
    "int32_t": ctypes.c_int32,
    "uint8_t": ctypes.c_uint8,
    "uint32_t": ctypes.c_uint32,
    "uint64_t": ctypes.c_uint64,
}

RUST_TYPES = {
    "[u16; 9]": ctypes.c_uint16 * 9,
    "u16": ctypes.c_uint16,
    "u8": ctypes.c_uint8,
    "i32": ctypes.c_int32,
    "f32": ctypes.c_float,
    "f64": ctypes.c_double,
}


def _c_structs(text):
    """name -> field lines, for every `typedef struct { ... } Name;`."""
    return {
        m.group(2): m.group(1)
        for m in re.finditer(r"typedef struct \{(.*?)\}\s*(\w+)\s*;", text, re.S)
    }


def _c_fields(text, name):
    structs = _c_structs(text)
    assert name in structs, name
    fields = []
    for raw in structs[name].splitlines():
        line = raw.split("/*")[0].strip()
        if not line:
            continue
        m = re.match(r"(\w+)\s+(\w+)\s*(\[\d+\])?\s*;", line)
        assert m, "unparsed C field: %r" % line
        ctype, fname, array = m.groups()
        base = C_TYPES[ctype]
        fields.append((fname, base * int(array[1:-1]) if array else base))
    return fields


def _rust_fields(text, name):
    m = re.search(r"pub struct " + re.escape(name) + r"\s*\{(.*?)\n\}", text, re.S)
    assert m, name
    fields = []
    for raw in m.group(1).splitlines():
        line = raw.split("//")[0].strip()
        if not line:
            continue
        f = re.match(r"pub\s+(\w+)\s*:\s*([^,]+?)\s*,?$", line)
        assert f, "unparsed Rust field: %r" % line
        fields.append((f.group(1), RUST_TYPES[f.group(2).strip()]))
    return fields


def _as_struct(parsed, label):
    return type("Auto" + label, (ctypes.Structure,), {"_fields_": parsed})


def _assert_same_layout(parsed, handwritten, label):
    """Rebuild the struct from the declaration, then compare it to the
    hand-written mirror field by field."""
    auto = _as_struct(parsed, label)
    assert [n for n, _ in parsed] == [n for n, _ in handwritten._fields_], label
    assert ctypes.sizeof(auto) == ctypes.sizeof(handwritten), label
    for name, _ in parsed:
        assert getattr(auto, name).offset == getattr(handwritten, name).offset, (label, name)


def _assert_c_matches_rust(label):
    """The C typedef is authoritative; the Rust mirror must match it."""
    c_fields = _c_fields(HEADER, label)
    rust_fields = _rust_fields(CAPI, "C" + label.removeprefix("Sba"))
    assert [n for n, _ in c_fields] == [n for n, _ in rust_fields], label
    c_struct = _as_struct(c_fields, label + "_c")
    rust_struct = _as_struct(rust_fields, label + "_rust")
    assert ctypes.sizeof(c_struct) == ctypes.sizeof(rust_struct), label
    for name, _ in c_fields:
        assert getattr(c_struct, name).offset == getattr(rust_struct, name).offset, (label, name)


def test_c_search_opts_layout():
    _assert_c_matches_rust("SbaSearchOpts")


def test_c_pro_opts_layout():
    _assert_c_matches_rust("SbaProOpts")


def test_rust_state_layout():
    assert "#[repr(C)]" in RUST
    _assert_same_layout(_rust_fields(RUST, "SbaState"), rustbridge.SbaState, "SbaState")


def test_rust_abi_constant_matches_source():
    m = re.search(r"pub const ABI:\s*i32\s*=\s*(\d+)\s*;", RUST)
    assert m and int(m.group(1)) == rustbridge.ABI


def test_header_exports_are_declared_in_the_rust_bindings():
    """Every `sba_*` kernel the header promises must appear in capi.rs —
    the layout mirrors above are worthless if a whole export is missing."""
    decls = re.findall(r"int32_t\s+__stdcall\s+(sba_\w+)\s*\((.*?)\)\s*;", HEADER, re.S)
    assert len(decls) >= 10, "header parser found too few exports"
    for name, args in decls:
        m = re.search(r"\bfn\s+" + re.escape(name) + r"\s*\((.*?)\)\s*(?:->|\{)", CAPI, re.S)
        assert m, f"{name} is declared in sba_ultt.h but missing from capi.rs"
        rust_args = [a for a in m.group(1).split(",") if a.strip()]
        params = [a for a in args.split(",") if a.strip()]
        expected = 0 if params == ["void"] else len(params)
        assert len(rust_args) == expected, (name, expected, len(rust_args))


def test_rust_export_arities_match_the_bindings():
    if not rustbridge.available():
        pytest.skip("sba_game cdylib not built")
    lib = rustbridge._LIB
    decls = re.findall(
        r'#\[no_mangle\]\s*pub extern "C" fn (\w+)\s*\((.*?)\)\s*(?:->[^{]*)?\{', RUST, re.S
    )
    assert len(decls) >= 10, "Rust parser found too few exports"
    for name, args in decls:
        fn = getattr(lib, name)
        expected = len([a for a in args.split(",") if a.strip()])
        assert fn.argtypes is not None, "%s has no argtypes" % name
        assert len(fn.argtypes) == expected, (name, expected, len(fn.argtypes))
