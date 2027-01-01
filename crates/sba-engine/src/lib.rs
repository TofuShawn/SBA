// Copyright (c) 2026 TofuShawn
// SPDX-License-Identifier: GPL-3.0-or-later

//! sba-engine — the native engine library (D97).
//!
//! Links the C search kernels (`src/engines/*.c`) and owns everything that
//! used to be Python glue: game dispatch for every non-AlphaZero engine,
//! the tree-reuse cache, the Normal 3x3 rules + tablebase, the Basic
//! heuristic and opening books, and position analysis. Exposed as
//! `bin/sba_engine.dll` / `.so` (the same artifact name the ctypes bridge
//! used to load) through one JSON-in/JSON-out entry point.

pub mod analysis;
pub mod books;
pub mod capi;
pub mod config;
pub mod engine;
pub mod eventlog_sink;
pub mod game;
pub mod i18n;
pub mod normal;
pub mod tablebase;

use std::ffi::{c_char, CStr, CString};

/// Bumped when the JSON protocol or ABI changes (`engines/native.py` checks it).
pub const ABI: i32 = 2;

#[no_mangle]
pub extern "C" fn sba_engine_abi() -> i32 {
    ABI
}

/// Handle one JSON request (NUL-terminated UTF-8 C string). Returns a
/// malloc'd C string the caller must release with `sba_engine_free`.
/// Both success and failure are JSON objects (`{"ok": ...}`).
#[no_mangle]
#[allow(clippy::not_unsafe_ptr_arg_deref)] // extern "C" entry point
pub extern "C" fn sba_engine_request(req: *const c_char) -> *mut c_char {
    if req.is_null() {
        return reply("{\"ok\":false,\"error\":\"null request\"}");
    }
    let Ok(text) = unsafe { CStr::from_ptr(req) }.to_str() else {
        return reply("{\"ok\":false,\"error\":\"request is not valid UTF-8\"}");
    };
    reply(&engine::handle_request(text))
}

#[no_mangle]
#[allow(clippy::not_unsafe_ptr_arg_deref)] // extern "C" entry point
pub extern "C" fn sba_engine_free(p: *mut c_char) {
    if !p.is_null() {
        unsafe {
            drop(CString::from_raw(p));
        }
    }
}

fn reply(text: &str) -> *mut c_char {
    // JSON never contains an interior NUL; replacing one defensively keeps
    // CString::new from panicking across the FFI boundary.
    let clean: String = text.chars().filter(|&c| c != '\0').collect();
    match CString::new(clean) {
        Ok(s) => s.into_raw(),
        Err(_) => CString::new("{\"ok\":false,\"error\":\"reply encoding\"}")
            .expect("static json")
            .into_raw(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ffi_roundtrip_ping_and_errors() {
        let req = CString::new("{\"op\":\"ping\"}").unwrap();
        let ptr = sba_engine_request(req.as_ptr());
        let out = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_string();
        sba_engine_free(ptr);
        assert!(out.contains("\"ok\":true"), "{out}");
        assert_eq!(sba_engine_abi(), ABI);

        let bad = CString::new("{oops").unwrap();
        let ptr = sba_engine_request(bad.as_ptr());
        let out = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_string();
        sba_engine_free(ptr);
        assert!(out.contains("\"ok\":false"), "{out}");
        sba_engine_free(std::ptr::null_mut());
    }
}
