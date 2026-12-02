//! Phase 8 (§33): Stable Native C ABI (`liblatent0_ffi.so` / `liblatent0_ffi.a`).
//!
//! Enables C, C++, Python (`ctypes`), Go (`cgo`), Swift, and mobile/desktop apps to verify signed
//! `L0ART003` artifacts and execute real compiled Latent0 models (embeddings, Laya System One
//! decision models) completely offline without any hosted network or coordinator dependency.

use ed25519_dalek::SigningKey;
use latent0_universal::artifact_v3::{UniversalArtifactV3, hex_decode_32};
use latent0_universal::embeddings::CompiledEmbeddingEngine;
use latent0_universal::ir::SecurityMode;
use latent0_universal::laya::{CompiledLayaEngine, SystemOneRequest};
use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char, c_int};
use std::path::Path;
use std::ptr;

thread_local! {
    static LAST_ERROR: RefCell<Option<CString>> = const { RefCell::new(None) };
}

fn set_last_error(msg: impl Into<String>) {
    let s = msg.into().replace('\0', " ");
    LAST_ERROR.with(|cell| {
        *cell.borrow_mut() = CString::new(s).ok();
    });
}

fn clear_last_error() {
    LAST_ERROR.with(|cell| {
        *cell.borrow_mut() = None;
    });
}

unsafe fn cstr_to_str<'a>(p: *const c_char) -> Result<&'a str, String> {
    if p.is_null() {
        return Err("null string pointer".into());
    }
    unsafe { CStr::from_ptr(p) }
        .to_str()
        .map_err(|e| format!("invalid UTF-8 string: {e}"))
}

fn into_raw_cstring(s: String) -> *mut c_char {
    match CString::new(s.replace('\0', " ")) {
        Ok(c) => c.into_raw(),
        Err(_) => ptr::null_mut(),
    }
}

/// Return static ABI version string (caller must NOT free).
#[unsafe(no_mangle)]
pub extern "C" fn latent0_version() -> *const c_char {
    c"latent0-ffi/0.1.0 (abi=1, artifact=L0ART003)".as_ptr()
}

/// Return thread-local last error message, or NULL if no error occurred (caller must NOT free).
#[unsafe(no_mangle)]
pub extern "C" fn latent0_last_error() -> *const c_char {
    LAST_ERROR.with(|cell| match cell.borrow().as_ref() {
        Some(c) => c.as_ptr(),
        None => ptr::null(),
    })
}

/// Free any heap string allocated and returned by `latent0_*` functions.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn latent0_string_free(s: *mut c_char) {
    if !s.is_null() {
        unsafe {
            let _ = CString::from_raw(s);
        }
    }
}

/// Verify an Ed25519-signed `L0ART003` artifact file on disk offline.
/// - `trusted_pk_hex`: optional 64-char hex Ed25519 public key (pass NULL to verify self-consistency only).
/// - `out_header_json`: receives heap-allocated JSON header (free with `latent0_string_free`).
/// Returns `0` on success, non-zero on error (inspect `latent0_last_error()`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn latent0_verify_artifact_json(
    artifact_path: *const c_char,
    trusted_pk_hex: *const c_char,
    out_header_json: *mut *mut c_char,
) -> c_int {
    clear_last_error();
    if out_header_json.is_null() {
        set_last_error("out_header_json is null");
        return -1;
    }
    unsafe { *out_header_json = ptr::null_mut() };
    let path_str = match unsafe { cstr_to_str(artifact_path) } {
        Ok(s) => s,
        Err(e) => {
            set_last_error(e);
            return -2;
        }
    };
    let pk_opt = if trusted_pk_hex.is_null() {
        None
    } else {
        match unsafe { cstr_to_str(trusted_pk_hex) }.and_then(|s| hex_decode_32(s).map_err(|e| e.to_string())) {
            Ok(pk) => Some(pk),
            Err(e) => {
                set_last_error(e);
                return -3;
            }
        }
    };
    match UniversalArtifactV3::load_verified(Path::new(path_str), pk_opt.as_ref()) {
        Ok(art) => match serde_json::to_string(&art.header) {
            Ok(json) => {
                unsafe { *out_header_json = into_raw_cstring(json) };
                0
            }
            Err(e) => {
                set_last_error(e.to_string());
                -4
            }
        },
        Err(e) => {
            set_last_error(e.to_string());
            -5
        }
    }
}

/// Opaque handle to an offline compiled embedding engine (`BAAI/bge-small-en-v1.5`).
pub struct Latent0EmbeddingHandle {
    engine: CompiledEmbeddingEngine,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn latent0_embedding_load(model_id: *const c_char) -> *mut Latent0EmbeddingHandle {
    clear_last_error();
    let mid = match unsafe { cstr_to_str(model_id) } {
        Ok(s) => s,
        Err(e) => {
            set_last_error(e);
            return ptr::null_mut();
        }
    };
    let sk = SigningKey::from_bytes(&[0xF1u8; 32]);
    match CompiledEmbeddingEngine::load_and_compile(mid, &sk) {
        Ok(engine) => Box::into_raw(Box::new(Latent0EmbeddingHandle { engine })),
        Err(e) => {
            set_last_error(e.to_string());
            ptr::null_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn latent0_embedding_dim(handle: *const Latent0EmbeddingHandle) -> c_int {
    if handle.is_null() {
        return -1;
    }
    unsafe { (*handle).engine.config.hidden_size as c_int }
}

/// Compute a normalized embedding vector into caller-provided `out_buf` of length `out_len`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn latent0_embedding_compute(
    handle: *const Latent0EmbeddingHandle,
    text: *const c_char,
    out_buf: *mut f32,
    out_len: usize,
) -> c_int {
    clear_last_error();
    if handle.is_null() || out_buf.is_null() {
        set_last_error("null handle or out_buf");
        return -1;
    }
    let s = match unsafe { cstr_to_str(text) } {
        Ok(v) => v,
        Err(e) => {
            set_last_error(e);
            return -2;
        }
    };
    let eng = unsafe { &(*handle).engine };
    match eng.embed_native(s) {
        Ok(vec) => {
            if out_len < vec.len() {
                set_last_error(format!("out_len {} < embedding dim {}", out_len, vec.len()));
                return -3;
            }
            unsafe {
                ptr::copy_nonoverlapping(vec.as_ptr(), out_buf, vec.len());
            }
            vec.len() as c_int
        }
        Err(e) => {
            set_last_error(e.to_string());
            -4
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn latent0_embedding_free(handle: *mut Latent0EmbeddingHandle) {
    if !handle.is_null() {
        unsafe {
            drop(Box::from_raw(handle));
        }
    }
}

/// Opaque handle to an offline compiled Laya System One decision engine (`convaiinnovations/laya`).
pub struct Latent0LayaHandle {
    engine: CompiledLayaEngine,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn latent0_laya_load(model_id: *const c_char) -> *mut Latent0LayaHandle {
    clear_last_error();
    let mid = match unsafe { cstr_to_str(model_id) } {
        Ok(s) => s,
        Err(e) => {
            set_last_error(e);
            return ptr::null_mut();
        }
    };
    let sk = SigningKey::from_bytes(&[0xF2u8; 32]);
    match CompiledLayaEngine::load_and_compile(mid, &sk) {
        Ok(engine) => Box::into_raw(Box::new(Latent0LayaHandle { engine })),
        Err(e) => {
            set_last_error(e.to_string());
            ptr::null_mut()
        }
    }
}

/// Evaluate a TypeSafe-compatible `SystemOneRequest` JSON string offline and return `SystemOneResponse` JSON.
/// Caller must free `*out_resp_json` with `latent0_string_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn latent0_laya_systemone_json(
    handle: *const Latent0LayaHandle,
    req_json: *const c_char,
    out_resp_json: *mut *mut c_char,
) -> c_int {
    clear_last_error();
    if handle.is_null() || out_resp_json.is_null() {
        set_last_error("null handle or out_resp_json");
        return -1;
    }
    unsafe { *out_resp_json = ptr::null_mut() };
    let req_str = match unsafe { cstr_to_str(req_json) } {
        Ok(s) => s,
        Err(e) => {
            set_last_error(e);
            return -2;
        }
    };
    let mut req: SystemOneRequest = match serde_json::from_str(req_str) {
        Ok(r) => r,
        Err(e) => {
            set_last_error(format!("invalid SystemOneRequest JSON: {e}"));
            return -3;
        }
    };
    if req.security_mode.is_none() {
        req.security_mode = Some(SecurityMode::NativeLocal);
    }
    let eng = unsafe { &(*handle).engine };
    match eng.evaluate_systemone(&req) {
        Ok((resp, _diag)) => match serde_json::to_string(&resp) {
            Ok(out) => {
                unsafe { *out_resp_json = into_raw_cstring(out) };
                0
            }
            Err(e) => {
                set_last_error(e.to_string());
                -4
            }
        },
        Err(e) => {
            set_last_error(e.to_string());
            -5
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn latent0_laya_free(handle: *mut Latent0LayaHandle) {
    if !handle.is_null() {
        unsafe {
            drop(Box::from_raw(handle));
        }
    }
}
