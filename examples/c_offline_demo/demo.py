#!/usr/bin/env python3
"""Phase 8 (§33): Standalone Python ctypes demo invoking liblatent0_ffi.so 100% offline."""
import ctypes
import json
import os
import sys

LIB_PATH = os.environ.get("LATENT0_FFI_LIB", "target/release/liblatent0_ffi.so")
lib = ctypes.CDLL(LIB_PATH)

lib.latent0_version.restype = ctypes.c_char_p
lib.latent0_last_error.restype = ctypes.c_char_p
lib.latent0_string_free.argtypes = [ctypes.c_void_p]
lib.latent0_verify_artifact_json.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
lib.latent0_verify_artifact_json.restype = ctypes.c_int

lib.latent0_laya_load.argtypes = [ctypes.c_char_p]
lib.latent0_laya_load.restype = ctypes.c_void_p
lib.latent0_laya_systemone_json.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
lib.latent0_laya_systemone_json.restype = ctypes.c_int
lib.latent0_laya_free.argtypes = [ctypes.c_void_p]

print("Latent0 Python ctypes Offline Demo:", lib.latent0_version().decode())

# 1. Verify signed Laya L0ART003 artifact offline
hdr_ptr = ctypes.c_void_p()
rc = lib.latent0_verify_artifact_json(b"results/phase7_runs/laya_systemone_v3.l0art", None, ctypes.byref(hdr_ptr))
assert rc == 0, f"verify failed: {lib.latent0_last_error().decode()}"
hdr = json.loads(ctypes.string_at(hdr_ptr).decode())
lib.latent0_string_free(hdr_ptr)
print(f"Verified L0ART003 artifact_id={hdr['artifact_id']} model={hdr['model_id']} license={hdr['source_license']}")

# 2. Run REAL compiled Laya System One completely offline via C ABI!
handle = lib.latent0_laya_load(b"convaiinnovations/laya")
assert handle, f"laya load failed: {lib.latent0_last_error().decode()}"
req = {
    "model": "laya-latest",
    "state": "I was charged twice for my subscription this month. Please refund the extra charge.",
    "questions": {
        "billing": {"type": "noul", "instructions": "Is this message about billing?"},
        "urgency": {
            "type": "score",
            "instructions": "How urgent is this message?",
            "criteria": ["Can wait", "This week", "Today"],
        },
    },
}
resp_ptr = ctypes.c_void_p()
rc = lib.latent0_laya_systemone_json(handle, json.dumps(req).encode(), ctypes.byref(resp_ptr))
assert rc == 0, f"systemone failed: {lib.latent0_last_error().decode()}"
resp = json.loads(ctypes.string_at(resp_ptr).decode())
lib.latent0_string_free(resp_ptr)
lib.latent0_laya_free(handle)

print("Offline Laya System One response:", json.dumps(resp, indent=2))
assert resp["answers"]["billing"]["noul"] > 0.80
assert resp["answers"]["urgency"]["score"] > 1.2
print("Python ctypes Offline Demo PASSED (zero hosted network)!")
