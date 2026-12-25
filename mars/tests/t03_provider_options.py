#!/usr/bin/env python3
"""T03 provider options surface: OrtHPCCProviderOptions contract.

Two legs:
  A. Python provider_options dict path (CUDA-compatible option set):
     device_id / gpu_mem_limit / arena_extend_strategy (enum names) /
     do_copy_in_default_stream / cudnn_conv_algo_search; plus
     get_provider_options() read-back.
     Characterization: contract-reserved fields (hpcc_graph_opt_shape,
     keep_model_precision, ...) are NOT part of the Python dict path --
     the upstream 1.12 FromProviderOptions rejects unknown keys; they exist
     on the C struct path (OrtHPCCProviderOptions) only. Verified empirically.
  B. C API export surface: OrtSessionOptionsAppendExecutionProvider_HPCC +
     OrtGetApiBase exported by the shared libonnxruntime build (nm/readelf +
     ctypes dlsym). Functional C/C++ contract verification lives in t06
     (custom_op demo: OrtHPCCProviderOptions + AppendExecutionProvider_HPCC).
"""
import ctypes
import os
import shutil
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (HPCC_EP, CPU_EP, DEVICE_ID, check, finish, info,  # noqa: E402
                    gen_add, gen_conv_relu, make_session)

RESERVED_KEYS = {
    "hpcc_graph_opt_shape": "1x3x16x16",
    "hpcc_graph_max_opt_batch": 4,
    "keep_model_precision": 1,
    "inference_workspace": 0,
    "io_workspace": 0,
    "io_pinned_workspace": 0,
    "io_cpu_workspace": 0,
    "op_format_force_nhwc": 0,
    "op_fuse_pggtr": 0,
    "op_fuse_mul_reducesum": 0,
    "op_fuse_resize_add": 0,
}


def leg_a_python_options():
    import onnxruntime as ort

    model = gen_add()
    feeds = {"A": np.ones((1, 4), np.float32), "B": np.full((1, 4), 2.0, np.float32)}
    ref = None

    cases = [
        ("device_id", {"device_id": DEVICE_ID}),
        ("gpu_mem_limit", {"device_id": DEVICE_ID,
                           "gpu_mem_limit": 2 * 1024 * 1024 * 1024}),
        ("arena_extend_strategy=kNextPowerOfTwo",
         {"device_id": DEVICE_ID, "arena_extend_strategy": "kNextPowerOfTwo"}),
        ("arena_extend_strategy=kSameAsRequested",
         {"device_id": DEVICE_ID, "arena_extend_strategy": "kSameAsRequested"}),
        ("do_copy_in_default_stream=0",
         {"device_id": DEVICE_ID, "do_copy_in_default_stream": 0}),
        ("do_copy_in_default_stream=1",
         {"device_id": DEVICE_ID, "do_copy_in_default_stream": 1}),
    ]
    for name, opts in cases:
        try:
            sess = ort.InferenceSession(model, providers=[HPCC_EP],
                                        provider_options=[opts])
            out = sess.run(None, feeds)[0]
            if ref is None:
                ref = out
            ok = out.shape == (1, 4) and bool(np.isfinite(out).all())
            check(f"provider_options[{name}]", ok)
        except Exception as e:  # noqa: BLE001
            check(f"provider_options[{name}]", False, repr(e)[:160])

    # cudnn_conv_algo_search variants need a conv model
    conv_model, _, _ = gen_conv_relu()
    conv_feed = {"X": np.random.default_rng(3).standard_normal((1, 3, 16, 16)).astype(np.float32)}
    for algo in ("DEFAULT", "HEURISTIC", "EXHAUSTIVE"):
        try:
            sess = ort.InferenceSession(
                conv_model, providers=[HPCC_EP],
                provider_options=[{"device_id": DEVICE_ID,
                                   "cudnn_conv_algo_search": algo}])
            out = sess.run(None, conv_feed)[0]
            check(f"provider_options[cudnn_conv_algo_search={algo}]",
                  out.shape == (1, 4, 14, 14) and bool(np.isfinite(out).all()))
        except Exception as e:  # noqa: BLE001
            check(f"provider_options[cudnn_conv_algo_search={algo}]",
                  False, repr(e)[:160])

    # read-back: get_provider_options() -- keyed by the INTERNAL provider
    # name (the HPCC EP instance is the CUDA-compatible EP; see KI-ORT-01).
    try:
        sess = ort.InferenceSession(model, providers=[HPCC_EP],
                                    provider_options=[{"device_id": DEVICE_ID}])
        ro = sess.get_provider_options()
        internal_keys = [k for k in ro if k != CPU_EP]
        check("get_provider_options() read-back (internal EP key)",
              isinstance(ro, dict) and bool(internal_keys)
              and isinstance(ro[internal_keys[0]], dict),
              str(ro)[:160])
    except Exception as e:  # noqa: BLE001
        check("get_provider_options() read-back (internal EP key)",
              False, repr(e)[:160])

    # characterization: reserved fields are rejected on the Python dict path
    # (upstream 1.12 FromProviderOptions rejects unknown keys); they are
    # C-struct-only contract fields (no-op in this build).
    try:
        opts = {"device_id": DEVICE_ID}
        opts.update(RESERVED_KEYS)
        sess = ort.InferenceSession(model, providers=[HPCC_EP],
                                    provider_options=[opts])
        sess.run(None, feeds)
        check("reserved fields on Python path: rejected (documented)",
              False, "unexpectedly accepted -- behavior changed, re-audit")
    except Exception:  # noqa: BLE001
        check("reserved fields on Python path: rejected (documented)", True,
              "FromProviderOptions rejects unknown keys; C-struct-only")


def _find_shared_lib():
    cand = os.environ.get("ORT_SHARED_LIB", "")
    if cand and os.path.exists(cand):
        return cand
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.abspath(os.path.join(here, "..", ".."))
    for p in (os.path.join(repo, "build", "Release", "libonnxruntime.so"),
              "/home/test/ort-port/build/Release/libonnxruntime.so"):
        if os.path.exists(p):
            return p
    return None


def leg_b_c_exports():
    lib = _find_shared_lib()
    if not lib:
        info("C export leg", "shared libonnxruntime.so not found "
             "(set ORT_SHARED_LIB); skipped")
        from common import skip
        skip("C API export check", "no shared libonnxruntime.so on this host")
        return

    info("shared lib", lib)
    # nm/readelf export check
    exported = set()
    for tool in (["nm", "-D", "--defined-only"],
                 ["readelf", "--dyn-syms", "-W"]):
        if not shutil.which(tool[0]):
            continue
        try:
            out = subprocess.run(tool + [lib], capture_output=True, text=True,
                                 timeout=120).stdout
        except Exception:  # noqa: BLE001
            continue
        for sym in ("OrtSessionOptionsAppendExecutionProvider_HPCC",
                    "OrtGetApiBase",
                    "OrtSessionOptionsAppendExecutionProvider_CUDA"):
            if sym in out:
                exported.add(sym)
    check("C API: OrtSessionOptionsAppendExecutionProvider_HPCC exported",
          "OrtSessionOptionsAppendExecutionProvider_HPCC" in exported)
    check("C API: OrtGetApiBase exported", "OrtGetApiBase" in exported)

    # ctypes dlsym resolution (runtime visibility)
    try:
        so = ctypes.CDLL(lib)
        fn = ctypes.cast(getattr(so, "OrtSessionOptionsAppendExecutionProvider_HPCC"),
                         ctypes.c_void_p)
        base = ctypes.cast(getattr(so, "OrtGetApiBase"), ctypes.c_void_p)
        check("ctypes: AppendExecutionProvider_HPCC resolves", fn.value is not None)
        check("ctypes: OrtGetApiBase resolves", base.value is not None)
    except Exception as e:  # noqa: BLE001
        check("ctypes: C API symbols resolve", False, repr(e)[:160])


def main():
    leg_a_python_options()
    leg_b_c_exports()
    finish("t03_provider_options")


if __name__ == "__main__":
    main()
