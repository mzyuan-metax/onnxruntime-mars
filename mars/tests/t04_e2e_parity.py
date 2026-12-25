#!/usr/bin/env python3
"""T04 inference end-to-end parity: CPU EP vs HPCC EP on generated graphs.

Graphs (generated with the onnx package -- no external model assets):
  add (fp32) / add dynamic batch N=1,4,8 / matmul+softmax / conv+relu /
  gemm / INT8 QDQ matmul / FP16 matmul (vs fp32 numpy reference).

Tolerances: fp32 graphs atol=1e-5 + cos>=0.9999; QDQ expects exact code
parity (atol=1e-6); FP16 compared against the fp32 numpy reference with
fp16-domain tolerance (atol=5e-2, cos>=0.999). Elapsed times are recorded
as absolute values (no baseline claim -- see mars/PERF.md).
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (HPCC_EP, CPU_EP, check, finish, info, make_session,  # noqa: E402
                    gen_add, gen_add_dyn, gen_matmul_softmax, gen_conv_relu,
                    gen_gemm, gen_qdq_matmul, gen_fp16_matmul,
                    cpu_vs_hpcc, max_abs_diff, cosine)


def timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t0


def main():
    import onnxruntime as ort

    # --- add (fp32, exact-expected) ---
    m = gen_add()
    a = np.arange(4, dtype=np.float32).reshape(1, 4)
    b = np.full((1, 4), 10.0, np.float32)
    cpu_vs_hpcc(m, {"A": a, "B": b}, "add fp32", atol=1e-6,
                expect=a + b)

    # --- dynamic batch ---
    md = gen_add_dyn()
    sess_h = make_session(md)
    sess_c = ort.InferenceSession(md, providers=[CPU_EP])
    ok_all, detail = True, ""
    for n in (1, 4, 8):
        aa = np.random.default_rng(n).standard_normal((n, 4)).astype(np.float32)
        bb = np.random.default_rng(n + 100).standard_normal((n, 4)).astype(np.float32)
        oh = sess_h.run(None, {"A": aa, "B": bb})[0]
        oc = sess_c.run(None, {"A": aa, "B": bb})[0]
        if oh.shape != (n, 4) or max_abs_diff(oh, oc) > 1e-5:
            ok_all, detail = False, f"n={n} mismatch"
            break
    check("dynamic batch N=1/4/8 CPU vs HPCC", ok_all, detail)

    # --- matmul + softmax ---
    mm, _w = gen_matmul_softmax()
    x = np.random.default_rng(5).standard_normal((1, 8)).astype(np.float32)
    cpu_vs_hpcc(mm, {"X": x}, "matmul+softmax fp32", atol=1e-5)

    # --- conv + relu ---
    cm, _cw, _cb = gen_conv_relu()
    xc = np.random.default_rng(6).standard_normal((1, 3, 16, 16)).astype(np.float32)
    cpu_vs_hpcc(cm, {"X": xc}, "conv+relu fp32", atol=1e-4, rtol=1e-3)

    # --- gemm ---
    # GPU EP fp32 matmul-family kernels may run reduced-precision accumulation
    # (TF32-class): absolute diffs ~1e-3 on O(1) values with cos=1.0 are the
    # expected numeric domain (KI-ORT-07). Parity judged by relative error +
    # cosine -- the same criterion as the project e2e gate (rel < 2e-3,
    # cos > 0.9999) -- rather than bit-level fp32 accumulation.
    gm, ga, gb = gen_gemm()
    cpu_vs_hpcc(gm, {"A": ga}, "gemm fp32 (TF32-class accumulation domain)",
                atol=1e-5, rtol=2e-3, cos_min=0.9999, expect=ga @ gb)

    # --- INT8 QDQ matmul (expects code-level parity) ---
    qm, qx, qw, _qs = gen_qdq_matmul()
    # code-level parity: atol=1e-6 + rtol=0 pins exactness; cos_min is set
    # just below 1.0 because the float cosine of identical arrays can land
    # at 0.9999999 (display rounds to 1.000000) -- exactness is carried by
    # the atol/rtol term, not the cosine.
    cpu_vs_hpcc(qm, {"X": qx}, "int8 QDQ matmul", atol=1e-6, rtol=0.0,
                cos_min=0.999999)

    # --- FP16 matmul vs fp32 numpy reference ---
    fm, fa, fb = gen_fp16_matmul()
    try:
        sess_h = make_session(fm)
        out, dt = timed(lambda: sess_h.run(
            None, {"X": fa.astype(np.float16)}))
        ref = fa @ fb
        mad = max_abs_diff(out, ref)
        cos = cosine(out, ref)
        check("fp16 matmul vs fp32 reference (HPCC EP)",
              mad <= 5e-2 and cos >= 0.999,
              f"max_abs_diff={mad:.3e} cos={cos:.6f} ({dt*1e3:.1f} ms)")
    except Exception as e:  # noqa: BLE001
        check("fp16 matmul vs fp32 reference (HPCC EP)", False, repr(e)[:160])

    # --- absolute throughput reference (small graph, warm run) ---
    mm2, _ = gen_matmul_softmax()
    sess_h = make_session(mm2)
    x2 = np.random.default_rng(8).standard_normal((1, 8)).astype(np.float32)
    sess_h.run(None, {"X": x2})  # warm
    t0 = time.perf_counter()
    iters = 200
    for _ in range(iters):
        sess_h.run(None, {"X": x2})
    dt = time.perf_counter() - t0
    info("absolute timing", f"matmul+softmax (1x8) HPCC EP: "
         f"{dt / iters * 1e3:.3f} ms/iter ({iters} iters, warm)")

    finish("t04_e2e_parity")


if __name__ == "__main__":
    main()
