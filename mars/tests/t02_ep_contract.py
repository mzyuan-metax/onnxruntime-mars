#!/usr/bin/env python3
"""T02 EP contract surface: provider listing, HPCC EP session creation,
EP name resolution / enumeration path, negative control, subprocess stderr
gate.

Contract facts under test (see mars/docs/PORT-DIFF.md):
  - get_available_providers() lists HPCCExecutionProvider (USE_CUDA-gated
    entry in get_execution_providers.cc);
  - Python providers=['HPCCExecutionProvider'] dispatches through
    onnxruntime_pybind_state.cc to the CUDA-compatible EP factory;
  - session.get_providers() reports the internal provider name
    (CUDAExecutionProvider) plus CPU fallback -- documented behavior;
  - unknown provider names fail (name-resolution negative control).
"""
import os
import re
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (HPCC_EP, CPU_EP, DEVICE_ID, check, finish, info,  # noqa: E402
                    gen_add, make_session, tmpfile)


def main():
    import onnxruntime as ort

    model = gen_add()
    feeds = {"A": np.arange(4, dtype=np.float32).reshape(1, 4),
             "B": np.full((1, 4), 10.0, np.float32)}

    # 1. provider listing / enumeration
    avail = ort.get_available_providers()
    check("get_available_providers contains HPCCExecutionProvider",
          HPCC_EP in avail, str(avail))
    check("get_available_providers contains CPUExecutionProvider",
          CPU_EP in avail, str(avail))
    check("provider list has no duplicates", len(avail) == len(set(avail)))
    all_p = ort.get_all_providers()
    check("get_all_providers contains HPCCExecutionProvider",
          HPCC_EP in all_p, str(all_p))

    # 2. HPCC EP session creation + inference (GPU leg)
    try:
        sess = make_session(model)
        out = sess.run(None, feeds)[0]
        expect = feeds["A"] + feeds["B"]
        mad = float(np.max(np.abs(out - expect)))
        check("HPCC EP session creation + run (test add)",
              out.shape == (1, 4) and mad == 0.0,
              f"device_id={DEVICE_ID} max_abs_diff={mad:.3e}")
    except Exception as e:  # noqa: BLE001
        check("HPCC EP session creation + run (test add)", False, repr(e)[:200])
        info("gpu leg", "HPCC EP unavailable -- remaining GPU checks will fail")

    # 3. EP name resolution / enumeration path: get_providers() reports the
    #    internal provider type + CPU fallback (documented contract).
    try:
        sess = make_session(model)
        internal = sess.get_providers()
        check("get_providers() reports internal EP name + CPU fallback",
              CPU_EP in internal and any(p != CPU_EP for p in internal),
              str(internal))
        info("internal provider name", str(internal))
    except Exception as e:  # noqa: BLE001
        check("get_providers() reports internal EP name + CPU fallback",
              False, repr(e)[:160])

    # 3b. explicit CPU-only session still works alongside
    sess_cpu = ort.InferenceSession(model, providers=[CPU_EP])
    out_cpu = sess_cpu.run(None, feeds)[0]
    check("CPU-only session unaffected", out_cpu.shape == (1, 4))

    # 4. negative control: unknown EP name must fail name resolution
    try:
        ort.InferenceSession(model, providers=["NoSuchExecutionProvider"])
        check("unknown EP name rejected", False, "no exception raised")
    except Exception as e:  # noqa: BLE001
        check("unknown EP name rejected", True, type(e).__name__)

    # 4b. GPU builds require explicit providers (ORT >= 1.9 semantics):
    # omitting the argument must raise; explicit CPU selection must work.
    try:
        ort.InferenceSession(model)
        check("omitting providers raises on GPU build", False,
              "no exception raised")
    except ValueError as e:
        check("omitting providers raises on GPU build", True,
              str(e)[:100])
    sess_def = ort.InferenceSession(model, providers=[CPU_EP])
    check("explicit CPU providers session works", CPU_EP in sess_def.get_providers(),
          str(sess_def.get_providers()))

    # 5. subprocess stderr gate: fresh-process inference must not emit
    #    runtime error lines on stderr.
    code = (
        "import numpy as np, onnxruntime as ort;"
        f"s=ort.InferenceSession({model!r},providers=['{HPCC_EP}'],"
        f"provider_options=[{{'device_id':{DEVICE_ID}}}]);"
        "s.run(None,{'A':np.ones((1,4),np.float32),'B':np.ones((1,4),np.float32)});"
        "print('SUBPROC_OK')"
    )
    try:
        proc = subprocess.run([sys.executable, "-c", code],
                              capture_output=True, text=True, timeout=300)
        ok_run = "SUBPROC_OK" in proc.stdout
        bad = [ln for ln in proc.stderr.splitlines()
               if re.search(r"error|HCR", ln, re.I) and "warning" not in ln.lower()]
        check("subprocess inference OK", ok_run, proc.stdout.strip()[:80])
        check("subprocess stderr zero runtime-error lines", not bad,
              ";".join(bad[:3])[:160])
    except subprocess.TimeoutExpired:
        check("subprocess inference OK", False, "timeout")

    finish("t02_ep_contract")


if __name__ == "__main__":
    main()
