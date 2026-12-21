#!/usr/bin/env python3
"""HPCC EP contract smoke test (manual contract surface):
  1. get_available_providers lists HPCCExecutionProvider
  2. test_add: CPU EP vs HPCC EP numeric agreement
  3. provider options surface: device_id / gpu_mem_limit / arena_extend_strategy
  4. IOBinding (CPU tensors) round-trip
  5. dynamic batch (N=1/4/8)
  6. multi-threaded concurrent sessions
  7. stderr zero-HCR gate (subprocess re-run with stderr capture)
Exit code 0 = all pass.
"""
import os
import subprocess
import sys

import numpy as np
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "test_add.onnx")
DYN_MODEL = os.path.join(HERE, "test_add_dyn.onnx")

FAILURES = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f" -- {detail}" if detail else ""))
    if not cond:
        FAILURES.append(name)


def load_data():
    d = np.load(os.path.join(HERE, "test_add_data.npz"))
    return {"add_in_1": d["add_in_1"], "add_in_2": d["add_in_2"]}


def test_available_providers():
    avail = ort.get_available_providers()
    check("available_providers contains HPCCExecutionProvider",
          "HPCCExecutionProvider" in avail, str(avail))
    check("available_providers contains CPUExecutionProvider",
          "CPUExecutionProvider" in avail)


def test_basic_numeric():
    feeds = load_data()
    sess_cpu = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
    out_cpu = sess_cpu.run(["add_out"], feeds)[0]

    sess_hpcc = ort.InferenceSession(
        MODEL, providers=["HPCCExecutionProvider"],
        provider_options=[{"device_id": 0}])
    out_hpcc = sess_hpcc.run(["add_out"], feeds)[0]

    max_diff = float(np.max(np.abs(out_cpu - out_hpcc)))
    check("test_add CPU vs HPCC numeric agreement", max_diff < 1e-5,
          f"max_abs_diff={max_diff:.3e}")
    check("test_add output shape", out_hpcc.shape == (1, 4), str(out_hpcc.shape))


def test_provider_options():
    feeds = load_data()
    # NOTE: ORT 1.12 provider-option parsing maps enum *names* (NameToEnum),
    # not integers, on the string-options path.
    for opts in (
        {"device_id": 0, "gpu_mem_limit": 2 * 1024 * 1024 * 1024, "arena_extend_strategy": "kNextPowerOfTwo"},
        {"device_id": 0, "gpu_mem_limit": 2 * 1024 * 1024 * 1024, "arena_extend_strategy": "kSameAsRequested"},
    ):
        try:
            sess = ort.InferenceSession(MODEL, providers=["HPCCExecutionProvider"],
                                        provider_options=[opts])
            out = sess.run(["add_out"], feeds)[0]
            ok = out.shape == (1, 4) and np.isfinite(out).all()
            check(f"provider_options {opts}", ok)
        except Exception as e:  # noqa: BLE001
            check(f"provider_options {opts}", False, repr(e))


def test_iobinding():
    feeds = load_data()
    sess = ort.InferenceSession(MODEL, providers=["HPCCExecutionProvider"],
                                provider_options=[{"device_id": 0}])
    io = sess.io_binding()
    io.bind_cpu_input("add_in_1", feeds["add_in_1"])
    io.bind_cpu_input("add_in_2", feeds["add_in_2"])
    io.bind_output("add_out")
    sess.run_with_iobinding(io)
    out = io.copy_outputs_to_cpu()[0]
    expect = feeds["add_in_1"] + feeds["add_in_2"]
    max_diff = float(np.max(np.abs(out - expect)))
    check("IOBinding round-trip", max_diff < 1e-5, f"max_abs_diff={max_diff:.3e}")


def test_dynamic_batch():
    sess = ort.InferenceSession(DYN_MODEL, providers=["HPCCExecutionProvider"],
                                provider_options=[{"device_id": 0}])
    sess_cpu = ort.InferenceSession(DYN_MODEL, providers=["CPUExecutionProvider"])
    all_ok = True
    detail = ""
    for n in (1, 4, 8):
        a = np.random.randn(n, 8).astype(np.float32)
        b = np.random.randn(n, 8).astype(np.float32)
        o_hpcc = sess.run(None, {"A": a, "B": b})[0]
        o_cpu = sess_cpu.run(None, {"A": a, "B": b})[0]
        if o_hpcc.shape != (n, 8) or np.max(np.abs(o_hpcc - o_cpu)) > 1e-5:
            all_ok = False
            detail = f"n={n} mismatch"
            break
    check("dynamic batch N=1/4/8 CPU vs HPCC", all_ok, detail)


def test_multi_thread():
    import threading
    feeds = load_data()
    errors = []

    def worker():
        try:
            sess = ort.InferenceSession(MODEL, providers=["HPCCExecutionProvider"],
                                        provider_options=[{"device_id": 0}])
            for _ in range(5):
                out = sess.run(["add_out"], feeds)[0]
                assert out.shape == (1, 4)
        except Exception as e:  # noqa: BLE001
            errors.append(repr(e))

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    check("multi-thread concurrent sessions (4x5 runs)", not errors, ";".join(errors[:2]))


def test_stderr_gate():
    """Re-run basic inference in a subprocess; stderr must contain no runtime errors."""
    code = (
        "import numpy as np, onnxruntime as ort;"
        f"d=np.load({os.path.join(HERE, 'test_add_data.npz')!r});"
        f"s=ort.InferenceSession({MODEL!r},providers=['HPCCExecutionProvider'],provider_options=[{{'device_id':0}}]);"
        "s.run(None,{'add_in_1':d['add_in_1'],'add_in_2':d['add_in_2']});"
        "print('SUBPROC_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code],
                          capture_output=True, text=True, timeout=300)
    ok_run = "SUBPROC_OK" in proc.stdout
    stderr = proc.stderr
    bad_lines = [ln for ln in stderr.splitlines()
                 if ("error" in ln.lower() or "HCR" in ln) and "warning" not in ln.lower()]
    check("subprocess inference OK", ok_run, proc.stdout.strip()[:80])
    check("stderr zero runtime-error lines", not bad_lines, ";".join(bad_lines[:3]))
    if stderr.strip():
        print("  --- stderr (first 5 lines) ---")
        for ln in stderr.splitlines()[:5]:
            print("  |", ln[:160])


if __name__ == "__main__":
    print(f"onnxruntime {ort.__version__} from {os.path.dirname(ort.__file__)}")
    test_available_providers()
    test_basic_numeric()
    test_provider_options()
    test_iobinding()
    test_dynamic_batch()
    test_multi_thread()
    test_stderr_gate()
    print()
    if FAILURES:
        print(f"RESULT: {len(FAILURES)} FAILURES: {FAILURES}")
        sys.exit(1)
    print("RESULT: ALL PASS")