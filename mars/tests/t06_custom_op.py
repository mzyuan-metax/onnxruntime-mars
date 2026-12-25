#!/usr/bin/env python3
"""T06 custom.op path: the "custom.op" domain via the C++ demo.

The custom operator mechanism requires C++ registration (OrtCustomOpDomain);
the repo ships the sample at samples/hpcc_ep/custom_op/ (kernel on the CPU
EP; the demo additionally creates an HPCC EP session for a standard model
through OrtHPCCProviderOptions + AppendExecutionProvider_HPCC -- the C/C++
contract surface).

Resolution order for the demo binary:
  1. build from the repo sample source (samples/hpcc_ep/custom_op) when
     g++/make + an ORT source include tree + a shared libonnxruntime build
     are available (ORT_SRC / ORT_BUILD env overrides; the demo source used
     is the repo copy so the env-device contract is current);
  2. a prebuilt binary via ORT_CUSTOM_OP_DEMO (or the real-machine build
     tree sample dir) -- prebuilt binaries predate the ORT_HPCC_DEVICE_ID
     contract, so only part 1 (custom.op on CPU) runs against them;
  3. otherwise SKIP with the reason recorded (honest gap, no fake pass).

Part 2 (HPCC EP session through the C++ API) runs only on a self-built demo
(device id from ORT_TEST_DEVICE_ID -- GPU0 is left untouched).
"""
import os
import shutil
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (DEVICE_ID, check, finish, info, skip, gen_add, tmpfile)  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
SAMPLE_DIR = os.path.join(REPO, "samples", "hpcc_ep", "custom_op")

# Real-machine fallbacks (environment facts documented in mars/ENV.md).
FALLBACK_ORT_SRC = "/home/test/ort-port/src"
FALLBACK_SAMPLE_DIR = "/home/test/ort-port/samples/hpcc_ep/custom_op"


def gen_custom_model():
    """Same graph as samples/hpcc_ep/custom_op/gen_custom_op_model.py."""
    import onnx
    from onnx import TensorProto, helper

    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 8])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 8])
    node = helper.make_node("CustomAddScalar", ["X"], ["Y"],
                            domain="custom.op", scalar=1.0)
    graph = helper.make_graph([node], "custom_add_scalar", [x], [y])
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("custom.op", 1),
                       helper.make_opsetid("", 13)])
    model.ir_version = 8
    path = tmpfile("model_custom_addscalar.onnx")
    onnx.save(model, path)
    return path, np.arange(8, dtype=np.float32) + 1.0


def resolve_build_inputs():
    ort_src = os.environ.get("ORT_SRC", "")
    if not ort_src or not os.path.isdir(os.path.join(ort_src, "include")):
        if os.path.isdir(os.path.join(REPO, "include")):
            ort_src = REPO
        elif os.path.isdir(os.path.join(FALLBACK_ORT_SRC, "include")):
            ort_src = FALLBACK_ORT_SRC
    ort_build = os.environ.get("ORT_BUILD", "")
    if not ort_build:
        for cand in (os.path.join(ort_src, "..", "build", "Release") if ort_src else "",
                     os.path.join(REPO, "build", "Release")):
            if cand and os.path.exists(os.path.join(cand, "libonnxruntime.so")):
                ort_build = os.path.abspath(cand)
                break
    return ort_src, ort_build


def try_build(sample_src):
    if not (shutil.which("g++") and shutil.which("make")):
        return None, "g++/make not available"
    ort_src, ort_build = resolve_build_inputs()
    if not ort_src or not os.path.isdir(os.path.join(ort_src, "include")):
        return None, "no ORT source include tree (set ORT_SRC)"
    if not ort_build or not os.path.exists(os.path.join(ort_build, "libonnxruntime.so")):
        return None, "no shared libonnxruntime build (set ORT_BUILD)"
    out_bin = tmpfile("custom_op_demo")
    cmd = ["make", "-C", sample_src, f"ORT_SRC={ort_src}",
           f"ORT_BUILD={ort_build}", f"custom_op_demo"]
    # build into a copy so the repo sample dir stays clean
    build_dir = tmpfile("custom_op_build")
    os.makedirs(build_dir, exist_ok=True)
    for f in ("custom_op_demo.cc", "Makefile"):
        shutil.copy(os.path.join(sample_src, f), build_dir)
    cmd = ["make", "-C", build_dir, f"ORT_SRC={ort_src}",
           f"ORT_BUILD={ort_build}"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    except Exception as e:  # noqa: BLE001
        return None, f"build error: {e!r}"
    if proc.returncode != 0 or not os.path.exists(os.path.join(build_dir, "custom_op_demo")):
        return None, f"build failed rc={proc.returncode}: {proc.stderr.strip()[-200:]}"
    return os.path.join(build_dir, "custom_op_demo"), "built from repo sample source"


def find_prebuilt():
    p = os.environ.get("ORT_CUSTOM_OP_DEMO", "")
    if p and os.access(p, os.X_OK):
        return p, "ORT_CUSTOM_OP_DEMO"
    if os.access(os.path.join(FALLBACK_SAMPLE_DIR, "custom_op_demo"), os.X_OK):
        return os.path.join(FALLBACK_SAMPLE_DIR, "custom_op_demo"), "prebuilt (real-machine tree)"
    return None, "no prebuilt binary"


def run_demo(binary, model_path, std_model=None):
    env = dict(os.environ)
    env["ORT_HPCC_DEVICE_ID"] = str(DEVICE_ID)
    args = [binary, model_path] + ([std_model] if std_model else [])
    proc = subprocess.run(args, capture_output=True, text=True, timeout=300, env=env)
    return proc


def main():
    try:
        import onnx  # noqa: F401
    except ImportError:
        skip("custom.op demo", "onnx package unavailable (model generation)")
        finish("t06_custom_op")
        return

    model_path, expect = gen_custom_model()

    # 1. self-build preferred (current source incl. ORT_HPCC_DEVICE_ID)
    binary = origin = None

    def _complete(d):
        return (os.path.exists(os.path.join(d, "custom_op_demo.cc"))
                and os.path.exists(os.path.join(d, "Makefile")))

    sample_src = None
    for d in (SAMPLE_DIR, FALLBACK_SAMPLE_DIR):
        if _complete(d):
            sample_src = d
            break
    if sample_src:
        built, why = try_build(sample_src)
        if built:
            binary, origin = built, why
        else:
            info("self-build", f"unavailable: {why}")

    # 2. prebuilt fallback
    if not binary:
        pb, pb_origin = find_prebuilt()
        if pb:
            binary, origin = pb, pb_origin

    if not binary:
        skip("custom.op demo", "no buildable source and no prebuilt binary "
             "(set ORT_SRC/ORT_BUILD or ORT_CUSTOM_OP_DEMO)")
        finish("t06_custom_op")
        return

    info("demo binary", f"{binary} ({origin})")
    is_self_built = origin.startswith("built")

    # part 1: custom.op domain on the CPU EP
    proc = run_demo(binary, model_path)
    out_ok = proc.returncode == 0 and "CUSTOM OP DEMO: ALL PASS" in proc.stdout
    vals_ok = False
    for ln in proc.stdout.splitlines():
        if "out[0]=" in ln and "out[7]=" in ln:
            try:
                v0 = float(ln.split("out[0]=")[1].split()[0])
                v7 = float(ln.split("out[7]=")[1].split()[0])
                vals_ok = abs(v0 - expect[0]) < 1e-6 and abs(v7 - expect[7]) < 1e-6
            except (ValueError, IndexError):
                vals_ok = False
    check("custom.op domain: demo runs + numerics", out_ok and vals_ok,
          f"rc={proc.returncode} stdout={proc.stdout.strip()[:120]}")
    bad = [ln for ln in proc.stderr.splitlines()
           if "error" in ln.lower() and "warning" not in ln.lower()]
    check("custom.op demo: stderr clean", not bad, ";".join(bad[:2])[:160])

    # part 2: C++ contract surface (OrtHPCCProviderOptions +
    # AppendExecutionProvider_HPCC session) -- self-built demo only, since
    # prebuilt binaries hard-code device 0 (GPU0 may host external services).
    std_model = gen_add("t_custom_std_add.onnx")
    if is_self_built:
        proc2 = run_demo(binary, model_path, std_model=std_model)
        ok2 = proc2.returncode == 0 and "HPCC EP session created" in proc2.stdout
        check("C++ AppendExecutionProvider_HPCC session (OrtHPCCProviderOptions)",
              ok2, f"rc={proc2.returncode} stdout={proc2.stdout.strip()[-160:]}")
    else:
        skip("C++ AppendExecutionProvider_HPCC session",
             "prebuilt demo predates ORT_HPCC_DEVICE_ID contract; "
             "self-build required to avoid GPU0")

    finish("t06_custom_op")


if __name__ == "__main__":
    main()
