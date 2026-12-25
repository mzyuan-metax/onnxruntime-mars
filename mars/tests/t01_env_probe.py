#!/usr/bin/env python3
"""T01 environment probe: Python/ORT runtime facts before any EP testing.

Checks: python version floor, onnxruntime import + version line, provider
list sanity (HPCC + CPU entries), numpy/onnx availability, CPU EP session
smoke. Exits 0 when all pass.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (HPCC_EP, CPU_EP, check, finish, info, make_session,  # noqa: E402
                    gen_add, tmpfile)


def main():
    import numpy as np
    import onnxruntime as ort

    info("python", sys.version.split()[0])
    check("python >= 3.8", sys.version_info >= (3, 8), sys.version.split()[0])
    info("onnxruntime", f"{ort.__version__} @ {os.path.dirname(ort.__file__)}")
    check("ort version line is 1.12.x", ort.__version__.startswith("1.12."),
          ort.__version__)
    try:
        import importlib.metadata as md
        ver = md.version("onnxruntime-gpu")
        info("dist version", ver)
        check("mars local version segment present",
              "onnxruntime1.12.0.hpcc3.10.2.6" in ver or "+" in ver, ver)
    except Exception as e:  # noqa: BLE001
        info("dist version", f"unavailable ({e!r})")

    avail = ort.get_available_providers()
    info("available providers", str(avail))
    check("HPCCExecutionProvider available", HPCC_EP in avail)
    check("CPUExecutionProvider available", CPU_EP in avail)

    check("numpy importable", True, np.__version__)
    try:
        import onnx
        info("onnx", onnx.__version__)
        check("onnx package available (model generation)", True)
    except ImportError as e:
        check("onnx package available (model generation)", False, repr(e))
        info("hint", "model-generating suites (t04/t06) cannot run without it")

    # CPU EP smoke (no GPU needed)
    model = gen_add()
    sess = make_session(model, ep=CPU_EP)
    out = sess.run(None, {"A": np.ones((1, 4), np.float32),
                          "B": np.full((1, 4), 2.0, np.float32)})[0]
    check("CPU EP smoke session+run", out.shape == (1, 4) and bool(np.isfinite(out).all()),
          f"shape={out.shape}")

    finish("t01_env_probe")


if __name__ == "__main__":
    main()
