#!/usr/bin/env bash
# onnxruntime-mars dependency installer (offline-aware).
#
# Verifies build/run preconditions on the target machine and installs the
# validation Python dependencies from a local wheelhouse when available.
# The heavy build inputs (pybind11 source mirror, abseil zip, CUDA
# compat layer, ORT nvcc shim) are environment-provided and checked here.
#
# Usage:
#   bash mars/scripts/install_deps.sh
#   WHEELHOUSE=/path/to/wheels bash mars/scripts/install_deps.sh
set -eu

HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
WHEELHOUSE="${WHEELHOUSE:-$HOME/ort-wheels}"
VALIDATION_DEPS="numpy protobuf coloredlogs sympy flatbuffers onnx ml_dtypes"

echo "== onnxruntime-mars dependency check =="

# 1) SDK precondition
if [ -d "$HPCC_PATH" ]; then
    echo "OK:   SDK at $HPCC_PATH"
else
    echo "WARN: HPCC_PATH=$HPCC_PATH not found" >&2
fi

# 2) CUDA compat layer / shim preconditions (paths are env-provided)
[ -n "${CUDA_HOME:-}" ] && [ -d "$CUDA_HOME" ] \
    && echo "OK:   CUDA_HOME=$CUDA_HOME" \
    || echo "WARN: CUDA_HOME unset or missing (build needs the CUDA compat layer)" >&2
[ -n "${ORT_SHIM:-}" ] && [ -x "${ORT_SHIM}/bin/nvcc" ] \
    && echo "OK:   ORT shim nvcc present" \
    || echo "WARN: ORT_SHIM unset or nvcc missing (CMake CUDA detection needs the shim)" >&2
[ -n "${ORT_PYBIND11_LOCAL:-}" ] \
    && echo "OK:   ORT_PYBIND11_LOCAL set" \
    || echo "WARN: ORT_PYBIND11_LOCAL unset (offline pybind11 mirror required)" >&2
[ -n "${ORT_ABSEIL_LOCAL_ZIP:-}" ] \
    && echo "OK:   ORT_ABSEIL_LOCAL_ZIP set" \
    || echo "WARN: ORT_ABSEIL_LOCAL_ZIP unset (offline abseil zip required)" >&2

# 3) CPython version (wheel target cp310)
python3 - <<'EOF' || echo "WARN: python3 is not 3.10.x (wheel target cp310)" >&2
import sys
assert sys.version_info[:2] == (3, 10), sys.version
print(f"OK:   python {sys.version.split()[0]}")
EOF

# 4) validation deps (offline install from wheelhouse when possible)
missing=""
for m in $VALIDATION_DEPS; do
    python3 -c "import $m" 2>/dev/null || missing="$missing $m"
done
if [ -z "$missing" ]; then
    echo "OK:   validation deps present"
elif [ -d "$WHEELHOUSE" ]; then
    echo "INFO: installing validation deps from $WHEELHOUSE (offline):$missing"
    python3 -m pip install --no-index --find-links "$WHEELHOUSE" $missing
else
    echo "WARN: missing validation deps:$missing and no wheelhouse at $WHEELHOUSE" >&2
fi

echo "== done =="
