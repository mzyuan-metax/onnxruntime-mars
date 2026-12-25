#!/usr/bin/env bash
# ============================================================================
# onnxruntime-mars functional test runner (mars/tests, one key).
#
# Usage:
#   bash mars/tests/run_all.sh
#
# Environment (all optional):
#   ORT_TEST_PYTHON      python with the onnxruntime wheel installed
#                        (default: /home/test/venv-ort/bin/python, else python3)
#   ORT_TEST_DEVICE_ID   Mars GPU device id for the HPCC EP leg (default 1;
#                        GPU0 may host external services on shared machines)
#   ORT_TEST_LOCK        flock file serializing GPU test sessions
#                        (default /home/test/.gpu-test.lock)
#   ORT_TEST_LOCK_TIMEOUT  seconds to wait for the lock (default 1800)
#   ORT_SHARED_LIB       path to a shared libonnxruntime.so build (t03 C
#                        export leg; auto-discovered otherwise)
#   ORT_SRC / ORT_BUILD  ORT source include tree / build dir for the t06
#                        custom-op demo self-build
#   ORT_CUSTOM_OP_DEMO   prebuilt custom_op demo binary (t06 fallback)
#   HPCC_PATH            Mars HTHPCC SDK root (default /opt/hpcc)
#
# Exit codes:
#   0  all executed checks pass (SKIPs are reported but not failures)
#   1  at least one check FAILED
#   2  usage / internal error (self-check, missing python or onnxruntime)
#   3  environment insufficient (target GPU busy, lock timeout) -- suites
#      were not executed; not a functional failure
#
# Reports land in /tmp (ort-mars-functional-*.log / *.summary). The runner
# is the reproducibility gate for the test conclusions in AGENTS.md §6.
# ============================================================================
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"

# --- repo self-check (relative paths must match the repo layout) ----------
if [ ! -f "$REPO/VERSION_NUMBER" ] || [ ! -d "$REPO/onnxruntime" ]; then
  echo "ERROR: repo self-check failed at $REPO (VERSION_NUMBER/onnxruntime missing)" >&2
  exit 2
fi
echo "repo root: $REPO"

# --- environment (must precede the import probe: the wheel resolves the
# --- HPCC runtime libs via LD_LIBRARY_PATH) ----------------------------------
export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib"
export ORT_TEST_DEVICE_ID="${ORT_TEST_DEVICE_ID:-1}"
export ORT_HPCC_DEVICE_ID="$ORT_TEST_DEVICE_ID"   # t06 C++ demo device contract
LOCK="${ORT_TEST_LOCK:-/home/test/.gpu-test.lock}"
LOCK_TIMEOUT="${ORT_TEST_LOCK_TIMEOUT:-1800}"

# --- python resolution ------------------------------------------------------
PY="${ORT_TEST_PYTHON:-}"
if [ -z "$PY" ]; then
  if [ -x /home/test/venv-ort/bin/python ]; then
    PY=/home/test/venv-ort/bin/python
  else
    PY="$(command -v python3 || true)"
  fi
fi
if [ -z "$PY" ] || [ ! -x "$PY" ]; then
  echo "ERROR: no usable python (set ORT_TEST_PYTHON)" >&2
  exit 2
fi
# Run from a neutral CWD: `python -c` prepends CWD to sys.path, and a source
# tree checkout would shadow the installed onnxruntime wheel.
cd "$HERE"
if ! "$PY" -c 'import onnxruntime' >/dev/null 2>&1; then
  echo "ERROR: onnxruntime not importable with $PY (install the wheel first;" >&2
  echo "       check LD_LIBRARY_PATH / HPCC runtime libs)" >&2
  exit 2
fi
echo "python: $PY ($("$PY" -V 2>&1))"

REPORT="/tmp/ort-mars-functional-$(date +%Y%m%d-%H%M%S)-$$.log"
SUMMARY="/tmp/ort-mars-functional-$(date +%Y%m%d-%H%M%S)-$$.summary"
echo "report: $REPORT"

# --- GPU busy gate (queue discipline: refuse a busy target card) ------------
gpu_busy() {  # $1 = device id; prints blocking process lines
  command -v ht-smi >/dev/null 2>&1 || return 1
  ht-smi 2>/dev/null | awk -v d="$1" '
    /Process:/ { inp=1; next }
    inp && $1 ~ /^[0-9]+$/ && $1 == d { print }
  '
}
if command -v ht-smi >/dev/null 2>&1; then
  busy_lines="$(gpu_busy "$ORT_TEST_DEVICE_ID" || true)"
  if [ -n "$busy_lines" ]; then
    echo "ERROR: GPU $ORT_TEST_DEVICE_ID is busy (external load); refusing to run:" >&2
    echo "$busy_lines" >&2
    exit 3
  fi
  echo "gpu $ORT_TEST_DEVICE_ID: idle (pre-check)"
else
  echo "WARN: ht-smi not available; skipping GPU busy pre-check" >&2
fi

# --- GPU lock (serialize with other test sessions) ---------------------------
if command -v flock >/dev/null 2>&1 && [ -w "$(dirname "$LOCK")" ]; then
  exec 9>"$LOCK"
  if ! flock -w "$LOCK_TIMEOUT" 9; then
    echo "ERROR: could not acquire GPU lock $LOCK within ${LOCK_TIMEOUT}s" >&2
    exit 3
  fi
  echo "gpu lock: acquired $LOCK"
else
  echo "WARN: flock/lock file unavailable; running without GPU lock" >&2
fi

# --- suites ------------------------------------------------------------------
SUITES=(t01_env_probe t02_ep_contract t03_provider_options t04_e2e_parity
        t05_core_api t06_custom_op)

: > "$REPORT"
overall_rc=0
declare -A SUITE_RC
for suite in "${SUITES[@]}"; do
  echo "" >>"$REPORT"
  echo "===== $suite =====" >>"$REPORT"
  "$PY" "$HERE/$suite.py" >>"$REPORT" 2>&1
  rc=$?
  SUITE_RC[$suite]=$rc
  if [ $rc -ne 0 ]; then
    overall_rc=1
    echo "-- $suite exited rc=$rc" >>"$REPORT"
  fi
done

# --- aggregate ---------------------------------------------------------------
# Suites that crashed before printing SUMLINE count as failed.
{
  echo ""
  for suite in "${SUITES[@]}"; do
    if ! grep -q "^SUMLINE $suite " "$REPORT"; then
      echo "SUMLINE $suite pass=0 fail=1 skip=0 (crashed before summary)" >>"$REPORT"
    fi
  done
} 
sumlines="$(grep '^SUMLINE' "$REPORT")"
total_pass=$(printf '%s\n' "$sumlines" | awk -F'pass=' '{split($2,a," "); s+=a[1]} END {print s+0}')
total_fail=$(printf '%s\n' "$sumlines" | awk -F'fail=' '{split($2,a," "); s+=a[1]} END {print s+0}')
total_skip=$(printf '%s\n' "$sumlines" | awk -F'skip=' '{split($2,a," "); s+=a[1]} END {print s+0}')

{
  echo "onnxruntime-mars functional test summary"
  echo "date: $(date -Is)"
  echo "host: $(hostname)"
  echo "python: $PY"
  echo "device_id: $ORT_TEST_DEVICE_ID"
  echo "report: $REPORT"
  printf '%s\n' "$sumlines"
  echo "TOTAL pass=$total_pass fail=$total_fail skip=$total_skip"
  if [ "$total_fail" -eq 0 ] && [ "$overall_rc" -eq 0 ]; then
    echo "VERDICT: ALL PASS"
  else
    echo "VERDICT: FAILURES PRESENT"
  fi
} > "$SUMMARY"
cat "$SUMMARY"
cat "$SUMMARY" >> "$REPORT"

# --- GPU release re-check (closure discipline) --------------------------------
if command -v ht-smi >/dev/null 2>&1; then
  leftover="$(gpu_busy "$ORT_TEST_DEVICE_ID" || true)"
  if [ -n "$leftover" ]; then
    echo "WARN: processes still on GPU $ORT_TEST_DEVICE_ID after the run:" | tee -a "$REPORT"
    echo "$leftover" | tee -a "$REPORT"
  else
    echo "gpu $ORT_TEST_DEVICE_ID: no leftover processes (post-check)" | tee -a "$REPORT"
  fi
fi

if [ "$total_fail" -ne 0 ] || [ "$overall_rc" -ne 0 ]; then
  exit 1
fi
exit 0
