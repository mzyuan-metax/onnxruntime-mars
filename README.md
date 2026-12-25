[中文版](README_CN.md)

# onnxruntime-mars

## 1. Overview

ONNX Runtime is a performance-focused scoring engine for ONNX models, providing
a cross-platform inference runtime with a pluggable execution provider (EP)
architecture. This repository is its **Mars HTHPCC (hpcc) source port**: the
core runtime and CPU execution provider build natively, and the GPU execution
surface (the CUDA-compatible execution provider) is compiled through the
cu-bridge chain (nvcc→cucc→htcc) onto Mars GPU hardware. On top of the upstream
tree, the port adds an **HPCC contract surface** — a first-class
`HPCCExecutionProvider` name, `OrtHPCCProviderOptions`, and
`AppendExecutionProvider_HPCC` C/C++ APIs — while the HPCC EP reuses the
upstream CUDA EP implementation with zero internal changes. Third-party build
dependencies are localized for offline builds (pybind11, abseil-cpp).

> Upstream source: [microsoft/onnxruntime](https://github.com/microsoft/onnxruntime) (MIT license).
> Upstream README backup: [mars/README.orig.md](mars/README.orig.md).

### Versions

| Upstream version | Branch | Status | Highlights |
|---|---|---|---|
| v1.12.0 | `main` + `1.12.0` (tree-equivalent) | Ported & verified | HPCC EP contract surface; cu-bridge CUDA EP build; offline dependency localization; custom.op sample |

## 2. Features

**Supported**:
- `HPCCExecutionProvider` as a first-class EP name (Python `providers=[...]`,
  C API `OrtSessionOptionsAppendExecutionProvider_HPCC`, C++ wrapper);
  internally reuses the CUDA-compatible EP (session reports the internal EP
  name plus CPU fallback — documented contract);
- Provider options: `device_id` / `gpu_mem_limit` / `arena_extend_strategy` /
  `do_copy_in_default_stream` / `cudnn_conv_algo_search` (enum-name path,
  numeric superset-compatible); `get_provider_options()` read-back;
- `custom.op` domain registration (C++ sample: CustomAddScalar);
- INT8 quantized inference surface (QDQ / QLinearConv), FP16 ops;
- Offline build: pybind11/abseil localization, ORT-specific nvcc shim with
  CUDA→hc link redirection.

**Not supported** (honest boundaries, see AGENTS.md §7):
- Vendor graph-compilation fused options (`hpcc_graph_opt_shape` etc., 11
  fields): accepted for ABI/contract compatibility only (no-op) — the vendor
  graph compiler is out of port scope;
- BF16 end-to-end via the Python path (ORT 1.12 binding limitation; the C API
  enum exists — pending deep-dive);
- INT4/FP8/FP4 execution surface (outside this stack's hardware/ONNX op
  scope); NCCL multi-GPU collectives, CUDA Graph capture, device-memory
  IOBinding, ORT training: unverified paths.

## 3. Functionality

Core capabilities: ONNX model inference on Mars GPU via the HPCC EP (contract
surface), CPU EP fallback semantics, quantized inference surface, custom-op
extension point.

**Test coverage** (real-machine verified; four-state list in
[mars/reports/](mars/reports/), itemized in [mars/docs/](mars/docs/),
reproducible via [mars/tests/run_all.sh](mars/tests/run_all.sh)):

- Function API (HPCC contract surface): **14/14 = 100%** (EP registration &
  enumeration, Python/C/C++ entry points, options paths, symbol export,
  custom.op); extended reserved-field surface 0/11 (vendor graph-compiler
  no-op fields, contract-accepted); BF16 end-to-end pending-deep-dive
  (excluded from denominator).
- Inference e2e (validation subset): runner six steps **61/61 ALL PASS**
  (EP contract 12, provider options 15, CPU-vs-HPCC parity 7 incl. INT8 QDQ
  diff=0 and TF32-domain gemm, core API 16, custom.op 3); full-size model
  e2e (resnet50/vgg16/yolov5/unet/bert) recorded in AGENTS.md §6.

## 4. Prompt

```text
Port ONNX Runtime to Mars HTHPCC.
Build: cu-bridge chain + ORT nvcc shim, tools/ci_build/build.py --use_cuda --build_wheel.
Verify: bash mars/tests/run_all.sh  (GPU1 + flock; six steps t01-t06)
```

Full prompt and constraints: [mars/QUICK_START.md](mars/QUICK_START.md).

## 5. Build

```bash
source <env.sh>   # full export block: AGENTS.md §4.2
python tools/ci_build/build.py --build_dir build --config Release --parallel 16 \
  --cmake_generator Ninja --use_cuda --cuda_home $CUDA_HOME --cudnn_home $CUDA_HOME \
  --skip_tests --build_wheel \
  --cmake_extra_defines CMAKE_CUDA_COMPILER=$ORT_SHIM/bin/nvcc \
    CMAKE_CUDA_ARCHITECTURES=80 CMAKE_CUDA_HOST_COMPILER=/usr/bin/g++ \
    CUDAToolkit_ROOT=$CUDA_HOME CUDA_TOOLKIT_ROOT_DIR=$CUDA_HOME \
    onnxruntime_USE_MPI=OFF onnxruntime_BUILD_UNIT_TESTS=OFF \
    onnxruntime_BUILD_SHARED_LIB=OFF
```

Details (shim responsibilities, link redirection, 15 build pitfalls):
[mars/QUICK_START.md](mars/QUICK_START.md) §1 + AGENTS.md §4–§5.

## 6. Verify

```bash
bash mars/tests/run_all.sh
```

Details: [mars/QUICK_START.md](mars/QUICK_START.md) §2.

## 7. Run (Demo)

```python
import onnxruntime as ort
sess = ort.InferenceSession("model.onnx",
                            providers=["HPCCExecutionProvider"],
                            provider_options=[{"device_id": 0}])
```

C/C++ contract sample (custom.op + AppendExecutionProvider_HPCC):
`samples/hpcc_ep/custom_op/` (see mars/QUICK_START.md §3).

## 8. Requirements

- Hardware: Mars GPU (verified on the shared 2-GPU machine, device pinned to
  GPU1 for this activity);
- Software: HTHPCC SDK ≥ 3.10.2.6 (htcc/cu-bridge + hc* runtime libs);
- Key dependencies:

| Dependency | Version |
|---|---|
| CPython | 3.10 (wheel target cp310) |
| pybind11 (offline mirror) | 2.6.2 |
| abseil-cpp (offline zip) | 20211102.0 |
| CUDA compat layer + ORT shim | see mars/ENV.md |

Dependency single source of truth: [mars/DEPS.md](mars/DEPS.md);
installer: `mars/scripts/install_deps.sh`.

## 9. Release

- Tag `v1.12.0` + GitHub Release (prebuilt wheel attachment); Releases page:
  https://github.com/mzyuan-metax/onnxruntime-mars/releases
- License: MIT (upstream ONNX Runtime); see LICENSE.

## Disclaimer

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
