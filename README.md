# onnxruntime-mars

## 概述

ONNX Runtime is a performance-focused scoring engine for ONNX models. This
repository ports ONNX Runtime 1.12.0 to the Mars HTHPCC stack: the core
runtime and CPU execution provider build natively, and the GPU execution
surface (the CUDA-compatible execution provider) is compiled through the
cu-bridge toolchain (nvcc→cucc→htcc) against the Mars HTHPCC runtime, exposed
under the HPCC execution provider contract (`HPCCExecutionProvider`).

> 上游源：[microsoft/onnxruntime](https://github.com/microsoft/onnxruntime)（MIT）。
> **Mars 版本**：`onnxruntime1.12.0-hpcc3.10.2.6`——
> 本仓发布版本标识；其余版本线信息见 tags 与 [AGENTS.md](AGENTS.md)。

## 特性

**支持**：
- CPU 执行提供商（`CPUExecutionProvider`）：完整算子面（与上游 1.12.0 对齐）。
- HPCC 执行提供商（`HPCCExecutionProvider`）：GPU 推理，经 cu-bridge 编译的
  CUDA 兼容算子面（Conv/Gemm/MatMul/Pool/Normalize/Softmax/激活/归约/量化算子等，
  覆盖上游 CUDA EP 内核面）。
- 提供商契约面：`OrtHPCCProviderOptions`（C）、`SessionOptions::AppendExecutionProvider_HPCC`
  （C++）、`OrtSessionOptionsAppendExecutionProvider_HPCC`（C API 导出）；
  选项含 `device_id` / `gpu_mem_limit` / `arena_extend_strategy` /
  `do_copy_in_default_stream` / `has_user_compute_stream` + `user_compute_stream` /
  `default_memory_arena_cfg`。
- 动态 Batch、IOBinding（CPU 张量绑定路径）、多线程/多进程会话、图优化。
- 自定义算子：`custom.op` domain（标准 OrtCustomOpDomain C API，示例见
  [samples/hpcc_ep/custom_op](samples/hpcc_ep/custom_op)）。
- 量化执行面：QDQ（QuantizeLinear/DequantizeLinear）与 QLinear* 算子、FP16 执行。

**不支持 / 已知限制**：
- 图编译层提供商选项（graph-opt shape/batch、keep-model-precision、workspace
  预留、NHWC 强制、自定义融合开关）：契约面保留字段，本构建为 no-op。
- 其他 GPU 执行提供商（TensorRT/ROCm/DML 等）不构建。
- INT4/FP8/FP4 量化执行面不在本栈支持范围（门控外，见 AGENTS.md §7）。
- BF16 端到端执行未验证（ORT 1.12 Python 绑定限制；C API 枚举在位，见
  AGENTS.md §6/§7）。
- NCCL 多卡集合、CUDA Graph 捕获等高级路径未在本移植中验证。
- Python wheel 目标为 CPython 3.10（手册支持窗口 3.8/3.10）。

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 1.12.0 | 当前版本线：CPU EP + HPCC EP + 契约面 |
| `1.12.0` | 1.12.0 | 与 main 同内容（版本分支） |

## 编译

前置条件：Mars HTHPCC SDK（含 cu-bridge 工具链与 CUDA 兼容头文件层）、GCC、
CMake/Ninja、CPython 3.10；CMake 的 CUDA 检测需经 ORT 专用 nvcc shim
（完整环境与包装目录在 AGENTS.md §4）。

```bash
python tools/ci_build/build.py --build_dir build --config Release --parallel 16 \
  --cmake_generator Ninja --use_cuda --cuda_home $CUDA_HOME --cudnn_home $CUDA_HOME \
  --skip_tests --build_wheel \
  --cmake_extra_defines CMAKE_CUDA_COMPILER=$ORT_SHIM/bin/nvcc \
    CMAKE_CUDA_ARCHITECTURES=80 CMAKE_CUDA_HOST_COMPILER=/usr/bin/g++ \
    CUDAToolkit_ROOT=$CUDA_HOME CUDA_TOOLKIT_ROOT_DIR=$CUDA_HOME \
    onnxruntime_USE_MPI=OFF onnxruntime_BUILD_UNIT_TESTS=OFF
```

完整构建环境、依赖与实机注意事项见 [AGENTS.md](AGENTS.md)。

## 验证

```bash
python samples/hpcc_ep/gen_test_add.py
python samples/hpcc_ep/hpcc_contract_test.py
python samples/hpcc_ep/e2e_models.py
python samples/hpcc_ep/quant_gate.py
```

测试条件：Mars GPU、已安装本仓 wheel、可选本地 ONNX 模型目录（e2e）；
逐项测试数据在 AGENTS.md。

## 运行

```python
import onnxruntime as ort
sess = ort.InferenceSession("model.onnx",
    providers=["HPCCExecutionProvider"],
    provider_options=[{"device_id": 0}])
out = sess.run(None, {"input": input_data})
```

- Demo 案例：`samples/hpcc_ep/`（契约冒烟、e2e、量化门控、custom.op 示例）。
- 模型：上游 CUDA EP 算子面覆盖的常规 ONNX 模型（CNN/检测/Transformer 类已验证子集见 AGENTS.md）。
- 算子性能：见 AGENTS.md §6。

## Release 情况

各版本以 tag 发布，预编译 wheel 见附件；见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（MIT）；若对您的研究有帮助，请引用原始工作
（bibtex 可留）。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.