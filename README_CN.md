[English](README.md)

# onnxruntime-mars

## 1. 概述

ONNX Runtime 是面向 ONNX 模型的高性能推理评分引擎，提供跨平台推理运行时与
可插拔执行提供程序（EP）架构。本仓库是其 **Mars HTHPCC（hpcc）源码移植版**：
核心运行时与 CPU EP 原生构建，GPU 执行面（CUDA 兼容 EP）经 cu-bridge 链
（nvcc→cucc→htcc）编译到 Mars GPU。在上游树之上，移植新增 **HPCC 契约面**——
一等 `HPCCExecutionProvider` 名、`OrtHPCCProviderOptions`、
`AppendExecutionProvider_HPCC` C/C++ API——HPCC EP 复用上游 CUDA EP 实现
（内部零改动）。第三方构建依赖离线本地化（pybind11、abseil-cpp）。

> 上游源：[microsoft/onnxruntime](https://github.com/microsoft/onnxruntime)（MIT 许可证）。
> 上游 README 备份：[mars/README.orig.md](mars/README.orig.md)。

### 版本

| 上游版本 | 分支 | 状态 | 要点 |
|---|---|---|---|
| v1.12.0 | `main` + `1.12.0`（树等价） | 已移植并验证 | HPCC EP 契约面；cu-bridge CUDA EP 构建；离线依赖本地化；custom.op 示例 |

## 2. 特性

**支持**：
- `HPCCExecutionProvider` 一等 EP 名（Python `providers=[...]`、C API
  `OrtSessionOptionsAppendExecutionProvider_HPCC`、C++ 封装）；内部复用
  CUDA 兼容 EP（会话报告内部 EP 名 + CPU 回退——文档化契约）；
- Provider 选项：`device_id` / `gpu_mem_limit` / `arena_extend_strategy` /
  `do_copy_in_default_stream` / `cudnn_conv_algo_search`（枚举名路径，数值
  超集兼容）；`get_provider_options()` 回读；
- `custom.op` domain 注册（C++ 示例：CustomAddScalar）；
- INT8 量化推理面（QDQ / QLinearConv）、FP16 算子；
- 离线构建：pybind11/abseil 本地化、ORT 专用 nvcc shim + CUDA→hc 链接重定向。

**不支持**（诚实边界，见 AGENTS.md §7）：
- 厂商图编译融合选项（`hpcc_graph_opt_shape` 等 11 字段）：仅 ABI/契约兼容
  接受（no-op）——厂商图编译器不在移植范围；
- BF16 端到端（Python 路径）：ORT 1.12 绑定局限（C API 枚举在位——待深挖）；
- INT4/FP8/FP4 执行面（非本栈硬件/ONNX 算子面范围）；NCCL 多卡集合、
  CUDA Graph 捕获、设备显存 IOBinding、ORT 训练：未验证路径。

## 3. 功能

核心能力：Mars GPU 上经 HPCC EP 的 ONNX 模型推理（契约面）、CPU EP 回退语义、
量化推理面、custom.op 扩展点。

**测试覆盖**（真机验证；四态清单见 [mars/reports/](mars/reports/)，逐项明细见
[mars/docs/](mars/docs/)，可复现入口 [mars/tests/run_all.sh](mars/tests/run_all.sh)）：

- 函数 API（HPCC 契约面）：**14/14 = 100%**（EP 注册与枚举、Python/C/C++
  入口、选项路径、符号导出、custom.op）；扩展保留字段面 0/11（厂商图编译
  no-op 字段，契约兼容接受）；BF16 端到端待深挖（不计分母）。
- 推理 e2e（验证子集）：runner 六步 **61/61 ALL PASS**（EP 契约 12、provider
  选项 15、CPU vs HPCC 对拍 7 含 INT8 QDQ diff=0 与 TF32 域 gemm、核心 API
  16、custom.op 3）；全尺寸模型 e2e（resnet50/vgg16/yolov5/unet/bert）记录
  于 AGENTS.md §6。

## 4. 提示词

```text
将 ONNX Runtime 移植到 Mars HTHPCC。
构建：cu-bridge 链 + ORT nvcc shim，tools/ci_build/build.py --use_cuda --build_wheel。
验证：bash mars/tests/run_all.sh  （GPU1 + flock；六步 t01–t06）
```

完整版与约束见 [mars/QUICK_START.md](mars/QUICK_START.md)。

## 5. 编译

```bash
source <env.sh>   # 完整 export 块：AGENTS.md §4.2
python tools/ci_build/build.py --build_dir build --config Release --parallel 16 \
  --cmake_generator Ninja --use_cuda --cuda_home $CUDA_HOME --cudnn_home $CUDA_HOME \
  --skip_tests --build_wheel \
  --cmake_extra_defines CMAKE_CUDA_COMPILER=$ORT_SHIM/bin/nvcc \
    CMAKE_CUDA_ARCHITECTURES=80 CMAKE_CUDA_HOST_COMPILER=/usr/bin/g++ \
    CUDAToolkit_ROOT=$CUDA_HOME CUDA_TOOLKIT_ROOT_DIR=$CUDA_HOME \
    onnxruntime_USE_MPI=OFF onnxruntime_BUILD_UNIT_TESTS=OFF \
    onnxruntime_BUILD_SHARED_LIB=OFF
```

详细（shim 职责、链接重定向、15 条构建坑）：[mars/QUICK_START.md](mars/QUICK_START.md) §1 + AGENTS.md §4–§5。

## 6. 验证

```bash
bash mars/tests/run_all.sh
```

详细见 [mars/QUICK_START.md](mars/QUICK_START.md) §2。

## 7. 运行（Demo）

```python
import onnxruntime as ort
sess = ort.InferenceSession("model.onnx",
                            providers=["HPCCExecutionProvider"],
                            provider_options=[{"device_id": 0}])
```

C/C++ 契约示例（custom.op + AppendExecutionProvider_HPCC）：
`samples/hpcc_ep/custom_op/`（见 mars/QUICK_START.md §3）。

## 8. Requirements

- 硬件：Mars GPU（共享双卡机验证，本活动钉 GPU1）；
- 软件门槛：HTHPCC SDK ≥ 3.10.2.6（htcc/cu-bridge + hc* 运行库）；
- 关键依赖：

| 依赖 | 版本 |
|---|---|
| CPython | 3.10（wheel 目标 cp310） |
| pybind11（离线镜像） | 2.6.2 |
| abseil-cpp（离线 zip） | 20211102.0 |
| CUDA 兼容层 + ORT shim | 见 mars/ENV.md |

依赖单一事实源：[mars/DEPS.md](mars/DEPS.md)；安装脚本：`mars/scripts/install_deps.sh`。

## 9. Release 情况

- tag `v1.12.0` + GitHub Release（预编译 wheel 附件）；Releases 页：
  https://github.com/mzyuan-metax/onnxruntime-mars/releases
- 许可：MIT（上游 ONNX Runtime）；见 LICENSE。

## 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
