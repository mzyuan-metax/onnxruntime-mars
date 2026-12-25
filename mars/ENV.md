# ENV — 真机环境快照 — onnxruntime-mars

> 真卡机环境事实口径（无 IP/凭据）。构建复现对照此文件；约束与过程见
> 根目录 AGENTS.md §4–§5。

| 项 | 值 |
|---|---|
| GPU | Mars GPU ×2（本活动统一 GPU1；GPU0 可能有外部负载） |
| SDK | HTHPCC SDK 3.10.2.6（`/opt/hpcc`） |
| 编译器 | htcc（经 cu-bridge：nvcc→cucc→htcc）+ g++（宿主） |
| CUDA 兼容层 | `$CUDA_HOME`（cuda_runtime.h/cudnn*/cublas_v2 等命名头 + libcudart/libcuda 存根） |
| ORT shim | `$ORT_SHIM/bin/nvcc`（CMake 探测应答 + keep 剥离 + 链接行合成）+ lib64 桩/链接重定向 |
| Python | CPython 3.10.12（隔离 venv，wheel 目标 cp310） |
| 离线第三方 | pybind11 v2.6.2 源镜像、abseil-cpp 20211102.0 zip（env 注入） |
| 构建依赖 | cmake/ninja/setuptools/wheel/packaging + numpy/protobuf/coloredlogs/sympy/flatbuffers/onnx/ml_dtypes（wheel 离线安装） |
| GPU 锁 | `flock -w 7200 ~/.gpu-test.lock`（runner 内置） |
| 资源纪律 | `--parallel 16` 与 GPU 作业错峰；测毕 ht-smi 复核释放 |

## 关键环境变量（完整块见 AGENTS §4.2）

```bash
export HPCC_PATH=/opt/hpcc
export CUDA_HOME=<CUDA 兼容层目录>
export CPLUS_INCLUDE_PATH=/opt/hpcc/include/hcr:/opt/hpcc/include:/opt/hpcc/include/common:/opt/hpcc/include/hcblas:/opt/hpcc/include/hcdnn:/opt/hpcc/include/hcrand:/opt/hpcc/include/hcfft:/opt/hpcc/include/hccl:/opt/hpcc/include/hcsolver:/opt/hpcc/include/hcsparse:/opt/hpcc/include/hctx:/opt/hpcc/include/htsml
export ORT_MARS_LOCAL_VERSION=onnxruntime1.12.0-hpcc3.10.2.6
export CUDACXX=$ORT_SHIM/bin/nvcc
```
