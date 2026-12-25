# DEPS — 依赖清单 — onnxruntime-mars

> 依赖单一事实源（上游 setup.py/requirements 保留原位；本文件为移植新增口径）。
> 精确版本锁定以此文件为准。

## 运行依赖

| 依赖 | 版本 | 说明 |
|---|---|---|
| Mars 版 PyTorch 兼容面 | — | 非硬依赖；ort wheel 自足（核心 + CPU EP 静态链接，GPU EP 动态库 dlopen） |
| HTHPCC SDK | ≥ 3.10.2.6 | `/opt/hpcc`：htcc/cu-bridge + hc* 运行库（libhcruntime/libruntime_cu 等，LD_LIBRARY_PATH 解析） |
| onnxruntime wheel | 本仓构建产物 | `onnxruntime_gpu-1.12.0+onnxruntime1.12.0.hpcc3.10.2.6-cp310`（本地段 PEP 440 规范化） |

## 构建依赖

| 依赖 | 版本 | 说明 |
|---|---|---|
| CPython | 3.10（含开发头） | wheel 目标 cp310；3.8 未构建 |
| CMake / Ninja | ≥3.18 / 任意 | build.py 编排 |
| GCC | ≥9 | 宿主编译（g++） |
| pybind11 | 2.6.2（离线源镜像） | `ORT_PYBIND11_LOCAL` 注入（禁联网下载） |
| abseil-cpp | 20211102.0（离线 zip） | `ORT_ABSEIL_LOCAL_ZIP` 注入 |
| CUDA 兼容层 + ORT shim | 见 ENV.md | cuda_* 命名头/存根 + nvcc shim + 链接重定向桩 |

## 验证依赖（Python，wheel 离线安装）

numpy、protobuf、coloredlogs、sympy、flatbuffers、onnx（图生成对拍用）、
ml_dtypes（BF16 探针用）。

安装：`bash mars/scripts/install_deps.sh`（离线感知：真机 `pip install
--no-index --find-links <wheelhouse>`；构建/运行依赖前置校验）。
