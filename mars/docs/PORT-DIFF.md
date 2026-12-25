# PORT-DIFF —— 相对上游 v1.12.0 的差异清单

上游基线：microsoft/onnxruntime v1.12.0（源码直移，孤儿单提交 `ede88c8a`）。
本仓差异 = **HPCC 契约面新增**（对外 API 命名空间）+ **构建系统适配**
（离线本地化与版本段注入）+ **一处上游接口改名**（工具链宏冲突规避）+
验证示例（`samples/hpcc_ep/`，非上游内容）。HPCC EP 复用上游 CUDA EP 实现：
`onnxruntime/core/providers/cuda/` 内部逻辑**零改动**（内部分区/融合/内存池/
算子内核原样），仅对外以 HPCC 名注册与暴露。

## 1. HPCC 契约面挂载点（逐项）

| # | 文件 | 挂载点 | 说明 |
|---|---|---|---|
| 1 | `include/onnxruntime/core/graph/constants.h` | `kHpccExecutionProvider = "HPCCExecutionProvider"` | EP 名常量（定义点一） |
| 2 | `onnxruntime/core/providers/shared_library/provider_api.h` | `kHpccExecutionProvider`（同值） | EP 名常量（定义点二；与上游 `kCudaExecutionProvider` 双定义同模式，缺一即编译错误） |
| 3 | `include/onnxruntime/core/session/onnxruntime_c_api.h` | `OrtHPCCProviderOptions` 结构体 + `OrtSessionOptionsAppendExecutionProvider_HPCC` 声明 | 核心选项集镜像 `OrtCUDAProviderOptions`（device_id / gpu_mem_limit / arena_extend_strategy / do_copy_in_default_stream / has_user_compute_stream / user_compute_stream / default_memory_arena_cfg）；另含 11 个契约保留字段（图编译/融合/工作区控制，本构建为 no-op，仅为 ABI/契约兼容而接受） |
| 4 | `include/onnxruntime/core/session/onnxruntime_cxx_api.h` + `onnxruntime_cxx_inline.h` | `SessionOptions::AppendExecutionProvider_HPCC(const OrtHPCCProviderOptions&)` | C++ 封装（ThrowOnError 包装 C API） |
| 5 | `onnxruntime/core/session/provider_bridge_ort.cc` | `OrtSessionOptionsAppendExecutionProvider_HPCC` 实现 | `OrtHPCCProviderOptions` → `OrtCUDAProviderOptionsV2` 映射 + provider 共享库加载；复用 CUDA EP 工厂路径 |
| 6 | `onnxruntime/core/session/provider_registration.cc` | 按名注册分支 `"HPCCExecutionProvider"` | `USE_CUDA && !ORT_MINIMAL_BUILD` 门控；字符串选项 → `OrtCUDAProviderOptionsV2` 映射，枚举按名解析（`arena_extend_strategy` / `cudnn_conv_algo_search`），整数值作超集兼容接受 |
| 7 | `onnxruntime/core/session/onnxruntime_c_api.cc` | C API 注册/分发挂接 | 与上游 C API 注册表同模式 |
| 8 | `onnxruntime/core/providers/get_execution_providers.cc` | 可用 EP 列表 `kHpccExecutionProvider` 条目 | `USE_CUDA` 门控（与 CUDA 条目同模式）→ `get_available_providers()` 呈现 |
| 9 | `onnxruntime/python/onnxruntime_pybind_state.cc` | `providers=[...]` 分发 `kHpccExecutionProvider` 分支 | 复用 `TryGetProviderInfo_CUDA` 工厂创建路径（HPCC 名为对外契约名，EP 实例类型为上游 CUDA EP）；provider_options 经 `CUDAExecutionProviderInfo__FromProviderOptions` 解析 |
| 10 | `onnxruntime/core/providers/cuda/symbols.txt` | 导出 `OrtSessionOptionsAppendExecutionProvider_HPCC` | 主库导出符号表（共享库构建可见，见 `mars/tests/t03` C 导出核验） |
| 11 | `onnxruntime/python/onnxruntime_pybind_mlvalue.cc` | 设备数查询调用点 | 与上游 CUDA 设备数查询同路径（HPCC 设备枚举） |

## 2. 上游接口改名（工具链冲突规避，唯一源码语义面改动）

| 文件 | 改动 | 原因 |
|---|---|---|
| `onnxruntime/core/providers/cuda/cuda_provider_factory.h/.cc` | `ProviderInfo_CUDA::cudaGetDeviceCount` → `GetCudaDeviceCount`（声明/实现/调用点三处同步） | cu-bridge 适配层全局宏 `cudaGetDeviceCount→wcudaGetDeviceCount` 与 ORT 内部接口名撞名（头文件包含顺序决定宏生效 → override 不匹配）；改名宏免疫，真实 API 调用仍经宏路由。1383 个适配宏名全量排查，唯一冲突即此 |

## 3. 构建系统适配（非源码语义）

| 文件 | 改动 |
|---|---|
| `cmake/external/pybind11.cmake` | `ORT_PYBIND11_LOCAL` 离线本地化挂钩（pybind11 v2.6.2 源镜像，免联网下载） |
| `cmake/external/abseil-cpp.cmake` | `ORT_ABSEIL_LOCAL_ZIP` 离线本地化挂钩（abseil-cpp 20211102.0 源码 zip） |
| `setup.py` | `ORT_MARS_LOCAL_VERSION` 环境变量注入 wheel 本地版本段（mars 版本标识） |

树外构建编排（不入库）：ORT 专用 nvcc shim（CMake CUDA 供应商识别/探测应答/
keep 参数剥离/implicit link line 合成）+ CUDA→hc 链接重定向桩 + CUDA 兼容
头文件/存根层；完整口径见 AGENTS.md §4。

## 4. 验证示例与测试（非上游内容）

| 路径 | 内容 |
|---|---|
| `samples/hpcc_ep/` | 契约冒烟 / e2e 全尺寸模型 / 量化门控 / custom.op 示例（含 `custom_op_demo.cc`：`custom.op` domain C++ 注册 + `AppendExecutionProvider_HPCC` 会话；设备号经 `ORT_HPCC_DEVICE_ID` 环境变量，默认 0——测试安全约定） |
| `mars/tests/` | 功能测试闭环六套件 + 一键 runner（`run_all.sh`） |

## 5. 未改动面（如实声明）

- `onnxruntime/core/providers/cuda/` 算子内核与 EP 内部实现：**零改动**
  （经 cu-bridge 编译链适配，源码原样）。
- CPU EP、核心会话/图优化/量化框架：上游原样。
- 厂商图编译层（子图编译/融合专有实现）：不在移植范围；契约保留字段
  no-op（见 AGENTS.md §7）。
