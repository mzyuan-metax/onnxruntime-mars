# 函数 API 逐项清单 — onnxruntime-mars

> 五类覆盖之**函数 API** 类逐项明细（四态 + 原因）。摘要与覆盖率公式见
> [../reports/api-coverage.md](../reports/api-coverage.md)；测试代码
> [../tests/](../tests/)（runner：`run_all.sh`，六步 t01–t06）；真机数据与
> 复现入口见根目录 AGENTS.md §6。
>
> **分母口径**：本项目交付面 = **HPCC 契约面**（对外 API 命名空间新增，
> PORT-DIFF §1 挂载点逐项）+ **验证所用核心 API 子集**（ORT 全 API 面数千项
> 非本项目交付面，不枚举）。扩展保留字段面（厂商图编译层）单列口径。
>
> 状态四态：支持 ✅ / 不支持 ❌（原因具体）/ 初判不支持 ⏳（不计分母）/ 转支持 ⬆️。

## A. HPCC 契约面核心（✅，14 项）

| # | 项 | 说明 | 验证（runner 步骤） |
|---|---|---|---|
| 1 | `HPCCExecutionProvider` EP 名 | get_available_providers 列表在位（USE_CUDA 门控条目） | t02 |
| 2 | EP 枚举面 | get_all_providers 含 HPCC 条目；列表无重复 | t02 |
| 3 | Python `providers=['HPCCExecutionProvider']` 分发 | onnxruntime_pybind_state.cc HPCC 分支复用 CUDA 工厂 | t02（会话创建 + run diff=0） |
| 4 | `OrtHPCCProviderOptions` C 结构 | onnxruntime_c_api.h 声明 + 全字段 | t03/t06（C++ 契约编译+运行） |
| 5 | `OrtSessionOptionsAppendExecutionProvider_HPCC` C API | provider_bridge_ort.cc + symbols.txt 导出 | t03（nm/ctypes dlsym）+ t06（C++ 会话） |
| 6 | C++ 封装面（onnxruntime_cxx_api） | cxx_inline 封装可用 | t06（自研 demo C++ 编译+运行） |
| 7 | `kHpccExecutionProvider` 常量双定义 | constants.h + provider_api.h（与上游同模式） | 编译期契约（缺一即编译错误）+ t02 |
| 8 | 主库导出符号表 | cuda/symbols.txt 含 AppendExecutionProvider_HPCC | t03（readelf/nm） |
| 9 | 按名注册分支 + 枚举名解析 | provider_registration.cc（arena_extend_strategy/cudnn_conv_algo_search 枚举名映射，数值超集兼容） | t03 |
| 10 | 可用 EP 列表条目 | get_execution_providers.cc HPCC 条目 | t02 |
| 11 | Python provider options dict 路径 | device_id / gpu_mem_limit / arena_extend_strategy / do_copy_in_default_stream / cudnn_conv_algo_search | t03（15 检查） |
| 12 | `get_provider_options()` 回读 | 内部 EP 键（HPCC EP 实例 = CUDA 兼容 EP，KI-ORT-01 特征化） | t03 |
| 13 | `custom.op` domain（CustomAddScalar） | C++ 注册 + 数值正确（y=x+scalar） | t06 |
| 14 | 子进程推理 stderr 门禁 | 新鲜进程推理零运行时错误行 | t02（subprocess gate） |

## B. 验证所用核心 API 子集（✅，随 t04/t05 覆盖）

InferenceSession.run / 动态 batch（N=1/4/8）/ IOBinding（CPU 张量）/
多线程并发会话 / INT8 QDQ 与 QLinearConv 量化算子面 / FP16 MatMul——
CPU EP vs HPCC EP 双轨对拍全过（t04 7/7、t05 16/16；e2e 全尺寸模型结论见
AGENTS §6）。

## C. 扩展保留字段面（❌，11 项，no-op，原因具体）

`hpcc_graph_opt_shape` / `hpcc_graph_max_opt_batch` / `keep_model_precision` /
`inference_workspace` / `io_workspace` / `io_pinned_workspace` /
`io_cpu_workspace` / `op_format_force_nhwc` / `op_fuse_pggtr` /
`op_fuse_mul_reducesum` / `op_fuse_resize_add`——厂商图编译/融合层专有实现
（ppl::nn::Runtime 子图编译），不在移植范围；本仓仅为 ABI/契约兼容接受字段
（no-op）。**契约面交付不依赖这些字段生效**。

## D. 初判不支持（⏳，不计分母）

| 项 | 初判依据 | 调研方向 |
|---|---|---|
| BF16 端到端 | ORT 1.12 Python 绑定无法馈送 bf16 张量（"Numpy_type can't be converted to MLDataType"，上游绑定局限）；C API `ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16` 枚举在位 | C API 路径构造 bf16 tensor 验证（AGENTS §6 已如实记录） |

INT4/FP8/FP4 执行面：不在交付面（非本栈硬件/ONNX 算子面支持范围），不计分母
（AGENTS §7 边界如实记录）。

## 覆盖率

- **HPCC 契约面核心覆盖率 = 14/14 = 100%**（不含 ⏳ BF16）；
- 扩展保留字段面 = 0/11（全 no-op，厂商专有层，契约兼容接受）；
- 核心 API 验证子集：t04 7/7 + t05 16/16 + t06 3/3 全过。
