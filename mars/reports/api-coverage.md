# 函数 API 覆盖清单（摘要）— onnxruntime-mars

> 五类覆盖之**函数 API** 类（本项目涉及；算子类：HPCC EP 复用上游 CUDA EP
> 实现零改动，无自有算子面——模型级算子覆盖以 e2e 对拍承载，见 AGENTS §6；
> CLI/服务 API/Web 不涉及，整行不写）。逐项明细（四态 + 原因）见
> [../docs/api-surface.md](../docs/api-surface.md)；测试代码 [../tests/](../tests/)
> （runner：`run_all.sh` 六步）；真机数据与复现入口见根目录 AGENTS.md §6。

## 分母口径（头部声明）

本项目交付面 = **HPCC 契约面**（对外 API 命名空间新增）+ **验证所用核心 API
子集**；ORT 全 API 面（数千 C/Python 符号）非交付面，不枚举。扩展保留字段面
（厂商图编译层 11 项 no-op）单列口径。

## 覆盖率结论（2026-12-25 功能测试闭环，runner 61/61 ALL PASS）

| 口径 | 状态 | 数量 | 覆盖率 |
|---|---|---|---|
| HPCC 契约面核心 | ✅ | 14 | **14/14 = 100%** |
| 扩展保留字段面（厂商图编译层） | ❌ no-op | 11 | 0/11（契约兼容接受，不依赖生效） |
| 初判不支持 ⏳ | BF16 端到端 | 1 | 不计分母（ORT 1.12 Python 绑定局限；C API 枚举在位） |

## 支持（✅，14 项摘要）

EP 名注册与枚举（get_available/get_all_providers）、Python providers 分发、
OrtHPCCProviderOptions C 结构 + C++ 封装、AppendExecutionProvider_HPCC C API
（导出符号核验）、kHpccExecutionProvider 双定义常量、按名注册 + 枚举名解析、
Python provider options dict 路径、get_provider_options 回读（内部 EP 键
特征化）、custom.op domain、子进程 stderr 门禁。

## 不支持（❌，11 项，原因具体）

厂商图编译/融合层保留字段（hpcc_graph_opt_shape 等 11 项）：厂商专有实现
（ppl::nn::Runtime 子图编译）不在移植范围，仅 ABI/契约兼容接受（no-op）。

## 验证子集（runner 六步，61/61 ALL PASS）

t01 env 探针 8/8 · t02 EP 契约 12/12 · t03 provider options 15/15 ·
t04 e2e 对拍 7/7（add/matmul+softmax/conv+relu/gemm TF32 域/int8 QDQ/fp16/
动态 batch，CPU vs HPCC）· t05 核心 API 16/16 · t06 custom.op 3/3
（C++ 注册数值 + AppendExecutionProvider_HPCC C++ 会话 + stderr 门禁）。
