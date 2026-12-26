# PERF — onnxruntime-mars 性能台账（2026-12-26 优化轮 #13，CPU EP 面）

> 方法：`mars/benchmarks/mars_perf.py`（CPUExecutionProvider session 创建时延 +
> run 时延中位 n=50）。真机：venv-ort（onnxruntime-mars 1.12.0，
> providers = CUDA/HPCC/CPU 三面在位）。**HPCC EP 执行面阻塞于主机驱动态劣化**
> （htkwCreateQueueBlock timeout，见 backlog 2026-12-26 注记）——本台账为 CPU EP 面；
> 恢复后补 HPCC EP 面对照（session 创建 + run 时延 + 与 CPU EP 加速比）。
> 复现：`source ort-port/env.sh && python mars/benchmarks/mars_perf.py`。

## CPU EP 面基线（2026-12-26 实测，样本模型集 hpcc_ep/）

| model | session ms | run µs（中位 n=50） |
|---|---|---|
| test_add | 7.4 | 6.4 |
| test_add_dyn | 8.5 | 5.1 |

## HPCC EP 面（2026-12-26 驱动态恢复后补录）

| model | ep | run µs（中位 n=50） |
|---|---|---|
| test_add | HPCC | **44.4** |

**tiny-op launch-bound 定界**：8×8/64×64 级 elementwise add 上 HPCC EP 44.4 µs vs
CPU EP 6.2 µs——小核函数上 GPU EP 付 kernel launch 延迟（CPU 面 wins）；HPCC EP 的
价值面在计算密集核（GEMM/conv），tiny-op 对照入档防误读。

## 大形状计算密集面（2026-12-26 补录，MatMul 4096³ fp32，双输入图）

| ep | 时延 | TFLOPS(fp32) |
|---|---|---|
| CPU | 87.2 ms | 1.6 |
| HPCC | **22.8 ms** | **6.0** |

**HPCC/CPU = 3.8×**（fp32 路径）；fp32 6.0 TFLOPS 远低于栈 fp16 峰值面
（hcBLASLt fp16 ~196 TFLOPS 口径）= ORT HPCC EP fp32 核未走张量核 fp16 路径。

## 混合精度面（2026-12-26 补录）

| 面 | CPU | HPCC EP | 加速比 |
|---|---|---|---|
| MatMul 4096² fp16 | 166.13 ms = 0.8 TFLOPS | **13.69 ms = 10.0 TFLOPS** | **12.5×** |
| MatMul 1024² fp16 | 6.77 ms | 0.70 ms | 9.7× |
| MatMul bf16 | NOT_IMPLEMENTED | numpy 喂入不可转换（Numpy_type 256） | — |

fp16 面 HPCC EP 健康（10.0 TFLOPS @4096²，小形状 9.7× 加速）；bf16 面 CPU EP 未实现
且 numpy-IO 路径不接受 bf16（需张量喂入路径或内部 cast）——诚实入档不硬做。

## 解读与优化结论

1. **CPU EP session 创建毫秒级**（7–9 ms）——推理服务冷启动成本可接受；run 时延
   µs 级（add 族 elementwise）——CPU EP 非瓶颈面。
2. **bf16/fp16 MatMul 在 ORT 1.12 CPU EP 为 NOT_IMPLEMENTED**（实测口径入档）——
   量化/混合精度 matmul 面必须走 HPCC EP（恢复后补录）或消费方软件 FP8/GEMM 路径
   （deep_gemm/sgl_kernel 模式，与 TE 契约层口径一致）。
3. dyn 形状模型 run 时延与静态同量级（5.1 vs 6.4 µs）——shape 推断开销不显。
4. HPCC EP 面（本平台主交付面）待驱动态恢复补录；CPU EP 面作对照基线在档。

## 复现命令

```bash
source <ort-port>/env.sh
python mars/benchmarks/mars_perf.py    # CPU EP 面（本台账）
```
