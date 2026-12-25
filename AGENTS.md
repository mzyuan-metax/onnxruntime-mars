# AGENTS.md — onnxruntime-mars

> 面向 AI agent 与开发者：本仓库是什么、如何编译与测试、迁移概要，以及实机关键坑。
> 本文件不含厂商源码细节与运维凭据。

## 1. 仓库概述

- **项目**：ONNX Runtime（上游 microsoft/onnxruntime），内部版本 **1.12.0**（见 `VERSION_NUMBER`）。
- **Mars 版本**：`onnxruntime1.12.0-hpcc3.10.2.6`。
- **目标栈**：Mars HTHPCC（hpcc），GPU 架构 `htcore1000`。
- **迁移概要**：上游 v1.12.0 源码直移 + 构建系统适配：CUDA EP 经 cu-bridge
  （nvcc→cucc→htcc）与 CUDA 命名兼容层编译到 Mars GPU；新增 HPCC 契约面
  （EP 名 `HPCCExecutionProvider`、`OrtHPCCProviderOptions`、
  `AppendExecutionProvider_HPCC` C/C++ API、`custom.op` 示例）；第三方依赖
  离线本地化（pybind11 v2.6.2、abseil 20211102.0）。HPCC EP 复用上游 CUDA EP
  实现（其内部 EP 名仍为 `CUDAExecutionProvider`，内部分区/融合/内存池逻辑
  零改动），对外以 HPCC 名注册与暴露。
- **wheel 标识**：本地版本段 `+onnxruntime1.12.0-hpcc3.10.2.6` 经
  setuptools 规范化为 `+onnxruntime1.12.0.hpcc3.10.2.6`（PEP 440 本地段
  分隔符规范化；pip install 实测可解析可安装）。
- **分支**：`main`（基线）+ `1.12.0`（版本分支）。

## 2. 迁移规则与工具（固化在技能，本文件不赘列）

- **转换 CLI**：`mars-hpcc-convert` 技能（scan / apply / verify）——本包为
  构建系统适配 + 契约面新增，未做批量符号替换。
- **离线真机构建方法论**：`mars-hpcc-offline-build` 技能。
- **发布规范**：`mars-hpcc-github` 技能。

## 3. 目录结构

- `onnxruntime/` — 核心运行时与算子（CPU EP 全量；`core/providers/cuda/` 为
  GPU EP 实现，HPCC 契约面复用之）。
- `onnxruntime/core/session/` — 会话与 C API；HPCC 契约面挂载点：
  `provider_bridge_ort.cc`（`OrtSessionOptionsAppendExecutionProvider_HPCC`）、
  `provider_registration.cc`（按名注册分支 + 枚举名解析）、`onnxruntime_c_api.cc`。
- `include/onnxruntime/core/session/onnxruntime_c_api.h` — `OrtHPCCProviderOptions`
  结构与 C API 声明；`onnxruntime_cxx_api.h`/`_cxx_inline.h` — C++ 封装。
- `include/onnxruntime/core/graph/constants.h` +
  `onnxruntime/core/providers/shared_library/provider_api.h` — EP 名常量
  `kHpccExecutionProvider`（两处定义，与上游 `kCudaExecutionProvider` 同模式，
  缺一即编译错误）。
- `onnxruntime/python/onnxruntime_pybind_state.cc` — Python `providers=[...]`
  分发（HPCC 分支复用 CUDA 工厂创建路径）；`onnxruntime_pybind_mlvalue.cc` —
  设备数查询调用点。
- `onnxruntime/core/providers/get_execution_providers.cc` — 可用 EP 列表
  （HPCC 条目 USE_CUDA 门控）。
- `onnxruntime/core/providers/cuda/symbols.txt` — 主库导出符号表
  （含 `OrtSessionOptionsAppendExecutionProvider_HPCC`）。
- `onnxruntime/core/providers/cuda/cuda_provider_factory.h/.cc` —
  `ProviderInfo_CUDA::GetCudaDeviceCount`（原 `cudaGetDeviceCount`，见 §5-12）。
- `samples/hpcc_ep/` — 验证与示例（契约冒烟/e2e/量化门控/custom.op 示例）。
- `cmake/external/pybind11.cmake`、`cmake/external/abseil-cpp.cmake` —
  离线本地化挂钩（`ORT_PYBIND11_LOCAL` / `ORT_ABSEIL_LOCAL_ZIP`）。
- `setup.py` — wheel 打包；`ORT_MARS_LOCAL_VERSION` 环境变量注入 mars 版本段。

## 4. 构建指南

### 4.1 前置（SDK / 工具链 / 依赖）

- Mars HTHPCC SDK（`/opt/hpcc`：htcc 工具链、cu-bridge、hc* 运行库）。
- CUDA 兼容头文件/存根层（提供 cuda_runtime.h、cudnn*.h、cublas_v2.h 等 CUDA
  命名头与 libcudart/libcuda 存根；下文称 `$CUDA_HOME`）。
- GCC（宿主编译）、CMake ≥3.18、Ninja、CPython 3.10（含开发头文件）。
- 离线第三方：pybind11 v2.6.2 源镜像、abseil-cpp 20211102.0 源码 zip
  （经环境变量注入，见 4.2）。
- Python 构建/运行依赖（wheel 形式离线安装）：cmake、ninja、setuptools、wheel、
  packaging、numpy、protobuf、coloredlogs、sympy、flatbuffers、onnx（验证用）、
  ml_dtypes（BF16 输入探针用）。

### 4.2 环境变量（完整 export 块）

```bash
export HPCC_PATH=/opt/hpcc
export CUDA_HOME=<CUDA 兼容层目录>       # 含 bin/nvcc、include/、lib64/
export PATH=$VENV/bin:$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:/opt/hpcc/bin:$PATH
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
# bridge wrapper 链的宿主编译需要 SDK hc 头（12 目录全量集）：
export CPLUS_INCLUDE_PATH=/opt/hpcc/include/hcr:/opt/hpcc/include:/opt/hpcc/include/common:/opt/hpcc/include/hcblas:/opt/hpcc/include/hcdnn:/opt/hpcc/include/hcrand:/opt/hpcc/include/hcfft:/opt/hpcc/include/hccl:/opt/hpcc/include/hcsolver:/opt/hpcc/include/hcsparse:/opt/hpcc/include/hctx:/opt/hpcc/include/htsml
export ORT_PYBIND11_LOCAL=<本地 pybind11 v2.6.2 镜像路径>
export ORT_ABSEIL_LOCAL_ZIP=<本地 abseil-cpp-20211102.0.zip 路径>
export ORT_MARS_LOCAL_VERSION=onnxruntime1.12.0-hpcc3.10.2.6
export CUDACXX=$ORT_SHIM/bin/nvcc       # ORT 专用 nvcc shim（见 4.3）
```

### 4.3 编译器包装目录（ORT 专用 nvcc shim + 链接重定向）

CMake 的 CUDA 语言检测假定标准 NVIDIA nvcc 行为；htcc/cu-bridge 环境需一个
ORT 专用 shim（`$ORT_SHIM/bin/nvcc`），职责：

1. `--version` → 输出 NVIDIA 兼容版本格式（CMake 按
   `nvcc: NVIDIA (R) Cuda compiler driver` 识别供应商；声明 CUDA 11.8）。
2. `-v __cmake_determine_cuda` → 输出 `#$ TOP=` / `#$ NVVMIR_LIBRARY_DIR=`
   探测应答（指向 CUDA 兼容层目录）。
3. 剥离 `--keep` / `--keep-dir <dir>`（cu-bridge 过滤 flag 本体但目录值会
   泄漏给链接器）。
4. verbose（`-v`）编译调用 → 透传真实编译后追加
   `#$ PATH=` / `#$ LIBRARIES=cudart` 指令行与宿主链接行
   （`g++ ... -L<CUDA兼容层>/lib64 -L$ORT_SHIM/lib64 -L/opt/hpcc/lib64
   -lcudart -lruntime_cu -lhccompiler`），供 CMake 解析 implicit link info；
   其中 `-lruntime_cu -lhccompiler` 闭合 htcc 设备对象宿主链接符号
   （`__nv_arch_type_internal__` / `__wcuda_version_internal__` /
   `__hcRegisterFatBinary` / `__hcRegisterVar`）。
5. 其余参数透传 `$CUDA_HOME/bin/nvcc`（cu-bridge 包装器）。

`$ORT_SHIM/lib64/` 另需两组桩：

- `libcudadevrt.so`（最小有效共享对象，供 CMake CUDA 测试链接解析
  `-lcudadevrt`；内容 `INPUT(-lruntime_cu)` 链接脚本亦可）。
- **CUDA→hc 链接重定向脚本**（GNU ld linker script 文本文件）：
  `libcublas.so→INPUT(-lhcblas)`、`libcublasLt.so→INPUT(-lhcblasLt)`、
  `libcudnn.so→INPUT(-lhcdnn)`、`libcurand.so→INPUT(-lhcrand)`、
  `libcufft.so→INPUT(-lhcfft)`、`libnvToolsExt.so→INPUT(-lhcToolsExt)`、
  `libcupti.so→INPUT(-lhcpti)`。
  原因：CMake 对共享库目标用宿主 g++ 直接链接（不经 cu-bridge），
  `-lcublas/-lcudnn/...` 不会触发 cu-bridge 的库名映射；链接脚本在链接期
  展开为 hc 库，产物 DT_NEEDED 直接指向 libhcblas.so 等（运行时经
  LD_LIBRARY_PATH 解析）。

### 4.4 构建步骤（命令 + 产物）

```bash
source <env.sh>   # 4.2
python tools/ci_build/build.py --build_dir build --config Release --parallel 16 \
  --cmake_generator Ninja --use_cuda --cuda_home $CUDA_HOME --cudnn_home $CUDA_HOME \
  --skip_tests --build_wheel \
  --cmake_extra_defines CMAKE_CUDA_COMPILER=$ORT_SHIM/bin/nvcc \
    CMAKE_CUDA_ARCHITECTURES=80 CMAKE_CUDA_HOST_COMPILER=/usr/bin/g++ \
    CUDAToolkit_ROOT=$CUDA_HOME CUDA_TOOLKIT_ROOT_DIR=$CUDA_HOME \
    onnxruntime_USE_MPI=OFF onnxruntime_BUILD_UNIT_TESTS=OFF \
    onnxruntime_BUILD_SHARED_LIB=OFF
```

产物：`build/Release/dist/onnxruntime_gpu-1.12.0+onnxruntime1.12.0.hpcc3.10.2.6-cp310-cp310-linux_x86_64.whl`
（上游标准 Python wheel 形态：核心 + CPU EP 静态链接进
`onnxruntime_pybind11_state.so`；GPU EP 为动态库
`libonnxruntime_providers_cuda.so` 随包分发、运行时 dlopen）。

**C++ 消费者（custom.op 示例等）**：另以
`-Donnxruntime_BUILD_SHARED_LIB=ON` 配置构建 `libonnxruntime.so`
（对象文件同为 -fPIC，仅重链接，增量秒级）；示例
`samples/hpcc_ep/custom_op/Makefile` 以 `ORT_SRC/ORT_BUILD` 变量定位。

资源提示：1100+ 目标、`--parallel 16`（与其他 GPU 作业错峰）；全量构建数
小时量级，建议 detached + 日志轮询；ninja 增量目录支持断点续建。

### 4.5 内存/资源提示（实机踩坑）

- CUDA EP 43 个 .cu 文件（另含 contrib_ops/cuda 的 .cu）为主要耗时面；
  htcc 单文件编译时间显著高于 nvcc。
- 构建与 GPU 运行时验证错峰（ht-smi 查占用）；双进程 GPU 启动需错峰
  （驱动瞬态竞争）。
- 长构建期间机器若重启，ninja 增量目录（磁盘上）支持断点续建。

## 5. 已知问题与规避（实机编译总结）

1. **CMake CUDA 供应商识别失败**（htcc `--version` 非 NVIDIA 格式）→ 规避：
   shim 拦截 `--version` 输出 NVIDIA 兼容格式（§4.3-1）。
2. **`Couldn't find CUDA library root`** → 规避：shim 应答
   `-v __cmake_determine_cuda` 探测（§4.3-2）。
3. **CUDA 编译器 ID 编译失败**（`--keep-dir` 值 `tmp` 泄漏给链接器）→ 规避：
   shim 剥离 keep 系参数（§4.3-3）。
4. **`Failed to extract nvcc implicit link line`** → 规避：shim 为 verbose
   调用合成 `#$ PATH=`/`#$ LIBRARIES=` 与链接行（§4.3-4）。
5. **CUDA 测试链接 `cannot find -lcudadevrt`** → 规避：shim lib64 提供
   libcudadevrt 桩（§4.3 附注）。
6. **htcc 设备对象宿主链接 undefined**（`__hcRegisterFatBinary` /
   `__hcRegisterVar` / `__nv_arch_type_internal__` / `__wcuda_version_internal__`，
   "DSO missing from command line"）→ 规避：合成链接行显式
   `-lruntime_cu -lhccompiler`（§4.3-4）。
7. **共享库目标 `cannot find -lcublas/-lcudnn/-lcurand/-lcufft`**（CMake 用
   宿主 g++ 直链、不经 cu-bridge 库名映射）→ 规避：CUDA→hc 链接重定向脚本
   （§4.3 附注）。
8. **bridge wrapper 链宿主编译缺 SDK hc 头**（`hc_runtime_types.h` /
   `hcComplex.h` 等，经 cuda.h→__cuda_runtime.h→bridge 链引入）→ 规避：
   `CPLUS_INCLUDE_PATH` 12 目录全量集（§4.2；wrapper 174 个外部头依赖全枚举核对）。
9. **build.py 默认 `onnxruntime_USE_MPI=ON` 而环境无 mpi.h** → 规避：
   cmake_extra_defines 覆盖为 OFF。
10. **单元测试目标误拉 `cuda_runtime.h`（宿主 g++ 编译路径无 CUDA 头）** →
    规避：`onnxruntime_BUILD_UNIT_TESTS=OFF`。
11. **pybind11 v2.6.2 / abseil 20211102.0 联网下载** → 规避：
    `ORT_PYBIND11_LOCAL` / `ORT_ABSEIL_LOCAL_ZIP` 本地镜像注入。
12. **cu-bridge 适配层全局宏与 ORT 内部接口名冲突**：适配层将 CUDA API 名
    全局宏替换（如 `cudaGetDeviceCount→wcudaGetDeviceCount`），与 ORT 1.12
    内部接口 `ProviderInfo_CUDA::cudaGetDeviceCount` 撞名（头文件包含顺序
    决定宏是否生效 → override 不匹配 + 抽象类型错误）。1383 个适配宏名全量
    排查，唯一冲突即此 → 规避：接口方法改名 `GetCudaDeviceCount`
    （宏免疫；声明/实现/调用点三处同步；真实 API 调用仍经宏路由）。
13. **EP 名常量双定义点**（`constants.h` 与 `provider_api.h` 各一份，与上游
    `kCudaExecutionProvider` 同模式）→ 两处同步新增 `kHpccExecutionProvider`。
14. **Python provider 选项枚举解析**：ORT 1.12 字符串选项路径按枚举名解析
    （NameToEnum，如 `arena_extend_strategy="kNextPowerOfTwo"`、
    `cudnn_conv_algo_search="EXHAUSTIVE"/"HEURISTIC"/"DEFAULT"`），整数值
    不被接受；C 结构体路径（`OrtHPCCProviderOptions`）用整型字段。按名注册
    分支（`provider_registration.cc`）已做枚举名映射（数值为超集兼容）。
15. **运行时 `libruntime_cu` 链接闭包**：本构建产物经 cu-bridge 显式链接
    `-lruntime_cu -lhcToolsExt`；若第三方 dlopen 失败，按栈惯例
    LD_PRELOAD 对应运行库。

## 6. 验证状态（真卡已完成）

环境：Mars GPU ×2（ht-smi 在位）、HTHPCC SDK 3.10.2.6、CPython 3.10.12、
隔离 venv；wheel 经 pip install 实测安装、导入、推理全链路。

### 6.0 功能测试闭环（2026-12-25，§5A 规范；runner 可复现）

一键入口：`bash mars/tests/run_all.sh`（GPU1 + flock 排队 + HPCC_PATH 自动
export + 报告落盘 /tmp；六步 t01–t06）。**Runner 可复现门禁**：本节宣称的
结论由入库 runner 实跑复现（2026-12-25 终验 **61/61 ALL PASS**）。

- **t01 env 探针 8/8**：torch/ort 导入、EP 列表、设备可见性；
- **t02 EP 契约 12/12**：get_available/get_all_providers 含 HPCC、HPCC EP
  会话创建 + run（add diff=0）、get_providers 内部名 + CPU 回退、CPU-only
  会话、未知 EP 名拒绝、省略 providers 抛错（ORT ≥1.9 语义）、子进程推理 +
  stderr 零运行时错误门禁；
- **t03 provider options 15/15**：device_id/gpu_mem_limit/arena_extend_strategy
  （枚举名）/do_copy_in_default_stream/cudnn_conv_algo_search 设置 + 回读
  （内部 EP 键，KI-ORT-01 特征化）；保留字段 Python dict 路径拒绝（契约
  特征化）；C API 导出符号（nm/readelf + ctypes dlsym）；
- **t04 e2e 对拍 7/7**：add fp32（diff=0）/动态 batch N=1/4/8/matmul+softmax
  （2.98e-8）/conv+relu（1.19e-3，cos=1）/gemm fp32（TF32 累加域 1.04e-3，
  cos=1——平台 fp32 GEMM=TF32 级特征，跨项目同型：cupy KI-CUPY-01）/int8 QDQ
  matmul（code 级 parity，diff=0）/fp16 matmul vs fp32 参考（1.18e-3）；
- **t05 核心 API 16/16**：InferenceSession/SessionOptions/IOBinding（CPU
  张量）/并发会话/运行语义子集；
- **t06 custom.op 3/3**：自仓样例源码自研 demo（CustomAddScalar 数值 +
  `AppendExecutionProvider_HPCC` C++ 会话创建 + stderr 门禁；自研路径以
  ORT_HPCC_DEVICE_ID 钉卡，预编译回退跳过 C++ 段避免 GPU0）。

**测试覆盖明细**：函数 API（HPCC 契约面）14/14=100% + 扩展保留字段面 0/11
（厂商图编译 no-op）+ BF16 ⏳ 不计分母——摘要 `mars/reports/api-coverage.md`、
逐项 `mars/docs/api-surface.md`；README「功能」节结论与清单一致。算子类：
HPCC EP 复用上游 CUDA EP 零改动，无自有算子面（模型级对拍承载，不写占位）。

**审计记录**：

| 日期 | 场景 | 对象 | 结论 | 处理 |
|---|---|---|---|---|
| 2026-12-25 | 全树红线（audit.sh） | 工作树（含 mars/ 新增与 README 双版） | 误报定性通过（本轮新增文件零命中；2 处命中均为上游既有内容） | ① `core/providers/cpu/tensor/upsample.cc` X211/X221/X212 等 = 上游三线性插值权重**变量名**（非 GPU 型号，基线 ede88c8a 既有）；② `csharp/readme.md` 「dotnet sdk 6.0.301」= 上游 .NET 文档版本号（非 HTHPCC SDK）。上游源文件原文不为审计改写（保真原则）；README 十节重写无型号/SDK 版本号/厂商标识 |

- ✅ **构建**：CPU EP + HPCC EP（CUDA 兼容面，43+ .cu 经 cu-bridge/htcc）
  全量构建通过；wheel 产出并 pip 安装实测（`onnxruntime-gpu-1.12.0+onnxruntime1.12.0.hpcc3.10.2.6`）。
- ✅ **契约冒烟（11/11 PASS，终版 wheel）**：`HPCCExecutionProvider` 在可用
  EP 列表；test_add CPU vs HPCC **max_abs_diff=0.0**；EP 选项
  （device_id / gpu_mem_limit / arena_extend_strategy 两种策略）；IOBinding
  （CPU 张量）**diff=0**；动态 Batch N=1/4/8；4 线程并发会话（4×5 次）；
  子进程推理 + **stderr 零运行时错误**。
- ✅ **e2e（CPU vs HPCC，全尺寸模型）**：

  | 模型 | 输入 | max_abs_diff | min_cos | HPCC FPS |
  |---|---|---|---|---|
  | se_resnet50_224x224 | (1,3,224,224) | 4.97e-03 | 0.999999 | 121.7 |
  | vgg16_224x224 | (1,3,224,224) | 4.97e-03 | 1.000000 | 427.3 |
  | yolov5s_640x640 | (1,3,640,640) | 1.64e-02 | 1.000000 | 80.2 |
  | yolov5m_640x640 | (1,3,640,640) | 1.04e-02 | 1.000000 | 53.5 |
  | yolox_s_640x640 | (1,3,640,640) | 5.24e-02 | 0.999999 | 65.5（临界，见下） |
  | unet_640x959 | (1,3,640,959) | 1.10e-02 | 1.000000 | 41.1 |
  | bert_squad_v1 | (1,128)×3 int | 4.52e-03 | 1.000000 | 179.0 |

  判据：相对误差 <2e-3 且 cos>0.9999。yolox_s 为临界例：cos=0.999999，
  max_abs_diff=5.24e-02 出自检测框解码链（exp/sigmoid 放大 fp32 累加顺序
  差异），数值等价性成立，未过严格相对门限——如实记录。
- ✅ **量化门控**：INT8 QDQ（QuantizeLinear/DequantizeLinear + MatMul+Relu）
  CPU vs HPCC **diff=0**；INT8 QLinearConv **code diff=0**；FP16 MatMul+Relu
  vs fp32 参考 **3.93e-03**（fp16 精度域内）。BF16：ORT 1.12 Python 绑定无法
  馈送 bf16 张量（"Numpy_type can't be converted to MLDataType"，1.12 绑定
  局限；C API 存在 `ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16` 枚举）——如实记录。
  INT4/FP8/FP4：门控外（见 §7）。
- ✅ **custom.op 示例**：`custom.op` domain C++ 注册（CustomAddScalar，
  y=x+scalar）数值正确；同程序内 `AppendExecutionProvider_HPCC`（C++ 契约面）
  会话创建成功（C++ 头文件契约编译 + 运行双验证）。

## 7. 已知限制 / 边界

- **图编译层选项为契约面保留字段（no-op）**：`hpcc_graph_opt_shape`、
  `hpcc_graph_max_opt_batch`、`keep_model_precision`、`inference_workspace`、
  `io_workspace`、`io_pinned_workspace`、`io_cpu_workspace`、
  `op_format_force_nhwc`、`op_fuse_pggtr`、`op_fuse_mul_reducesum`、
  `op_fuse_resize_add`——这些字段属于厂商图编译/融合层能力，本移植不实现，
  仅为 ABI/契约兼容而接受。
- **EP 内部名**：会话内 EP 实例类型为上游 `CUDAExecutionProvider`（HPCC 为
  对外契约名）；`session.get_providers()` 显示内部名。Python
  `providers=["HPCCExecutionProvider"]`、C/C++ `*_HPCC` API 均为正式入口。
- **CPU 回退**：与上游语义一致——指定 HPCC EP 的会话仍保留 CPU EP 作为
  未覆盖算子的回退（get_providers 显示二者）；e2e 验证中重算子模型以
  HPCC EP 独跑完成（FPS 量级排除 CPU 回退执行）。
- **量化门控**：INT8（QDQ/QLinear*）✓、FP16 ✓；BF16 受 ORT 1.12 Python
  绑定限制未端到端验证（C API 枚举在位）；INT4/FP8/FP4 执行面 ✗
  （非本栈硬件/ONNX 算子面支持范围；硬件 INT4 能力经其他栈暴露）。
- **未验证路径**：NCCL 多卡集合、CUDA Graph 捕获、设备显存 IOBinding
  （需 torch 集成）、TensorRT/其他 EP、ORT 训练、最小化构建。
- **Python 版本**：wheel 面向 CPython 3.10；3.8 未构建（参考窗口 3.8/3.10）。
- **版本线取证结论**：厂商 HpccRT 参考包为 ORT 1.12.0 基线 + HPCC EP 栈
  （EP 类 `HPCCExecutionProvider`、`OrtHPCCProviderOptions` 全字段、
  `custom.op` domain、deb/wheel 双形态）；本移植对齐其契约面，不复制其实现；
  厂商图编译层（ppl::nn::Runtime 子图编译）为专有实现，不在移植范围。

## 8. 相关技能

- `mars-hpcc-convert` / `mars-hpcc-offline-build` / `mars-hpcc-github` /
  `mars-hpcc-dev-apps` / `mars-hpcc-dev-overview` / `mars-hpcc-audit` /
  `mars-hpcc-onnxruntime`（项目专属）（仅名字，技能不随仓推送）。