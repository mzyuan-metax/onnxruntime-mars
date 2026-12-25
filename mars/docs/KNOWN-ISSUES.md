# KNOWN-ISSUES —— 已知问题与规避

格式：现象 → 根因 → 规避 → 影响版本 → 是否上游缺陷 → 状态。
构建期条目全文见 AGENTS.md §5（15 条）；此处收录**运行期/契约面**条目与
构建期条目索引。

## 运行期 / 契约面

### KI-ORT-01 EP 内部名与 CPU 回退语义（文档化行为，非缺陷）
- **现象**：`providers=['HPCCExecutionProvider']` 的会话，`session.get_providers()`
  返回内部名 `CUDAExecutionProvider`（+ CPU 回退条目），而非 HPCC 名。
- **根因**：HPCC 为对外契约名；EP 实例类型为上游 CUDA EP（实现复用，零改动）。
  CPU EP 保留为未覆盖算子回退与上游语义一致。
- **规避/口径**：Python `providers=["HPCCExecutionProvider"]`、C/C++
  `*_HPCC` API 均为正式入口；内部名呈现属预期。t02 套件将此行为钉为检查项。
- **状态**：已文档化（AGENTS.md §7）。

### KI-ORT-02 provider 选项枚举按名解析
- **现象**：Python 字符串选项路径 `arena_extend_strategy` / `cudnn_conv_algo_search`
  传整数值不被接受。
- **根因**：ORT 1.12 字符串选项路径按枚举名解析（NameToEnum）；C 结构体路径
  （`OrtHPCCProviderOptions`）用整型字段。
- **规避**：Python 路径用枚举名（`kNextPowerOfTwo`/`kSameAsRequested`、
  `DEFAULT`/`HEURISTIC`/`EXHAUSTIVE`）；按名注册分支（provider_registration.cc）
  已做枚举名映射且整数值为超集兼容接受。
- **状态**：已规避；t03 套件按枚举名覆盖。

### KI-ORT-03 契约保留字段仅存在于 C 结构体路径
- **现象**：Python `provider_options` 字典传入保留字段（`hpcc_graph_opt_shape`、
  `keep_model_precision` 等 11 项）抛异常；C 结构体路径接受且为 no-op。
- **根因**：Python 选项经上游 1.12 `CUDAExecutionProviderInfo::FromProviderOptions`
  解析，未知键被拒绝（上游行为）；保留字段是 `OrtHPCCProviderOptions` C 结构体
  的契约字段（ABI/契约兼容，本构建 no-op）。
- **规避**：保留字段仅经 C/C++ API 使用；Python 路径只用核心选项集。
  t03 将「Python 路径拒绝保留键」钉为特征检查（行为变化会触发复审）。
- **状态**：已定界；AGENTS.md §7 保留字段清单。

### KI-ORT-04 BF16 端到端未验证（上游绑定局限）
- **现象**：ORT 1.12 Python 绑定无法馈送 bf16 张量
  （"Numpy_type can't be converted to MLDataType"）。
- **根因**：上游 1.12 Python 绑定局限；C API 存在
  `ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16` 枚举。
- **规避**：BF16 执行面如需验证须走 C API 路径（未实施）；如实记录为不支持
  （端到端口径）。
- **是否上游缺陷**：是（上游绑定局限，非本移植引入）。
- **状态**：已定界（api-coverage.md 四态「不支持」，原因具体）。

### KI-ORT-05 yolox_s 临界例（检测框解码链放大）
- **现象**：e2e 对拍 yolox_s max_abs_diff=5.24e-02，未过严格相对门限
  （<2e-3），但 cos=0.999999。
- **根因**：检测框解码链 exp/sigmoid 放大 fp32 累加顺序差异（CPU vs GPU
  归约顺序）；数值等价性成立。
- **规避**：判据双轨（相对误差 + 余弦）；临界例如实记录不掩盖。
- **状态**：已定界（AGENTS.md §6 e2e 表）。

### KI-ORT-06 cu-bridge 宏与 ORT 内部接口撞名（构建期，唯一源码改名）
- **现象**：`ProviderInfo_CUDA::cudaGetDeviceCount` override 不匹配 + 抽象类型
  错误（头文件包含顺序决定适配层宏是否生效）。
- **根因**：cu-bridge 适配层全局宏 `cudaGetDeviceCount→wcudaGetDeviceCount`
  撞 ORT 1.12 内部接口名；1383 个适配宏名全量排查唯一冲突。
- **规避**：接口方法改名 `GetCudaDeviceCount`（宏免疫；声明/实现/调用点三处
  同步；真实 API 调用仍经宏路由）。
- **状态**：已规避（PORT-DIFF.md §2）。

## 构建期条目索引

AGENTS.md §5-1..§5-15（CMake CUDA 供应商识别 / CUDA 库根探测 / --keep-dir
泄漏 / implicit link line / libcudadevrt 桩 / 设备对象宿主链接闭包 /
CUDA→hc 链接重定向 / SDK hc 头全量集 / MPI 默认 ON / 单元测试头 /
pybind11+abseil 离线本地化 / 宏撞名 / EP 名双定义 / 枚举名解析 /
libruntime_cu 运行闭包）。

## 反哺去向

| 日期 | 类别 | 目标技能 | 经验摘要 |
|---|---|---|---|
| 2026-12-21 | ① 项目技能 | `mars-hpcc-onnxruntime` | 契约面挂载点清单 / 宏撞名改名规避 / 枚举名解析口径 |
| 2026-12-25 | ① 项目技能 | `mars-hpcc-onnxruntime` | 功能测试闭环实况（六套件 + runner 门禁 + 四态清单口径 + 保留字段 Python 路径拒绝实证） |
