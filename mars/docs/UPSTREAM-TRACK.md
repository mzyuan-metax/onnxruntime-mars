# UPSTREAM-TRACK —— 上游版本追踪

上游：[microsoft/onnxruntime](https://github.com/microsoft/onnxruntime)（MIT）。

| 日期 | 上游 commit/tag | 本次同步/取舍 | 对拍结论 | 对应分支 |
|---|---|---|---|---|
| 2026-12-20 | v1.12.0（tag 基线） | 基线导入：上游源码直移（无子模块 gitlink 化），契约面新增于移植层 | 构建 + 契约冒烟 + e2e + 量化门控全通过（AGENTS.md §6） | main + 1.12.0 |
| 2026-12-25 | —（无新版本同步） | 功能测试闭环（不动上游基线） | runner 实跑（AGENTS.md §6） | main + 1.12.0 |

## 追踪口径

- **main 分支**：跟官方 main 的移植基线 + Mars 适配优化增量迭代；同步新上游
  main 时，契约面挂载点（PORT-DIFF.md §1）重放到新基线，cu-bridge 编译面
  重新验证。
- **版本分支（1.12.0）**：承载该上游版本的适配/验证；不自动向新 tag 移植
  （新 tag 分支移植需显式指定目标）。
- **HPCC 契约面为自有 API**：跨上游版本稳定；上游升级时以契约面清单
  （PORT-DIFF.md §1）为重放检查单，EP 内部实现继续复用上游 CUDA EP。
- 上游 1.12.0 之后的版本线（1.13+）含 EP 注册架构重构（ProviderFactory 接口
  变化）；如移植新版本线，契约面挂载点需按新架构重映射（待验证条目，见
  `mars-hpcc-onnxruntime` 技能「待验证/已知缺口」）。
