# onnxruntime-mars 移植文档索引

| 文件 | 内容 |
|---|---|
| [PORT-DIFF.md](PORT-DIFF.md) | 相对上游 v1.12.0 的差异清单：HPCC 契约面挂载点逐项 + 构建系统适配 |
| [PORT-HISTORY.md](PORT-HISTORY.md) | 逐版本移植记录（表格化）+ 转支持记录 |
| [KNOWN-ISSUES.md](KNOWN-ISSUES.md) | 已知问题与规避（现象 → 根因 → 规避 → 状态） |
| [UPSTREAM-TRACK.md](UPSTREAM-TRACK.md) | 上游版本追踪（main / tag 同步与取舍） |
| [README.orig.md](../README.orig.md) | 上游 README 备份（组装时自上游原文保留） |

测试相关：覆盖率清单在 `mars/reports/`（四态），可复现测试代码在 `mars/tests/`
（一键入口 `run_all.sh`），测试用法与判读见 `mars/QUICK_START.md` §验证。

维护本目录所依赖的技能（不随仓推送）：`mars-hpcc-github`（目录/文档规范）、
`mars-hpcc-onnxruntime`（项目专属）、`mars-hpcc-offline-build`（离线真机构建）。
