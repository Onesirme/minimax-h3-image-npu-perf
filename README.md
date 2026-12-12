---
license: unknown
hardware: NPU
---

# MiniMax-H3-Image 昇腾 A3 文生图推理优化

[昇腾平台模型适配调优挑战赛 · 文本生成图片专题](https://competitions.atomgit.com/competition/2128344276733841409/publish)

本仓库用于在昇腾 A3 上使用 vLLM-Omni 部署和优化 MiniMax-H3-Image。评测使用官方权重，每条提示词生成一张 4096 × 4096 的无损 PNG 图片。

**当前进度**　已初始化模型仓库。启动脚本、调优方案和实测结果待补充。

## 交付清单

| 材料 | 要求 | 待完成内容 |
| --- | --- | --- |
| `README.md` | 必交 | 记录调优方案、复现步骤、计算精度及 CLIPScore 对比 |
| `start.sh` | 必交 | 接收 `--model-dir` 指定的官方权重路径，启动 vLLM-Omni 文生图服务 |
| `benchmark.output` | 可选 | 保存官方 AI Perf 脚本的原始输出 |
| Model Agent 调优截图 | 可选 | 展示一次性能优化过程 |
| 性能优化 PR 报告 | 参评最佳社区贡献奖时提供 | 说明优化方案，附前后性能数据和 PR 链接 |
