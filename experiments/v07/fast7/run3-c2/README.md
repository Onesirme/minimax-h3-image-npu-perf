# v0.7 第 3 组 · 请求并发 2

A3 双 die，TP2，前 10 层文本编码器 CPU 双缓冲，逐张处理。使用 v0.7 分支默认设置，启动命令为 `bash start.sh --model-dir /workspace/model_weights/MiniMax-H3-Image`。服务从启动到就绪 90.03 秒，正式测量前只预热一次，耗时 18.149 秒。AIPerf 对两条 4K 公开样例发出独立的 6 步请求，保留原始提示词、种子和生成参数。

| 样例 | 种子 | 客户端延迟 s | RGB SHA-256 |
| --- | ---: | ---: | --- |
| zh4k-001 | 20269031 | 14.867 | `89291fbff8b6edccc8e306cc5c2a8631d4ad7f2edcabb90d83b76b9aa7a9b209` |
| zh4k-002 | 20276950 | 29.429 | `75c65f4f623d2396c4a72ee810bb16b1d7ec5b97dd3d26906126604aac93173e` |

两张均为 HTTP 200，PNG 解码和 4096×4096 尺寸校验通过。客户端均值 22.148 秒，引擎均值 21.910 秒，双图总用时 29.431 秒，折合每图 14.716 秒。与 v0.6 第一组同题对比，2/2 张 RGB 摘要一致。

整个服务进程的两侧 HBM 最高采样分别为 59.40 和 59.11 GiB，含启动、预热和其余测量组。服务器原始记录位于 `/workspace/h3-eval/fast7/run3-c2/`，包括 `command.json`、`verified.json` 及 `artifacts/profile_export.jsonl`。

[返回汇总](../../README.md)
