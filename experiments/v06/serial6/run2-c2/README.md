# 关闭合批 · C2

A3 双 die 启用 TP2，前 10 层文本编码器用 CPU 权重双缓冲。使用 v0.6。服务启动至就绪 90.02 秒，先单图预热一次。AIPerf 0.14.0 依次读取两条公开样例，并发度 2。每条 4096×4096、6 步、引导系数 1、CPU 随机数生成器、单张 PNG。启动与预热排除在计时之外。

```bash
H3_REDUCE_CHUNKS=4 H3_CHAIN=1 H3_WAVE=1 H3_HOST_LAYERS=10 H3_PREFETCH=1 bash start.sh --model-dir /workspace/model_weights/MiniMax-H3-Image
```

| 样例 | 种子 | 客户端延迟 s | RGB SHA-256 |
| --- | ---: | ---: | --- |
| zh4k-001 | 20269031 | 15.619 | `89291fbff8b6edccc8e306cc5c2a8631d4ad7f2edcabb90d83b76b9aa7a9b209` |
| zh4k-002 | 20276950 | 31.102 | `75c65f4f623d2396c4a72ee810bb16b1d7ec5b97dd3d26906126604aac93173e` |

两条 HTTP 200，尺寸与请求参数校验通过。首请求开始至最后响应结束 31.105 秒，折合 15.552 秒/图。客户端平均等待 23.360 秒，服务日志 engine 均值 23.110 秒。整次服务采样的两个 die HBM 峰值分别为 59.90、59.62 GiB，包含预热及同进程其他并发组。

首张图在 15.619 秒返回。与同并发 v0.5 对照，双图用时变化 -3.31%，0/2 张 RGB 摘要一致。按题号排序的变化像素数为 16663717、15589074。这组关闭合批，两条并发请求独立去噪。另与单图 v0.5 比较，变化像素数为 0、0。未测官方 CLIPScore。

服务器原始记录保存在 `/workspace/h3-eval/serial6/run2-c2/`，其中 `command.json` 记录完整命令，`artifacts/profile_export.jsonl` 记录请求起止时间，`verified.json` 记录请求和图片摘要。服务日志为 `/workspace/h3-eval/serial6/server.log`。

[返回对照表](../../README.md)
