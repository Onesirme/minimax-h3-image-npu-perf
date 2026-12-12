# v0.7 复测 · CPU 卸载的文本层数 10 · 第 1 组

A3 双 die 逐张运行。每个服务先单图预热 1 次，再用 AIPerf 0.14.0 并发 1 连跑两组，每组两条相同的公开 4K 请求。保留 6 步、引导系数 1、CPU 随机数生成器、原始种子、PNG 和完整分辨率。

```bash
H3_HOST_LAYERS=10 H3_VISION_HOST=0 H3_WAVE=1 bash start.sh --model-dir /workspace/model_weights/MiniMax-H3-Image
```

| 样例 | 种子 | 请求延迟 s | RGB SHA-256 |
| --- | ---: | ---: | --- |
| zh4k-001 | 20269031 | 15.0600 | `89291fbff8b6edccc8e306cc5c2a8631d4ad7f2edcabb90d83b76b9aa7a9b209` |
| zh4k-002 | 20276950 | 14.9053 | `75c65f4f623d2396c4a72ee810bb16b1d7ec5b97dd3d26906126604aac93173e` |

平均请求延迟 14.9826 秒，HTTP 200，PNG 解码和尺寸检查通过。两张图的 RGB 摘要均与 v0.7 原版同题一致。整次服务两侧最高 HBM 采样 59.40、59.11 GiB。服务器 `/workspace/h3-eval/repeat8/run1-c1/` 内有完整命令、逐条时间戳和校验记录。

[返回对照](../../README.md)
