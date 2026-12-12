# c2ref · 双 die TP2 并发实验

旧版两条 HTTP 请求同时发送，模型队列一次调度一条。

## 测试方法

2026-12-13，A3 两个 64 GiB die，CANN 9.2.1，vLLM 0.33.0，vLLM-Omni eb8b991。用[赛题发布页](https://competitions.atomgit.com/competition/2128344276733841409/publish)的两条公开文生图样例模拟。服务就绪后先预热一次 4K 请求，再用 AI Perf 0.14.0 并发 2 发送两条计时请求。各 1 张 4096×4096 无损 PNG，6 步，guidance 1，原始种子，CPU generator，Base64 返回。并发度是本实验设定，未得到平台确认。

在 v0.3（1c80f0d）下启动服务，环境不预设 MINDIE_SD_FA_TYPE。

```bash
H3_HOST_LAYERS=10 bash start.sh --model-dir /workspace/model_weights/MiniMax-H3-Image
```

AI Perf 客户端步骤见[统一测试方法](../README.md)。

## 结果
- 服务就绪 92.03 秒。0 条双请求去噪记录（每次合批两个 rank 各一条）。
- 文本编码器每个 rank 卸载前 10 层，日志记录各 4.54 GiB。DiT 和 VAE 驻留 NPU。
- 两个 die 的 HBM 采样峰值分别为 59.69、59.40 GiB，容器 RSS 采样峰值 20.02 GiB。约每 2 秒采样，可能错过瞬时峰值。
- zh4k-001 为 HTTP 200，PNG 解码、尺寸、数量及请求字段通过校验。延迟 16.047 秒，与 c2ref 的 RGB 哈希相同。
- zh4k-002 为 HTTP 200，PNG 解码、尺寸、数量及请求字段通过校验。延迟 31.842 秒，与 c2ref 的 RGB 哈希相同。
- 从最早请求发出至最晚响应完成共 31.844 秒，折合每张 15.922 秒。平均请求延迟 23.944 秒，两个请求在途时间重叠 16.044 秒。
- 与 c2ref 的同题输出逐通道比较，8 位 RGB 平均绝对差分别为 0.00000、0.00000。

开发机测试未测官方 CLIPScore，不代表平台成绩。
