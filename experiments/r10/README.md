# r10 · 双 die TP2 并发实验

相对 t10，在主干注意力输出投影和 MLP 下投影各分两段。对第一段发起异步 HCCL AllReduce，同时发射第二段投影，等待通信完成再拼接。

## 测试方法

2026-12-13，A3 两个 64 GiB die，CANN 9.2.1，vLLM 0.33.0，vLLM-Omni eb8b991。用[赛题发布页](https://competitions.atomgit.com/competition/2128344276733841409/publish)的两条公开文生图样例模拟。服务就绪后先预热一次 4K 请求，再用 AI Perf 0.14.0 并发 2 发送两条计时请求。各 1 张 4096×4096 无损 PNG，6 步，guidance 1，原始种子，CPU generator，Base64 返回。并发度是本实验设定，未得到平台确认。

在 v0.4 下启动服务，环境不预设 MINDIE_SD_FA_TYPE。

```bash
H3_WAVE=2 H3_HOST_LAYERS=10 H3_REDUCE_CHUNKS=2 bash start.sh --model-dir /workspace/model_weights/MiniMax-H3-Image
```

AI Perf 客户端步骤见[统一测试方法](../README.md)。

## 结果
- 服务就绪 92.03 秒。2 条双请求去噪记录（每次合批两个 rank 各一条）。
- 文本编码器每个 rank 卸载前 10 层，日志记录各 4.54 GiB。DiT 和 VAE 驻留 NPU。
- 两个 die 的 HBM 采样峰值分别为 60.78、60.50 GiB，容器 RSS 采样峰值 20.88 GiB。约每 2 秒采样，可能错过瞬时峰值。
- zh4k-001 为 HTTP 200，PNG 解码、尺寸、数量及请求字段通过校验。延迟 31.730 秒，与 c2ref 的 RGB 哈希不同。
- zh4k-002 为 HTTP 200，PNG 解码、尺寸、数量及请求字段通过校验。延迟 31.628 秒，与 c2ref 的 RGB 哈希不同。
- 从最早请求发出至最晚响应完成共 31.730 秒，折合每张 15.865 秒。平均请求延迟 31.679 秒，两个请求在途时间重叠 31.628 秒。
- 两个 rank 的服务日志均记录两段异步归约，核对是否加速以端到端对照为准。
- 与 c2ref 的同题输出逐通道比较，8 位 RGB 平均绝对差分别为 16.15904、5.50597。

开发机测试未测官方 CLIPScore，不代表平台成绩。
