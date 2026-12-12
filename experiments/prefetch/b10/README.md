# b10 · 双 die TP2 并发实验

v0.5 双缓冲。独立 NPU 流预取后一层，当前层在原计算流执行。保持与 a10 相同的 NPU Event 测量。

## 测试方法

2026-12-13，A3 两个 64 GiB die，CANN 9.2.1，vLLM 0.33.0，vLLM-Omni eb8b991。用[赛题发布页](https://competitions.atomgit.com/competition/2128344276733841409/publish)的两条公开文生图样例模拟。服务就绪后先预热一次 4K 请求，再用 AI Perf 0.14.0 并发 2 发送两条计时请求。各 1 张 4096×4096 无损 PNG，6 步，guidance 1，原始种子，CPU generator，Base64 返回。并发度是本实验设定，未得到平台确认。

在 v0.5 下启动服务，环境不预设 MINDIE_SD_FA_TYPE。

```bash
H3_PREFETCH=1 H3_HOST_LAYERS=10 bash start.sh --model-dir /workspace/model_weights/MiniMax-H3-Image
```

AI Perf 客户端见[统一测试方法](../../README.md)。

## 结果


- 服务就绪 98.03 秒。2 条双请求去噪记录（每次合批两个 rank 各一条）。
- 文本编码器每个 rank 卸载前 10 层，日志记录各 4.54 GiB。DiT 和 VAE 驻留 NPU。
- 两个 die 的 HBM 采样峰值分别为 60.78、60.50 GiB，容器 RSS 采样峰值 18.85 GiB。约每 2 秒采样，可能错过瞬时峰值。
- zh4k-001 为 HTTP 200，PNG 解码、尺寸、数量及请求字段通过校验。延迟 32.153 秒，与 c2ref 的 RGB 哈希不同。
- zh4k-002 为 HTTP 200，PNG 解码、尺寸、数量及请求字段通过校验。延迟 32.011 秒，与 c2ref 的 RGB 哈希不同。
- 从最早请求发出至最晚响应完成共 32.153 秒，折合每张 16.077 秒。平均请求延迟 32.082 秒，两个请求在途时间重叠 32.011 秒。
- 与 c2ref 的同题输出逐通道比较，8 位 RGB 平均绝对差分别为 16.15904、5.50597。

## 预取对照

两条请求的输出 RGB 哈希逐题与 v0.4 的 t10 配置相同。固定 TP2、文本合批、原生归约、Laser 和前 10 层主机卸载。

仅取并发两条正式自测请求的同一次合批。使用 torch.npu.Event 记录首个卸载层开始至第十层结束、文本模型前向和整个双请求文本编码，前后事件均在计算流记录，整批前向结束后读取。内层已经包含在外层时间中，不能相加。框架预热和单图预热未计入。

| rank | 前 10 层 ms | 文本模型 ms | 文本编码全段 ms |
| --- | ---: | ---: | ---: |
| 0 | 83.095 | 149.105 | 157.456 |
| 1 | 94.696 | 149.104 | 157.672 |

在独立测试副本中将 trace5.py 放在 plugin 下，并在 h3_a3.register 末尾调用 trace5.install()。该探针记录每个 HostBlock、MiniMaxH3Qwen3VLTextModel.forward 和 image_wave.text_pair 的事件。实际推理版本未启用探针。

公开样例开发机实测，未执行官方 CLIPScore。
