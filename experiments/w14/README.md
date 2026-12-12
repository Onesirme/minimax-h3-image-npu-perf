# w14 · 双 die TP2 并发实验

首次尝试双图去噪。编码器各执行一次，每步把两组 token 共同投影，再切开做独立注意力。

## 测试方法

2026-12-13，A3 两个 64 GiB die，CANN 9.2.1，vLLM 0.33.0，vLLM-Omni eb8b991。用[赛题发布页](https://competitions.atomgit.com/competition/2128344276733841409/publish)的两条公开文生图样例模拟。服务就绪后先预热一次 4K 请求，再用 AI Perf 0.14.0 并发 2 发送两条计时请求。各 1 张 4096×4096 无损 PNG，6 步，guidance 1，原始种子，CPU generator，Base64 返回。并发度是本实验设定，未得到平台确认。

失败版本的 forward 把两个张量拼成一个 DiffusionOutput。下列命令描述当时的设置，分支已修复该问题，复跑请看 d14，环境不预设 MINDIE_SD_FA_TYPE。

```bash
H3_HOST_LAYERS=14 bash start.sh --model-dir /workspace/model_weights/MiniMax-H3-Image
```

AI Perf 客户端步骤见[统一测试方法](../README.md)。

## 结果
- 服务就绪 98.02 秒。2 条双请求去噪记录（每次合批两个 rank 各一条）。
- 文本编码器每个 rank 卸载前 14 层，日志记录各 6.36 GiB。DiT 和 VAE 驻留 NPU。
- 两个 die 的 HBM 采样峰值分别为 58.97、58.68 GiB，容器 RSS 采样峰值 20.65 GiB。约每 2 秒采样，可能错过瞬时峰值。
- **失败，0/2**。两条 HTTP 500。双图计算已完成，但一次返回单个 DiffusionOutput，框架要求两项列表。AI Perf 退出码 1，未产生原始响应文件，校验器随之报 StopIteration。无有效耗时。后续 d14 将返回值改成独立的两项。

开发机测试未测官方 CLIPScore，不代表平台成绩。
