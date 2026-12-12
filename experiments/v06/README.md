# v0.6 · 双 die 投影通信与跨层计算

2026-12-13 · A3 双 die · 前 10 层文本编码器 CPU 卸载 · TP2 · 每个测试两条公开 4096×4096 请求。每个服务单图预热一次，再按表中次序运行 AIPerf。每行可点击查看方法、种子和逐图结果。

[投影通信微测](micro/README.md) · [功能回归](regression/README.md)

| 测试 | 首图 s | 双图总耗时 s | 折合 s/图 | 平均请求延迟 s | 平均 engine s | 总耗时变化 | RGB 一致 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [v0.5 对照 · C1](base6/run1-c1/README.md) | 16.350 | 32.676 | 16.338 | 16.299 | 15.825 | +0.00% | 2/2 |
| [v0.5 对照 · C2](base6/run2-c2/README.md) | 32.018 | 32.171 | 16.085 | 32.093 | 31.560 | +0.00% | 2/2 |
| [四分块 · C1](tpout6/run1-c1/README.md) | 16.933 | 33.081 | 16.540 | 16.519 | 15.565 | +1.24% | 2/2 |
| [四分块 · C2](tpout6/run2-c2/README.md) | 31.609 | 31.731 | 15.865 | 31.668 | 30.920 | -1.37% | 2/2 |
| [四分块和跨层融合 · C1](opt6/run1-c1/README.md) | 15.640 | 31.272 | 15.636 | 15.615 | 15.410 | -4.30% | 2/2 |
| [四分块和跨层融合 · C2](opt6/run2-c2/README.md) | 30.750 | 30.881 | 15.441 | 30.814 | 30.475 | -4.01% | 2/2 |
| [关闭合批 · C1](serial6/run1-c1/README.md) | 15.657 | 31.418 | 15.709 | 15.687 | 15.435 | -3.85% | 2/2 |
| [关闭合批 · C2](serial6/run2-c2/README.md) | 15.619 | 31.105 | 15.552 | 23.360 | 23.110 | -3.31% | 0/2 |

C1 为一次发一条，C2 为同时发两条。折合每图用时取两张图的总时间除以二。客户端平均延迟取各自请求从开始至响应完成的耗时均值。engine 是服务日志的引擎时间。对照列按同并发的 v0.5 计算，负数表示总时间减少。不同并发下批形状会变，RGB 只与同并发基线比较。

## 选择与限制

- 默认逐张处理，双 die 仍使用 TP2。并发 2 时，首图从合批的 30.750 秒提前到 15.619 秒，平均请求延迟从 30.814 秒降至 23.360 秒。两张图总用时增加 0.223 秒，服务峰值 HBM 从 61.45 降至 59.90 GiB。仅追求这组双图总用时可设 `H3_WAVE=2`。
- 只改四分块，C1 引擎均值降低 0.260 秒，但客户端双图时间增加 1.24%。加入跨层融合后，在与 v0.5 相同的合批设置下，C1 双图时间减少 4.30%，C2 减少 4.01%。各组仅一次双样例测量，存在客户端与系统波动，无法将全部差值归因于单个算子。
- 按相同调度与 v0.5 逐像素对照，四分块和跨层融合在本次样例中均未引入变化。合批与逐张处理之间存在明显差异，两图 RGB 通道平均绝对差分别为 16.159 和 5.506（0 至 255）。该差异在 v0.5 已存在。关闭合批的 C2 与单图基线逐像素一致。未测官方 CLIPScore，像素差异不能代替精度评测。
- 本轮最快折合 15.441 秒/图，尚未达到 10 秒/图。服务启动和预热另计。最终默认值改为本轮实测的 `H3_WAVE=1`，已复跑回归，默认与显式设置的 dry-run 输出一致，命令与 serial6 实测日志匹配。

## 复测方法

服务命令见各组 README。测试时使用相同的 A3 容器、挂载权重和对外接口。服务就绪后先用短模型名发出一条完整预热请求，再按并发 1 和 2 各运行一次。预热与正式请求独立推理。公开数据文件保存在测试服务器，服务代码不读取测试集。

```bash
cd /workspace/h3-eval
source env.sh
model=/workspace/model_weights/MiniMax-H3-Image
for c in 1 2; do
  bench-env/bin/aiperf profile --model "$model" --url http://127.0.0.1:8000 \
    --endpoint-type image-generation --endpoint /v1/images/generations \
    --tokenizer "$model/tokenizer" --input-file prompts.jsonl \
    --custom-dataset-type single_turn --dataset-sampling-strategy sequential \
    --request-count 2 --concurrency "$c" --request-timeout-seconds 1800 \
    --workers-max 1 --artifact-dir "check-c$c/artifacts" --export-level raw \
    --no-gpu-telemetry --no-server-metrics --ui-type none
  python3 validate.py "check-c$c"
done
```

此次测试使用服务器的 `ab6.py` 按组独立启动与关闭服务。记录中 `base6` 对应 v0.5，`tpout6` 只启用新分块投影，`opt6` 同时启用分块投影与跨层融合，`serial6` 在此基础上关闭请求合批。关闭合批后仍用两个 die 共同计算每张图。日志、采样 CSV、复现脚本和每组 README 保存在 `/workspace/h3-eval/notes-v06/`。原始图片和原始 HTTP 记录留在各组目录，不随仓库分发。
