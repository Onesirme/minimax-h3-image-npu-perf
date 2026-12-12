# v0.4 双请求推理实验

2026-12-13 在单张 A3 的两个 64 GiB die 上用 TP2 进行自测。下表点击组名可查看单独的测试方法、配置、结果和异常。预热与启动不计入下表时间，每组一个双请求批次，不能据此判定小幅变化具有统计显著性。

| 组别 | 改动 | 卸载层数 | 主机权重合计约 GiB | HBM 较高值 GiB | 双图总秒数 | 每张折算秒数 | 请求平均秒数 | 成功 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [c2ref](c2ref/README.md) | v0.3 排队基线 | 10 | 9.08 | 59.69 | 31.844 | 15.922 | 23.944 | 2/2 |
| [w14](w14/README.md) | 首次双图返回失败 | 14 | 12.72 | 58.97 | — | — | — | 0/2 |
| [d14](d14/README.md) | 双图去噪，分开编码 | 14 | 12.72 | 58.97 | 31.994 | 15.997 | 31.966 | 2/2 |
| [t14](t14/README.md) | 双图去噪及文本合批 | 14 | 12.72 | 58.97 | 31.815 | 15.908 | 31.787 | 2/2 |
| [t10](t10/README.md) | 减少 CPU 卸载 | 10 | 9.08 | 60.79 | 31.740 | 15.870 | 31.711 | 2/2 |
| [r10](r10/README.md) | 两段异步 AllReduce | 10 | 9.08 | 60.78 | 31.730 | 15.865 | 31.679 | 2/2 |
| [t6](t6/README.md) | 六层卸载边界测试 | 6 | 5.44 | 62.60 | 31.811 | 15.905 | 31.730 | 2/2 |

## 统一测试方法

- [赛题公开样例](https://competitions.atomgit.com/competition/2128344276733841409/publish)为 zh4k-001 和 zh4k-002。将公开 JSON 按原顺序各压成一行，存为 prompts.jsonl，不要修改 text 或 extra。
- 先按实验页启动同版本服务，等待 /v1/models 就绪。使用第一条公开样例做一次独立的完整 4K HTTP 预热，模型别名为 MiniMax-H3-Image。预热请求同样实际计算，不复用其结果。
- 在安装 aiperf==0.14.0 的独立客户端环境运行以下命令。调整目录以匹配挂载路径。计时请求的模型名使用 /v1/models 返回的首个 id。服务端不加载测试题目。

```bash
MODEL=/workspace/model_weights/MiniMax-H3-Image
aiperf profile --model "$MODEL" --url http://127.0.0.1:8000 \
  --endpoint-type image-generation --endpoint /v1/images/generations \
  --tokenizer "$MODEL/tokenizer" --input-file prompts.jsonl \
  --custom-dataset-type single_turn --dataset-sampling-strategy sequential \
  --request-count 2 --concurrency 2 --workers-max 1 --request-timeout-seconds 1800 \
  --artifact-dir artifacts --export-level raw --no-gpu-telemetry \
  --no-server-metrics --ui-type none > benchmark.output 2>&1
```

核对两条原始请求和响应，包括各自的提示词、参数、HTTP 状态、Base64、图片数、完整 PNG 解码、格式与尺寸。按会话 ID 匹配时间戳，不依赖返回顺序。总时间取 profile_export.jsonl 的最晚 request_end_ns 减最早 request_start_ns，除以二是吞吐折算耗时。平均延迟按两条请求各自起止计算。HBM 约每两秒通过 npu-smi 采样。RGB 差异仅用于排查变化，无法判断 CLIPScore 是否达到 0.375。

[单元回归记录](regression/README.md) · [赛事优化边界](https://competitions.atomgit.com/competition/2128344276733841409/intro)

## 性能和精度判断

- **推理瓶颈仍然是去噪。** 单请求每步约 2.45 秒，双图合批每步约 4.86 至 4.87 秒。两张图共同投影和通信，注意力仍各算一次，6 步去噪已占双图总时间约 29 秒。不能把折算时间当作用户收到第一张图的时延。
- **合并文本编码主要减少搬运。** 对两条公开请求，t14 每个 rank 仅搬一次约 6.36 GiB 的主机层权重，d14 则搬两次。端到端少约 0.179 秒。权重大小由日志估算，不含文本和临时激活传输。
- **通信对照没有稳定提速证据。** t10 和 r10 在同样的 10 层卸载和文本合批配置下只切换 DiT 的分块归约。两张图的总耗时相差约 0.010 秒。分块发射不保证实际硬件重叠，拼接、额外内核启动和同步均有成本。保留默认原生归约。
- **输出检查。** t14、t10、r10 两张图逐题 RGB 哈希相同。t10 与 c2ref 同题 RGB 通道平均绝对差为 16.159 和 5.506，交叉比对为 71.578 和 70.733。合批引起的数值差异需要官方精度脚本复核。精度、合规与性能必须分别验证。没有将图像差异换算成 CLIPScore。
- **配置选择。** v0.4 默认允许双请求合批，保留文本编码器前 10 层在主机，DiT 与 VAE 驻留 NPU。若平台只顺序发请求，或重视首张及平均延迟，可设置 `H3_WAVE=1`。合批会让首张图等待整批完成。
- **卸载余量。** 前 6 层卸载时 2/2 成功，主机权重约 5.44 GiB，较忙的 die 仅余约 1.40 GiB。t6 与 t10 两图逐像素相同，且 t6 用时多约 0.07 秒。10 层的 HBM 余量约 3.21 GiB，适合后续双缓冲实验。6 层是本轮最少的已测层数，未验证最小可行值。
