# 联合初测（旧版全宽文本投影）

预热前从模型自带的 PDD 网格取得六个时间步，计算纯文本生图的 AdaLN 表。四个小投影改为双 die 各自完整持有。

在 /workspace/h3-eval 运行，使用新输出目录。TP2、文本卸载 0 层、AIPerf 0.14.0 并发 1、6 步、4096×4096 PNG。单独预热一张，之后每轮按相同顺序依次请求两条公开样例。

~~~bash
bash bench6.sh joint8repeat joint8svc 0 H3_ADALN_HOST=1 H3_REPLICATE=1 BENCH_C=1,1,1 >joint8repeat.log 2>&1
~~~

| 轮次 | 用例 | 种子 | 客户端秒数 | 引擎秒数 | RGB SHA-256 |
| ---: | --- | ---: | ---: | ---: | --- |
| 1 | zh4k-001 | 20269031 | 14.2438 | 13.84 | 89291fbff8b6edccc8e306cc5c2a8631d4ad7f2edcabb90d83b76b9aa7a9b209 |
| 1 | zh4k-002 | 20276950 | 14.3012 | 13.81 | 75c65f4f623d2396c4a72ee810bb16b1d7ec5b97dd3d26906126604aac93173e |
| 2 | zh4k-001 | 20269031 | 14.1378 | 13.83 | 89291fbff8b6edccc8e306cc5c2a8631d4ad7f2edcabb90d83b76b9aa7a9b209 |
| 2 | zh4k-002 | 20276950 | 14.1248 | 13.79 | 75c65f4f623d2396c4a72ee810bb16b1d7ec5b97dd3d26906126604aac93173e |
| 3 | zh4k-001 | 20269031 | 14.0541 | 13.84 | 89291fbff8b6edccc8e306cc5c2a8631d4ad7f2edcabb90d83b76b9aa7a9b209 |
| 3 | zh4k-002 | 20276950 | 14.1262 | 13.84 | 75c65f4f623d2396c4a72ee810bb16b1d7ec5b97dd3d26906126604aac93173e |

预热引擎时间 13.94 秒。正式请求平均 14.1646 秒，引擎平均 13.8250 秒。全部请求的参数和 RGB 摘要与 8c0a4a5 同题一致。

每个 rank 结束时累计命中 42 步，未命中 8 步，投影表大小 92.49 MiB。计数包含启动、预填和预热。

原始数据保存在服务器 /workspace/h3-eval/joint8/，每轮的 command.json 记录 AIPerf 参数。

[返回实验汇总](../README.md)
