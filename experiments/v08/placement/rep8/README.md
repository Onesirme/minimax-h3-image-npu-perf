# 仅复制四个投影（旧版全宽文本投影）

AdaLN 使用原生缓存和常驻权重。每个 die 保留图像、条件和两个时间投影的完整权重，运行时不再为这些投影收集或归约输出。

在 /workspace/h3-eval 运行，使用新输出目录。TP2、文本卸载 0 层、AIPerf 0.14.0 并发 1、6 步、4096×4096 PNG。单独预热一张，之后每轮按相同顺序依次请求两条公开样例。

~~~bash
bash bench6.sh rep8repeat place8svc 0 H3_ADALN_HOST=0 H3_REPLICATE=1 BENCH_C=1,1 >rep8repeat.log 2>&1
~~~

| 轮次 | 用例 | 种子 | 客户端秒数 | 引擎秒数 | RGB SHA-256 |
| ---: | --- | ---: | ---: | ---: | --- |
| 1 | zh4k-001 | 20269031 | 14.4359 | 14.04 | 89291fbff8b6edccc8e306cc5c2a8631d4ad7f2edcabb90d83b76b9aa7a9b209 |
| 1 | zh4k-002 | 20276950 | 14.4565 | 14.06 | 75c65f4f623d2396c4a72ee810bb16b1d7ec5b97dd3d26906126604aac93173e |
| 2 | zh4k-001 | 20269031 | 14.3265 | 14.05 | 89291fbff8b6edccc8e306cc5c2a8631d4ad7f2edcabb90d83b76b9aa7a9b209 |
| 2 | zh4k-002 | 20276950 | 14.3230 | 14.01 | 75c65f4f623d2396c4a72ee810bb16b1d7ec5b97dd3d26906126604aac93173e |

预热引擎时间 14.43 秒。正式请求平均 14.3855 秒，引擎平均 14.0400 秒。全部请求的参数和 RGB 摘要与 8c0a4a5 同题一致。

原始数据保存在服务器 /workspace/h3-eval/rep8/，每轮的 command.json 记录 AIPerf 参数。

[返回实验汇总](../README.md)
