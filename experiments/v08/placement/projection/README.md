# A3 双 die 小投影微测

在空闲 A3 上加载模型 transformer 目录中四个投影的真实权重。使用种子 808 的合成激活，原始列并行分片用 HCCL AllGather，行并行用 AllReduce。每个投影先比较两个 rank 的所有输出元素，表中列出差异数量较大的 rank。每种形状各预热 5 次，再做 7 组各 16 次同步计时。以两个 rank 各自中位数中较大者作为每次调用的毫秒数，包含主机提交开销。计时只比较单个算子，不能直接视作整图提速。

| 配置 | 投影 | 行数 | 数据类型 | 不同元素数 | 原 TP2 ms | 完整副本 ms |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| 初测 | video_patch_proj | 16384 | float32 | 0 | 2.21718 | 0.45138 |
| 初测 | condition_proj | 32 | bfloat16 | 50 | 0.15988 | 0.03191 |
| 初测 | condition_proj | 120 | bfloat16 | 0 | 0.15343 | 0.0399 |
| 初测 | condition_proj | 144 | bfloat16 | 237 | 0.15022 | 0.06012 |
| 初测 | condition_proj | 256 | bfloat16 | 391 | 0.15284 | 0.0665 |
| 初测 | time_embedder.proj_in | 1 | float32 | 0 | 0.13593 | 0.02676 |
| 初测 | time_embedder.proj_in | 2 | float32 | 0 | 0.14717 | 0.02697 |
| 初测 | time_embedder.proj_out | 1 | float32 | 0 | 0.13146 | 0.07884 |
| 初测 | time_embedder.proj_out | 2 | float32 | 0 | 0.14351 | 0.11004 |
| 修正后 | video_patch_proj | 16384 | float32 | 0 | 2.21062 | 0.43953 |
| 修正后 | condition_proj | 1 | bfloat16 | 0 | 0.13601 | 0.08265 |
| 修正后 | condition_proj | 31 | bfloat16 | 0 | 0.15187 | 0.07535 |
| 修正后 | condition_proj | 32 | bfloat16 | 0 | 0.15171 | 0.07415 |
| 修正后 | condition_proj | 64 | bfloat16 | 0 | 0.15141 | 0.07571 |
| 修正后 | condition_proj | 119 | bfloat16 | 0 | 0.14952 | 0.07493 |
| 修正后 | condition_proj | 120 | bfloat16 | 0 | 0.15052 | 0.07449 |
| 修正后 | condition_proj | 128 | bfloat16 | 0 | 0.15111 | 0.07422 |
| 修正后 | condition_proj | 144 | bfloat16 | 0 | 0.15356 | 0.07619 |
| 修正后 | condition_proj | 255 | bfloat16 | 0 | 0.15111 | 0.08194 |
| 修正后 | condition_proj | 256 | bfloat16 | 0 | 0.15261 | 0.08037 |
| 修正后 | condition_proj | 512 | bfloat16 | 0 | 0.15441 | 0.11689 |
| 修正后 | time_embedder.proj_in | 1 | float32 | 0 | 0.13309 | 0.02741 |
| 修正后 | time_embedder.proj_in | 2 | float32 | 0 | 0.14706 | 0.0273 |
| 修正后 | time_embedder.proj_out | 1 | float32 | 0 | 0.13517 | 0.07852 |
| 修正后 | time_embedder.proj_out | 2 | float32 | 0 | 0.15023 | 0.11063 |

初测时，文本条件从两个半宽 BF16 投影改成一次全宽投影，输出在部分长度上有差异。最终保留完整权重，按原分片宽度在本地计算并拼接。复测中 11 种文本长度和 5 组其他投影形状均逐元素相同。FP32 图像输入投影只需一个全宽调用。时间输出投影在本地保留 TP2 的求和顺序。

服务器复测需要两个空闲 die，先进入 /workspace/h3-eval，再执行以下命令。

~~~bash
bash microsafe8.sh
~~~

启动脚本使用 torch.distributed.run 的两个进程运行 [compare.py](../compare.py)。原始日志为 microplace8.log 与 microsafe8.log。

[返回汇总](../README.md)
